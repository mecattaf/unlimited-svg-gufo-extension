// BF16 primitives adapted from mecattaf/granite-gufo-extension by way of
// mecattaf/hy-memory-gufo-extension by their author; MIT in this repository.
// The kernels keep
// hymemory's operation order, which reproduces PyTorch-ROCm arithmetic.
// PyTorch reduction ordering adaptations retain their upstream BSD license.
#include <hipblaslt/hipblaslt.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <initializer_list>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "float_ops.hpp"
#include "launch_geometry.hpp"
#include "native_ops.hpp"
#include "rope_table.hpp"

namespace unlimited_svg::native {
namespace {
constexpr unsigned kThreads = 256;
constexpr unsigned kWave = 32;
using Bf16 = std::uint16_t;

__device__ float Read(Bf16 value) {
  return __uint_as_float(static_cast<unsigned>(value) << 16);
}
__device__ Bf16 Round(float value) {
  const unsigned bits = __float_as_uint(value);
  if ((bits & 0x7fffffffU) > 0x7f800000U)
    return static_cast<Bf16>((bits >> 16) | 0x40U);
  return static_cast<Bf16>((bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16);
}
__device__ float Rounded(float value) {
  return Read(Round(value));
}

__device__ float Reduce(float value, float* shared, bool maximum = false) {
  for (unsigned offset = kWave / 2; offset; offset /= 2) {
    const float other = __shfl_xor(value, offset, kWave);
    value = maximum ? fmaxf(value, other) : value + other;
  }
  __syncthreads();
  if (threadIdx.x % kWave == 0)
    shared[threadIdx.x / kWave] = value;
  __syncthreads();
  float result = maximum ? -INFINITY : 0.F;
  for (unsigned i = 0; i < blockDim.x / kWave; ++i)
    result = maximum ? fmaxf(result, shared[i]) : result + shared[i];
  return result;
}

__global__ void ConvertKernel(const float* input, Bf16* output,
                              std::size_t count) {
  const auto i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count)
    output[i] = Round(input[i]);
}
__global__ void ConvertKernel(const Bf16* input, float* output,
                              std::size_t count) {
  const auto i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count)
    output[i] = Read(input[i]);
}
__global__ void ScaleKernel(const Bf16* input, Bf16* output, std::size_t count,
                            float scale) {
  const auto i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count)
    output[i] = Round(Read(input[i]) * scale);
}
__global__ void AddKernel(const Bf16* left, const Bf16* right, Bf16* output,
                          std::size_t count, float scale) {
  const auto i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count)
    output[i] = Round(Read(left[i]) + Rounded(Read(right[i]) * scale));
}
__global__ void BiasKernel(Bf16* values, const Bf16* bias, std::size_t count,
                           std::size_t width) {
  const auto i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count)
    values[i] = Round(Read(values[i]) + Read(bias[i % width]));
}
__global__ void NormKernel(const Bf16* input, const Bf16* weight,
                           const Bf16* bias, Bf16* output, std::size_t width,
                           float epsilon, bool rms) {
  __shared__ float shared[kThreads / kWave];
  const std::size_t offset = std::size_t(blockIdx.x) * width;
  float sum = 0.F;
  for (std::size_t i = threadIdx.x; i < width; i += blockDim.x)
    sum += Read(input[offset + i]);
  const float mean = rms ? 0.F : Reduce(sum, shared) / float(width);
  float squares = 0.F;
  for (std::size_t i = threadIdx.x; i < width; i += blockDim.x) {
    const float centered = Read(input[offset + i]) - mean;
    squares = fmaf(centered, centered, squares);
  }
  const float inverse =
      rsqrtf(Reduce(squares, shared) / float(width) + epsilon);
  for (std::size_t i = threadIdx.x; i < width; i += blockDim.x) {
    float normalized = (Read(input[offset + i]) - mean) * inverse;
    if (rms)
      normalized = Rounded(normalized);
    const float value = normalized * Read(weight[i]);
    output[offset + i] = Round(bias ? value + Read(bias[i]) : value);
  }
}

// Match Torch a8ec1f47c5b233927bf23f5cd8f68db3475af226 FP32
// pow(2).mean(-1), as used by Hy-Memory.
// Reduce.cuh vectorizes four contiguous FP32 squares into independent
// accumulators, then combines shared halves and ROCm shuffle-down lanes.
// Its block width depends on the number of output rows. The square of a
// normal BF16 value is exactly representable in FP32, so no square buffer
// is needed. The PyTorch BSD notice is retained in third_party/.
__global__ void TorchRmsKernel(const Bf16* input, const Bf16* weight,
                               Bf16* output, std::size_t rows,
                               std::size_t width, float factor, float epsilon) {
  __shared__ float shared[512];
  const auto x = threadIdx.x;
  const auto row = std::size_t(blockIdx.x) * blockDim.y + threadIdx.y;
  const auto base = threadIdx.y * blockDim.x;
  float values[4] = {0.F, 0.F, 0.F, 0.F};
  if (row < rows) {
    for (std::size_t vector = x; vector < width / 4; vector += blockDim.x) {
#pragma unroll
      for (unsigned j = 0; j < 4; ++j) {
        const float value = Read(input[row * width + vector * 4 + j]);
        const float square = value * value;
        values[j] += square;
      }
    }
  }
  float sum = values[0];
#pragma unroll
  for (unsigned j = 1; j < 4; ++j)
    sum += values[j];
  shared[base + x] = sum;
  for (unsigned offset = blockDim.x / 2; offset >= kWave; offset /= 2) {
    __syncthreads();
    if (x < offset) {
      sum += shared[base + x + offset];
      shared[base + x] = sum;
    }
  }
  __syncthreads();
  for (unsigned offset = 1; offset < kWave; offset *= 2)
    sum += __shfl_down(sum, offset, kWave);
  if (x == 0) {
    // Torch stores mean and epsilon addition as separate FP32 tensors.
    const volatile float variance = sum * factor;
    const volatile float stabilized = variance + epsilon;
    // UnaryOpsKernel uses global ::rsqrt(v): on the pinned HIP toolchain
    // this promotes float to the FP64 overload, then rounds back to FP32.
    // rsqrtf differs by one FP32 ULP on real document residuals.
    shared[base] = static_cast<float>(::rsqrt(static_cast<double>(stabilized)));
  }
  __syncthreads();
  const float inverse = shared[base];
  if (row < rows)
    for (std::size_t i = x; i < width; i += blockDim.x)
      output[row * width + i] = Round(
          Rounded(Read(input[row * width + i]) * inverse) * Read(weight[i]));
}

// Match the teacher's vectorized Welford reduction, including its vector and
// warp ordering. Adapted from PyTorch's layer_norm_kernel.cu at a8ec1f47;
// its BSD license is retained under third_party/pytorch-LICENSE.
struct Moments {
  float mean = 0.F;
  float variance_sum = 0.F;
  float count = 0.F;
};
__device__ Moments Combine(Moments b, Moments a) {
  const float delta = b.mean - a.mean;
  const float count = a.count + b.count;
  if (count == 0.F)
    return {};
  // The pinned ROCm teacher enables USE_LAYERNORM_FAST_RECIPROCAL; on
  // gfx1151 that is the hardware reciprocal, not correctly rounded fdiv.
  const float reciprocal = __builtin_amdgcn_rcpf(count);
  const float na = a.count * reciprocal;
  const float nb = b.count * reciprocal;
  return {na * a.mean + nb * b.mean,
          a.variance_sum + b.variance_sum + delta * delta * a.count * nb,
          count};
}
__global__ void VectorNormKernel(const Bf16* input, const Bf16* weight,
                                 const Bf16* bias, Bf16* output,
                                 std::size_t width, float epsilon) {
  __shared__ float shared[12];
  const auto row = std::size_t(blockIdx.x) * width;
  const unsigned thread = threadIdx.x + threadIdx.y * blockDim.x;
  Moments statistics;
  for (std::size_t vector = thread; vector < width / 4;
       vector += blockDim.x * blockDim.y) {
    for (unsigned element = 0; element < 4; ++element) {
      const float value = Read(input[row + vector * 4 + element]);
      const float delta = value - statistics.mean;
      const float count = statistics.count + 1.F;
      const float mean = statistics.mean + delta * __builtin_amdgcn_rcpf(count);
      statistics = {mean, statistics.variance_sum + delta * (value - mean),
                    count};
    }
  }
  for (unsigned offset = kWave / 2; offset; offset /= 2) {
    const Moments other{__shfl_down(statistics.mean, offset, kWave),
                        __shfl_down(statistics.variance_sum, offset, kWave),
                        __shfl_down(statistics.count, offset, kWave)};
    statistics = Combine(statistics, other);
  }
  for (unsigned offset = blockDim.y / 2; offset; offset /= 2) {
    if (threadIdx.x == 0 && threadIdx.y >= offset && threadIdx.y < 2 * offset) {
      const auto y = threadIdx.y - offset;
      shared[2 * y] = statistics.mean;
      shared[2 * y + 1] = statistics.variance_sum;
      shared[blockDim.y + y] = statistics.count;
    }
    __syncthreads();
    if (threadIdx.x == 0 && threadIdx.y < offset)
      statistics = Combine(
          statistics, {shared[2 * threadIdx.y], shared[2 * threadIdx.y + 1],
                       shared[blockDim.y + threadIdx.y]});
    __syncthreads();
  }
  if (thread == 0) {
    shared[0] = statistics.mean;
    shared[1] = statistics.variance_sum / float(width);
  }
  __syncthreads();
  const float inverse = rsqrtf(shared[1] + epsilon);
  for (std::size_t vector = thread; vector < width / 4;
       vector += blockDim.x * blockDim.y)
    for (unsigned element = 0; element < 4; ++element) {
      const auto i = vector * 4 + element;
      output[row + i] = Round(
          Read(weight[i]) * (inverse * (Read(input[row + i]) - shared[0])) +
          (bias ? Read(bias[i]) : 0.F));
    }
}
__global__ void GeluKernel(const Bf16* input, Bf16* output, std::size_t count,
                           bool approximation) {
  const auto i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count)
    return;
  const float x = Read(input[i]);
  const float value =
      approximation
          ? .5F * x *
                (1.F + tanhf(.7978845608028654F * (x + .044715F * x * x * x)))
          : .5F * x * (1.F + erff(x * .7071067811865475F));
  output[i] = Round(value);
}
__global__ void SwiGluKernel(const Bf16* gate, const Bf16* up, Bf16* output,
                             std::size_t count) {
  const auto i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count) {
    const float x = Read(gate[i]);
    output[i] = Round(Rounded(x / (1.F + expf(-x))) * Read(up[i]));
  }
}
__global__ void EmbeddingKernel(const Bf16* table, const std::uint32_t* tokens,
                                Bf16* output, std::size_t width, float scale) {
  const std::size_t row = blockIdx.x;
  for (std::size_t i = threadIdx.x; i < width; i += blockDim.x)
    output[row * width + i] =
        Round(Read(table[std::size_t(tokens[row]) * width + i]) * scale);
}
__global__ void PackedSwiGluKernel(const Bf16* packed, Bf16* output,
                                   std::size_t count, std::size_t width) {
  const auto i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count) {
    const auto offset = (i / width) * width * 2 + i % width;
    const float x = Read(packed[offset]);
    output[i] =
        Round(Rounded(x / (1.F + expf(-x))) * Read(packed[offset + width]));
  }
}
__global__ void RopeKernel(Bf16* query, Bf16* key, std::size_t query_heads,
                           std::size_t key_heads, std::size_t dimension,
                           std::size_t start,
                           const float* inverse_frequencies) {
  const std::size_t row = blockIdx.x;
  const std::size_t head = blockIdx.y;
  const std::size_t i = threadIdx.x;
  if (i >= dimension / 2)
    return;
  const float angle = float(start + row) * inverse_frequencies[i];
  const float cosine = Rounded(cosf(angle));
  const float sine = Rounded(sinf(angle));
  Bf16* values = head < query_heads
                     ? query + (row * query_heads + head) * dimension
                     : key + (row * key_heads + head - query_heads) * dimension;
  const float x = Read(values[i]);
  const float y = Read(values[i + dimension / 2]);
  values[i] = Round(Rounded(x * cosine) + Rounded(-y * sine));
  values[i + dimension / 2] = Round(Rounded(y * cosine) + Rounded(x * sine));
}
__global__ void ArgmaxKernel(const float* logits, std::uint32_t* output,
                             std::size_t vocabulary) {
  __shared__ float maxima[kThreads];
  __shared__ std::uint32_t indices[kThreads];
  const float* row = logits + std::size_t(blockIdx.x) * vocabulary;
  float best = -INFINITY;
  std::uint32_t index = UINT32_MAX;
  for (std::size_t i = threadIdx.x; i < vocabulary; i += blockDim.x) {
    const float value = row[i];
    if (isfinite(value) && (value > best || (value == best && i < index))) {
      best = value;
      index = static_cast<std::uint32_t>(i);
    }
  }
  maxima[threadIdx.x] = best;
  indices[threadIdx.x] = index;
  __syncthreads();
  for (unsigned width = blockDim.x / 2; width; width /= 2) {
    if (threadIdx.x < width) {
      const auto other = threadIdx.x + width;
      if (maxima[other] > maxima[threadIdx.x] ||
          (maxima[other] == maxima[threadIdx.x] &&
           indices[other] < indices[threadIdx.x])) {
        maxima[threadIdx.x] = maxima[other];
        indices[threadIdx.x] = indices[other];
      }
    }
    __syncthreads();
  }
  if (threadIdx.x == 0)
    output[blockIdx.x] = indices[0];
}

// head_major_queries == 0: scores are [query][head][key]; otherwise they are
// [head][query][key] with that many queries.
__global__ void EagerScaleMaskKernel(Bf16* scores, std::size_t count,
                                     std::size_t keys, std::size_t heads,
                                     float scale, bool causal,
                                     std::size_t start,
                                     std::size_t head_major_queries) {
  const auto block = std::size_t(blockIdx.y) * gridDim.x + blockIdx.x;
  const auto i = block * blockDim.x + threadIdx.x;
  if (i < count) {
    const auto query_row =
        head_major_queries ? i / keys % head_major_queries : i / keys / heads;
    const auto key_row = i % keys;
    scores[i] = causal && key_row > start + query_row
                    ? static_cast<Bf16>(0xff7fU)
                    : Round(Read(scores[i]) * scale);
  }
}

// [head][query][dimension] -> [query][head][dimension]: the
// transpose(1, 2).contiguous() after Torch's PV bmm, an exact copy.
__global__ void HeadsToTokensKernel(const Bf16* input, Bf16* output,
                                    std::size_t count, std::size_t queries,
                                    std::size_t heads, std::size_t dimension) {
  const auto block = std::size_t(blockIdx.y) * gridDim.x + blockIdx.x;
  const auto i = block * blockDim.x + threadIdx.x;
  if (i < count) {
    const auto d = i % dimension;
    const auto head = i / dimension % heads;
    const auto query = i / dimension / heads;
    output[i] = input[(head * queries + query) * dimension + d];
  }
}

// For one-query PV, match the pinned Torch repeat_kv().contiguous() layout.
// Probability and output rows already have the same head-major byte order.
__global__ void RepeatValueHeadsKernel(const Bf16* input, Bf16* output,
                                       std::size_t count, std::size_t keys,
                                       std::size_t heads, std::size_t key_heads,
                                       std::size_t dimension) {
  const auto block = std::size_t(blockIdx.y) * gridDim.x + blockIdx.x;
  const auto i = block * blockDim.x + threadIdx.x;
  if (i < count) {
    const auto d = i % dimension;
    const auto key = (i / dimension) % keys;
    const auto head = i / dimension / keys;
    const auto kv_head = head / (heads / key_heads);
    output[i] = input[(key * key_heads + kv_head) * dimension + d];
  }
}

// Match the pinned Torch ROCm SoftMax.cu fast kernels for K > 2048.
// They use 512 threads, ILP=4, __expf, shuffle-down block reductions,
// and an inverse-sum multiplication epilogue. The BSD notice is retained.
template<bool Maximum>
__device__ float TorchSoftmaxBlockReduce(float value, float* shared) {
  constexpr float lowest = -3.4028234663852886e38F;
  for (unsigned offset = kWave / 2; offset; offset /= 2) {
    const float other = __shfl_down(value, offset, kWave);
    if constexpr (Maximum)
      value = value > other ? value : other;
    else
      value += other;
  }
  __syncthreads();
  const auto lane = threadIdx.x % kWave;
  const auto warp = threadIdx.x / kWave;
  if (lane == 0)
    shared[warp] = value;
  __syncthreads();
  value = threadIdx.x < blockDim.x / kWave ? shared[lane]
                                           : (Maximum ? lowest : 0.F);
  if (warp == 0) {
    for (unsigned offset = kWave / 2; offset; offset /= 2) {
      const float other = __shfl_down(value, offset, kWave);
      if constexpr (Maximum)
        value = value > other ? value : other;
      else
        value += other;
    }
  }
  if (threadIdx.x == 0)
    shared[0] = value;
  __syncthreads();
  return shared[0];
}

template<bool Exponentiate>
__device__ float TorchSoftmaxCombine(float accumulator, Bf16 raw,
                                     float maximum) {
  const float value = Read(raw);
  if constexpr (Exponentiate)
    return accumulator + __expf(value - maximum);
  else
    return accumulator > value ? accumulator : value;
}

template<bool Exponentiate>
__device__ float TorchSoftmaxIlpReduce(const Bf16* row, std::size_t keys,
                                       std::size_t shift, float maximum) {
  float accumulator = Exponentiate ? 0.F : -3.4028234663852886e38F;
  if (keys % 4 == 0) {
    // Pinned ROCm dispatches aligned widths to ForwardGmem, which keeps
    // the final partial block in four-element vectors. ForwardFast instead
    // assigns its tail one scalar per thread; those reduction orders differ.
    for (std::size_t vector = threadIdx.x; vector * 4 < keys;
         vector += blockDim.x) {
#pragma unroll
      for (unsigned i = 0; i < 4; ++i)
        accumulator = TorchSoftmaxCombine<Exponentiate>(
            accumulator, row[vector * 4 + i], maximum);
    }
    return accumulator;
  }
  std::size_t size = keys, base = 0;
  if (shift) {
    if (threadIdx.x >= shift)
      accumulator = TorchSoftmaxCombine<Exponentiate>(
          accumulator, row[threadIdx.x - shift], maximum);
    base = blockDim.x - shift;
    size = keys + shift - blockDim.x;
  }
  const auto tail = size % (4 * blockDim.x);
  for (std::size_t vector = threadIdx.x; vector * 4 < size - tail;
       vector += blockDim.x) {
#pragma unroll
    for (unsigned i = 0; i < 4; ++i)
      accumulator = TorchSoftmaxCombine<Exponentiate>(
          accumulator, row[base + vector * 4 + i], maximum);
  }
  for (std::size_t i = size - tail + threadIdx.x; i < size; i += blockDim.x)
    accumulator =
        TorchSoftmaxCombine<Exponentiate>(accumulator, row[base + i], maximum);
  return accumulator;
}

__global__ void EagerLargeSoftmaxKernel(Bf16* scores, std::size_t keys,
                                        std::size_t queries,
                                        std::size_t heads) {
  __shared__ float shared[512 / kWave];
  const auto token_major_row = std::size_t(blockIdx.x);
  auto* row = scores + token_major_row * keys;
  // Torch's converted FP32 scores are contiguous H,Q,K. Match their
  // 16-byte alignment prefix even though native scores remain Q,H,K BF16.
  const auto query = token_major_row / heads;
  const auto head = token_major_row % heads;
  const auto torch_row = head * queries + query;
  const auto shift = (torch_row * keys) % 4;
  const auto local_maximum =
      TorchSoftmaxIlpReduce<false>(row, keys, shift, 0.F);
  const auto maximum = TorchSoftmaxBlockReduce<true>(local_maximum, shared);
  const auto local_sum = TorchSoftmaxIlpReduce<true>(row, keys, shift, maximum);
  const auto sum = TorchSoftmaxBlockReduce<false>(local_sum, shared);
  const float inverse = 1.F / sum;
  for (std::size_t i = threadIdx.x; i < keys; i += blockDim.x)
    row[i] = Round(__expf(Read(row[i]) - maximum) * inverse);
}

// Reduction/element traversal follows PyTorch a8ec1f47 PersistentSoftmax.cuh.
// Its BSD-3-Clause notice is retained under third_party. A warp accumulates
// strided elements before the XOR reduction; a block-wide row reduction has
// different FP32 rounding on real Hy-Memory scores.
template<unsigned Log2>
__global__ void EagerWarpSoftmaxKernel(Bf16* scores, std::size_t keys,
                                       std::size_t rows) {
  constexpr unsigned power = 1U << Log2;
  constexpr unsigned warp = power < kWave ? power : kWave;
  constexpr unsigned iterations = power / warp;
  const auto row = std::size_t(blockIdx.x) * blockDim.y + threadIdx.y;
  if (row >= rows)
    return;
  const auto lane = threadIdx.x;
  auto* values_pointer = scores + row * keys;
  float values[iterations];
  float maximum = -INFINITY;
#pragma unroll
  for (unsigned i = 0; i < iterations; ++i) {
    const auto column = lane + i * warp;
    values[i] = column < keys ? Read(values_pointer[column]) : -INFINITY;
    maximum = maximum > values[i] ? maximum : values[i];
  }
#pragma unroll
  for (unsigned offset = warp / 2; offset; offset /= 2) {
    const float other = __shfl_xor(maximum, offset, warp);
    maximum = maximum > other ? maximum : other;
  }
  float sum = 0.F;
#pragma unroll
  for (unsigned i = 0; i < iterations; ++i) {
    values[i] = expf(values[i] - maximum);
    sum += values[i];
  }
#pragma unroll
  for (unsigned offset = warp / 2; offset; offset /= 2)
    sum += __shfl_xor(sum, offset, warp);
#pragma unroll
  for (unsigned i = 0; i < iterations; ++i) {
    const auto column = lane + i * warp;
    if (column < keys)
      values_pointer[column] = Round(values[i] / sum);
  }
}

__global__ void GatherKernel(const Bf16* input, const std::uint32_t* rows,
                             Bf16* output, std::size_t width) {
  const auto row = std::size_t(blockIdx.x);
  for (std::size_t i = threadIdx.x; i < width; i += blockDim.x)
    output[row * width + i] = input[std::size_t(rows[row]) * width + i];
}
// A pure copy: no arithmetic, so no rounding point.
__global__ void BroadcastRowsKernel(const Bf16* row, Bf16* output,
                                    std::size_t count, std::size_t width) {
  const auto block = std::size_t(blockIdx.y) * gridDim.x + blockIdx.x;
  const auto i = block * blockDim.x + threadIdx.x;
  if (i < count)
    output[i] = row[i % width];
}

unsigned Blocks(std::size_t count) {
  const auto grid = PointwiseLaunchGrid(count, kThreads);
  if (grid.y != 1)
    throw std::overflow_error(
        "HIP operation exceeds a one-dimensional global axis");
  return grid.x;
}
int Int(std::size_t size) {
  if (size > std::size_t(std::numeric_limits<int>::max()))
    throw std::overflow_error("rocBLAS dimension exceeds int");
  return static_cast<int>(size);
}
void LtCheck(hipblasStatus_t status, const char* operation) {
  if (status != HIPBLAS_STATUS_SUCCESS)
    throw std::runtime_error(std::string(operation) + ": hipBLASLt status " +
                             std::to_string(int(status)));
}
// Cleanup must not throw while another GPU failure unwinds; same output as
// Gufo's experimental hip_utils helper.
void LogCleanupError(hipError_t error) noexcept {
  if (error != hipSuccess)
    std::fprintf(stderr, "HIP cleanup failed: %s\n", hipGetErrorString(error));
}
void LogCleanupError(hipblasStatus_t error) noexcept {
  if (error != HIPBLAS_STATUS_SUCCESS)
    std::fprintf(stderr, "hipBLAS cleanup failed: %d\n",
                 static_cast<int>(error));
}
}  // namespace

void Check(hipError_t result, const char* operation) {
  if (result != hipSuccess)
    throw std::runtime_error(std::string(operation) + ": " +
                             hipGetErrorString(result));
}
DeviceBuffer::DeviceBuffer(std::size_t bytes) {
  Resize(bytes);
}
DeviceBuffer::~DeviceBuffer() {
  if (data_)
    LogCleanupError(hipFree(data_));
}
DeviceBuffer::DeviceBuffer(DeviceBuffer&& other) noexcept
    : data_(std::exchange(other.data_, nullptr)),
      bytes_(std::exchange(other.bytes_, 0)) {}
DeviceBuffer& DeviceBuffer::operator=(DeviceBuffer&& other) noexcept {
  if (this != &other) {
    if (data_)
      LogCleanupError(hipFree(data_));
    data_ = std::exchange(other.data_, nullptr);
    bytes_ = std::exchange(other.bytes_, 0);
  }
  return *this;
}
void DeviceBuffer::Resize(std::size_t bytes) {
  if (bytes <= bytes_)
    return;
  if (data_) {
    Check(hipFree(data_), "release unlimited-svg device buffer");
    data_ = nullptr;
    bytes_ = 0;
  }
  void* replacement = nullptr;
  Check(hipMalloc(&replacement, bytes), "allocate unlimited-svg device buffer");
  data_ = replacement;
  bytes_ = bytes;
}
void DeviceBuffer::Upload(std::span<const std::byte> bytes) {
  Resize(bytes.size());
  Check(hipMemcpy(data_, bytes.data(), bytes.size(), hipMemcpyHostToDevice),
        "upload unlimited-svg tensor");
}
void FloatToBf16(const float* input, void* output, std::size_t count,
                 hipStream_t stream) {
  if (count) {
    ConvertKernel<<<Blocks(count), kThreads, 0, stream>>>(
        input, static_cast<Bf16*>(output), count);
    Check(hipGetLastError(), "launch unlimited-svg F32 to BF16 conversion");
  }
}
void Bf16ToFloat(const void* input, float* output, std::size_t count,
                 hipStream_t stream) {
  if (count) {
    ConvertKernel<<<Blocks(count), kThreads, 0, stream>>>(
        static_cast<const Bf16*>(input), output, count);
    Check(hipGetLastError(), "launch unlimited-svg BF16 to F32 conversion");
  }
}
void Scale(const void* input, void* output, std::size_t count, float scale,
           hipStream_t stream) {
  if (count) {
    ScaleKernel<<<Blocks(count), kThreads, 0, stream>>>(
        static_cast<const Bf16*>(input), static_cast<Bf16*>(output), count,
        scale);
    Check(hipGetLastError(), "launch unlimited-svg scaling");
  }
}
void Add(const void* left, const void* right, void* output, std::size_t count,
         float scale, hipStream_t stream) {
  if (count) {
    AddKernel<<<Blocks(count), kThreads, 0, stream>>>(
        static_cast<const Bf16*>(left), static_cast<const Bf16*>(right),
        static_cast<Bf16*>(output), count, scale);
    Check(hipGetLastError(), "launch unlimited-svg residual addition");
  }
}
void Bias(void* values, const void* bias, std::size_t rows, std::size_t width,
          hipStream_t stream) {
  if (rows && width) {
    BiasKernel<<<Blocks(rows * width), kThreads, 0, stream>>>(
        static_cast<Bf16*>(values), static_cast<const Bf16*>(bias),
        rows * width, width);
    Check(hipGetLastError(), "launch unlimited-svg bias");
  }
}
void LayerNorm(const void* input, const void* weight, const void* bias,
               void* output, std::size_t rows, std::size_t width, float epsilon,
               hipStream_t stream) {
  if (!rows)
    return;
  if (width % 4 == 0)
    VectorNormKernel<<<Int(rows), dim3(kWave, kThreads / kWave), 0, stream>>>(
        static_cast<const Bf16*>(input), static_cast<const Bf16*>(weight),
        static_cast<const Bf16*>(bias), static_cast<Bf16*>(output), width,
        epsilon);
  else
    NormKernel<<<Int(rows), kThreads, 0, stream>>>(
        static_cast<const Bf16*>(input), static_cast<const Bf16*>(weight),
        static_cast<const Bf16*>(bias), static_cast<Bf16*>(output), width,
        epsilon, false);
  Check(hipGetLastError(), "launch unlimited-svg layer normalization");
}
// The torch-ordered path assumes bit_floor(width / 4) >= kWave (one full
// wave per row in the __shfl_down tree): width >= 128. TextDecoder refuses
// hidden < 128 (ValidateDecoderConfig in text.hip); the model uses 1280.
void RmsNorm(const void* input, const void* weight, void* output,
             std::size_t rows, std::size_t width, float epsilon,
             hipStream_t stream, bool canonical_single_query) {
  if (rows && (width % 4 == 0)) {
    const auto dispatch_rows = canonical_single_query ? 1 : rows;
    const auto dim0 = std::min<std::size_t>(std::bit_floor(width / 4), 512);
    const auto dim1 = std::min<std::size_t>(std::bit_floor(dispatch_rows), 512);
    const auto initial_width = std::min<std::size_t>(dim0, kWave);
    const auto height = std::min<std::size_t>(dim1, 512 / initial_width);
    const auto block_width = std::min<std::size_t>(dim0, 512 / height);
    const float factor = float(dispatch_rows) / float(dispatch_rows * width);
    TorchRmsKernel<<<dim3(Int((rows + height - 1) / height)),
                     dim3(Int(block_width), Int(height)), 0, stream>>>(
        static_cast<const Bf16*>(input), static_cast<const Bf16*>(weight),
        static_cast<Bf16*>(output), rows, width, factor, epsilon);
  } else if (rows)
    NormKernel<<<Int(rows), kThreads, 0, stream>>>(
        static_cast<const Bf16*>(input), static_cast<const Bf16*>(weight),
        nullptr, static_cast<Bf16*>(output), width, epsilon, true);
  if (rows)
    Check(hipGetLastError(), "launch unlimited-svg RMS normalization");
}
void Gelu(const void* input, void* output, std::size_t count,
          bool approximation, hipStream_t stream) {
  if (count) {
    GeluKernel<<<Blocks(count), kThreads, 0, stream>>>(
        static_cast<const Bf16*>(input), static_cast<Bf16*>(output), count,
        approximation);
    Check(hipGetLastError(), "launch unlimited-svg GELU");
  }
}
void SwiGlu(const void* gate, const void* up, void* output, std::size_t count,
            hipStream_t stream) {
  if (count) {
    SwiGluKernel<<<Blocks(count), kThreads, 0, stream>>>(
        static_cast<const Bf16*>(gate), static_cast<const Bf16*>(up),
        static_cast<Bf16*>(output), count);
    Check(hipGetLastError(), "launch unlimited-svg SwiGLU");
  }
}
void Embedding(const void* table, const std::uint32_t* tokens, void* output,
               std::size_t rows, std::size_t width, float scale,
               hipStream_t stream) {
  if (rows) {
    EmbeddingKernel<<<Int(rows), kThreads, 0, stream>>>(
        static_cast<const Bf16*>(table), tokens, static_cast<Bf16*>(output),
        width, scale);
    Check(hipGetLastError(), "launch unlimited-svg embedding");
  }
}
void PackedSwiGlu(const void* packed, void* output, std::size_t rows,
                  std::size_t width, hipStream_t stream) {
  if (rows && width) {
    PackedSwiGluKernel<<<Blocks(rows * width), kThreads, 0, stream>>>(
        static_cast<const Bf16*>(packed), static_cast<Bf16*>(output),
        rows * width, width);
    Check(hipGetLastError(), "launch unlimited-svg packed SwiGLU");
  }
}
DeviceBuffer RopeFrequencies(std::size_t dimension, float theta) {
  // The reference constructs inv_freq on the CPU before transferring its
  // nonpersistent buffer; rope_table.hpp holds those captured F32 bits. Only
  // the checkpoint's own profile is accepted.
  if (dimension != 2 * detail::kRopeInverseFrequencyBits.size() ||
      theta != 10000.F)
    throw std::invalid_argument(
        "unlimited-svg: RoPE requires head width 128 and theta 10000");
  std::vector<float> frequencies(dimension / 2);
  for (std::size_t i = 0; i < frequencies.size(); ++i)
    frequencies[i] = std::bit_cast<float>(detail::kRopeInverseFrequencyBits[i]);
  DeviceBuffer result;
  result.Upload(std::as_bytes(std::span(frequencies)));
  return result;
}
void Rope(void* query, void* key, std::size_t rows, std::size_t query_heads,
          std::size_t key_heads, std::size_t dimension, std::size_t start,
          const float* frequencies, hipStream_t stream) {
  if (dimension > 512 || dimension % 2)
    throw std::invalid_argument(
        "unlimited-svg RoPE requires even head width <=512");
  if (rows) {
    RopeKernel<<<dim3(Int(rows), Int(query_heads + key_heads)), kThreads, 0,
                 stream>>>(static_cast<Bf16*>(query), static_cast<Bf16*>(key),
                           query_heads, key_heads, dimension, start,
                           frequencies);
    Check(hipGetLastError(), "launch unlimited-svg rotary embedding");
  }
}
void WriteKv(const void* keys, const void* values, void* cache_keys,
             void* cache_values, std::size_t rows, std::size_t width,
             std::size_t start, hipStream_t stream) {
  Check(hipMemcpyAsync(static_cast<Bf16*>(cache_keys) + start * width, keys,
                       rows * width * 2, hipMemcpyDeviceToDevice, stream),
        "append unlimited-svg keys");
  Check(hipMemcpyAsync(static_cast<Bf16*>(cache_values) + start * width, values,
                       rows * width * 2, hipMemcpyDeviceToDevice, stream),
        "append unlimited-svg values");
}
void Argmax(const float* logits, std::uint32_t* tokens, std::size_t rows,
            std::size_t vocabulary, hipStream_t stream) {
  if (rows) {
    ArgmaxKernel<<<Int(rows), kThreads, 0, stream>>>(logits, tokens,
                                                     vocabulary);
    Check(hipGetLastError(), "launch unlimited-svg argmax");
  }
}

void Gather(const void* input, const std::uint32_t* rows, void* output,
            std::size_t count, std::size_t width, hipStream_t stream) {
  if (count) {
    GatherKernel<<<Int(count), kThreads, 0, stream>>>(
        static_cast<const Bf16*>(input), rows, static_cast<Bf16*>(output),
        width);
    Check(hipGetLastError(), "launch unlimited-svg expert gather");
  }
}
void BroadcastRows(const void* row, void* output, std::size_t rows,
                   std::size_t width, hipStream_t stream) {
  if (!rows || !width)
    return;
  if (rows > std::numeric_limits<std::size_t>::max() / width)
    throw std::overflow_error("unlimited-svg: row broadcast size overflows");
  const auto count = rows * width;
  const auto grid = PointwiseLaunchGrid(count, kThreads);
  BroadcastRowsKernel<<<dim3(grid.x, grid.y), kThreads, 0, stream>>>(
      static_cast<const Bf16*>(row), static_cast<Bf16*>(output), count, width);
  Check(hipGetLastError(), "launch unlimited-svg row broadcast");
}

struct Blas::Impl {
  struct Plan {
    hipblasLtMatmulDesc_t operation = nullptr;
    hipblasLtMatrixLayout_t weight = nullptr, input = nullptr, output = nullptr;
    hipblasLtMatmulAlgo_t algorithm{};
    ~Plan() {
      if (operation)
        LogCleanupError(hipblasLtMatmulDescDestroy(operation));
      if (weight)
        LogCleanupError(hipblasLtMatrixLayoutDestroy(weight));
      if (input)
        LogCleanupError(hipblasLtMatrixLayoutDestroy(input));
      if (output)
        LogCleanupError(hipblasLtMatrixLayoutDestroy(output));
    }
  };
  hipblasLtHandle_t handle = nullptr;
  DeviceBuffer workspace{kWorkspaceBytes}, scores, repeated_values;
  std::map<std::tuple<std::size_t, std::size_t, std::size_t>,
           std::unique_ptr<Plan>>
      plans;
  std::map<std::tuple<bool, std::size_t, std::size_t, std::size_t, std::size_t,
                      std::size_t, bool>,
           std::unique_ptr<Plan>>
      attention_plans;
  std::map<std::tuple<bool, std::size_t, std::size_t, std::size_t, std::size_t,
                      std::size_t>,
           std::unique_ptr<Plan>>
      head_major_plans;
  // Vision batched products: (scores?, batch, queries, keys, dimension, and
  // the batch and row strides of A, B and D).
  std::map<std::tuple<bool, std::size_t, std::size_t, std::size_t, std::size_t,
                      std::size_t, std::size_t, std::size_t, std::size_t,
                      std::size_t, std::size_t>,
           std::unique_ptr<Plan>>
      batched_plans;
  // --svg-precision fp32: FP32-output plans (float_ops.hpp) and their
  // grow-only scratch: the bf16 split of the input, the stacked partial
  // products and the FP32 attention scores.
  struct F32Problem {
    bool transpose_a;
    hipDataType inputs;  // A and B: HIP_R_16BF or HIP_R_32F; D is FP32
    std::size_t m, n, k, lda, ldb, ldd;
    std::int64_t stride_a, stride_b, stride_d;
    int batch;
  };
  using F32Key =
      std::tuple<bool, int, std::size_t, std::size_t, std::size_t, std::size_t,
                 std::size_t, std::size_t, std::int64_t, std::int64_t,
                 std::int64_t, int>;
  static F32Key KeyOf(const F32Problem& p) {
    return {p.transpose_a, int(p.inputs), p.m,        p.n,
            p.k,           p.lda,         p.ldb,      p.ldd,
            p.stride_a,    p.stride_b,    p.stride_d, p.batch};
  }
  std::map<F32Key, std::unique_ptr<Plan>> f32_plans;
  DeviceBuffer split_input, split_output, float_scores;
  Impl() {
    try {
      LtCheck(hipblasLtCreate(&handle),
              "create unlimited-svg hipBLASLt handle");
    } catch (...) {
      if (handle)
        LogCleanupError(hipblasLtDestroy(handle));
      throw;
    }
  }
  ~Impl() {
    f32_plans.clear();
    batched_plans.clear();
    attention_plans.clear();
    head_major_plans.clear();
    plans.clear();
    if (handle)
      LogCleanupError(hipblasLtDestroy(handle));
  }
  Plan& Resolve(std::size_t rows, std::size_t out, std::size_t in) {
    const auto key = std::make_tuple(rows, out, in);
    if (auto found = plans.find(key); found != plans.end())
      return *found->second;
    auto plan = std::make_unique<Plan>();
    LtCheck(hipblasLtMatmulDescCreate(&plan->operation, HIPBLAS_COMPUTE_32F,
                                      HIP_R_32F),
            "create unlimited-svg matmul descriptor");
    const hipblasOperation_t transposed = HIPBLAS_OP_T, ordinary = HIPBLAS_OP_N;
    LtCheck(hipblasLtMatmulDescSetAttribute(plan->operation,
                                            HIPBLASLT_MATMUL_DESC_TRANSA,
                                            &transposed, sizeof(transposed)),
            "set unlimited-svg weight transpose");
    LtCheck(hipblasLtMatmulDescSetAttribute(plan->operation,
                                            HIPBLASLT_MATMUL_DESC_TRANSB,
                                            &ordinary, sizeof(ordinary)),
            "set unlimited-svg input layout");
    const auto dtype = HIP_R_16BF;
    LtCheck(hipblasLtMatrixLayoutCreate(&plan->weight, dtype, in, out, Int(in)),
            "create unlimited-svg weight layout");
    LtCheck(hipblasLtMatrixLayoutCreate(&plan->input, dtype, in, rows, Int(in)),
            "create unlimited-svg input layout");
    LtCheck(
        hipblasLtMatrixLayoutCreate(&plan->output, dtype, out, rows, Int(out)),
        "create unlimited-svg output layout");
    hipblasLtMatmulPreference_t preference = nullptr;
    LtCheck(hipblasLtMatmulPreferenceCreate(&preference),
            "create unlimited-svg matmul preference");
    constexpr auto bytes = kWorkspaceBytes;
    const auto status = hipblasLtMatmulPreferenceSetAttribute(
        preference, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &bytes,
        sizeof(bytes));
    if (status != HIPBLAS_STATUS_SUCCESS) {
      LogCleanupError(hipblasLtMatmulPreferenceDestroy(preference));
      LtCheck(status, "set unlimited-svg matmul workspace");
    }
    hipblasLtMatmulHeuristicResult_t result{};
    int returned = 0;
    const auto heuristic = hipblasLtMatmulAlgoGetHeuristic(
        handle, plan->operation, plan->weight, plan->input, plan->output,
        plan->output, preference, 1, &result, &returned);
    LogCleanupError(hipblasLtMatmulPreferenceDestroy(preference));
    LtCheck(heuristic, "select unlimited-svg matmul algorithm");
    if (returned != 1 || result.state != HIPBLAS_STATUS_SUCCESS)
      throw std::runtime_error(
          "hipBLASLt has no unlimited-svg algorithm for this shape");
    plan->algorithm = result.algo;
    return *plans.emplace(key, std::move(plan)).first->second;
  }
  // strided_values (one-query PV, key heads == query heads): the value
  // operand is read in place from the token-major cache (ld heads * dim,
  // batch stride dim) instead of from the repeat_kv().contiguous() copy.
  Plan& ResolveAttention(bool query_key, std::size_t queries, std::size_t keys,
                         std::size_t heads, std::size_t key_heads,
                         std::size_t dimension, bool strided_values = false) {
    const auto key = std::make_tuple(query_key, queries, keys, heads, key_heads,
                                     dimension, strided_values);
    if (auto found = attention_plans.find(key); found != attention_plans.end())
      return *found->second;
    const auto inner = query_key ? dimension : keys;
    const auto out_width = query_key ? keys : dimension;
    const bool repeated_pv = !query_key && queries == 1;
    const bool strided_pv = repeated_pv && strided_values;
    auto plan = std::make_unique<Plan>();
    LtCheck(hipblasLtMatmulDescCreate(&plan->operation, HIPBLAS_COMPUTE_32F,
                                      HIP_R_32F),
            "create unlimited-svg attention descriptor");
    const auto transpose_a = query_key ? HIPBLAS_OP_T : HIPBLAS_OP_N;
    const auto ordinary = HIPBLAS_OP_N;
    LtCheck(hipblasLtMatmulDescSetAttribute(plan->operation,
                                            HIPBLASLT_MATMUL_DESC_TRANSA,
                                            &transpose_a, sizeof(transpose_a)),
            "set unlimited-svg attention operationA");
    LtCheck(hipblasLtMatmulDescSetAttribute(plan->operation,
                                            HIPBLASLT_MATMUL_DESC_TRANSB,
                                            &ordinary, sizeof(ordinary)),
            "set unlimited-svg attention operationB");
    LtCheck(hipblasLtMatrixLayoutCreate(
                &plan->weight, HIP_R_16BF, dimension, keys,
                Int(repeated_pv && !strided_pv ? dimension
                                               : key_heads * dimension)),
            "create unlimited-svg attention value layout");
    LtCheck(
        hipblasLtMatrixLayoutCreate(&plan->input, HIP_R_16BF, inner, queries,
                                    Int(repeated_pv ? inner : heads * inner)),
        "create unlimited-svg attention probability layout");
    LtCheck(hipblasLtMatrixLayoutCreate(
                &plan->output, HIP_R_16BF, out_width, queries,
                Int(repeated_pv ? out_width : heads * out_width)),
            "create unlimited-svg attention output layout");
    const int batch = Int(repeated_pv ? heads : heads / key_heads);
    for (const auto [layout, stride] :
         {std::pair{plan->weight,
                    strided_pv ? static_cast<std::int64_t>(dimension)
                    : repeated_pv
                        ? static_cast<std::int64_t>(keys * dimension)
                        : std::int64_t{0}},
          std::pair{plan->input, static_cast<std::int64_t>(inner)},
          std::pair{plan->output, static_cast<std::int64_t>(out_width)}}) {
      LtCheck(hipblasLtMatrixLayoutSetAttribute(
                  layout, HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch,
                  sizeof(batch)),
              "set unlimited-svg attention batch count");
      LtCheck(hipblasLtMatrixLayoutSetAttribute(
                  layout, HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride,
                  sizeof(stride)),
              "set unlimited-svg attention batch stride");
    }
    hipblasLtMatmulPreference_t preference = nullptr;
    LtCheck(hipblasLtMatmulPreferenceCreate(&preference),
            "create unlimited-svg attention preference");
    constexpr auto bytes = kWorkspaceBytes;
    const auto status = hipblasLtMatmulPreferenceSetAttribute(
        preference, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &bytes,
        sizeof(bytes));
    if (status != HIPBLAS_STATUS_SUCCESS) {
      LogCleanupError(hipblasLtMatmulPreferenceDestroy(preference));
      LtCheck(status, "set unlimited-svg attention workspace");
    }
    // Pinned Torch ROCm bgemm requests one Lt heuristic with an 80 MiB
    // workspace limit and leaves alignment/reduction preferences at defaults.
    hipblasLtMatmulHeuristicResult_t result{};
    int returned = 0;
    const auto heuristic = hipblasLtMatmulAlgoGetHeuristic(
        handle, plan->operation, plan->weight, plan->input, plan->output,
        plan->output, preference, 1, &result, &returned);
    LogCleanupError(hipblasLtMatmulPreferenceDestroy(preference));
    LtCheck(heuristic, "select unlimited-svg attention algorithm");
    if (returned != 1 || result.state != HIPBLAS_STATUS_SUCCESS)
      throw std::runtime_error(
          "hipBLASLt has no unlimited-svg attention algorithm for this shape");
    plan->algorithm = result.algo;
    return *attention_plans.emplace(key, std::move(plan)).first->second;
  }
  // Multi-head prefill with the strided-batched calls of the pinned Torch
  // eager attention (transformers 4.46.3 LlamaAttention; repeat_kv is a no-op
  // when key heads equal query heads), batch = heads, column-major views:
  //   QK: D = scores[h] (keys x queries, ld keys, batch stride queries*keys)
  //       = op_T(A = key[h] (dim x keys, ld heads*dim, stride dim))
  //         * B = query[h] (dim x queries, ld heads*dim, stride dim)
  //   PV: D = output[h] (dim x queries, ld dim, stride queries*dim)
  //       = A = value[h] (dim x keys, ld heads*dim, stride dim)
  //         * B = probabilities[h] (keys x queries, ld keys, stride
  //         queries*keys)
  // Measured on 2026-12-09 with HIPBLASLT_LOG_MASK=32: Torch issues exactly
  // these two problems for this model's prefill.
  Plan& ResolveHeadMajor(bool query_key, std::size_t queries, std::size_t keys,
                         std::size_t heads, std::size_t dimension) {
    const auto key = std::make_tuple(query_key, queries, keys, heads,
                                     std::size_t{0}, dimension);
    if (auto found = head_major_plans.find(key);
        found != head_major_plans.end())
      return *found->second;
    auto plan = std::make_unique<Plan>();
    LtCheck(hipblasLtMatmulDescCreate(&plan->operation, HIPBLAS_COMPUTE_32F,
                                      HIP_R_32F),
            "create unlimited-svg head-major attention descriptor");
    const auto transpose_a = query_key ? HIPBLAS_OP_T : HIPBLAS_OP_N;
    const auto ordinary = HIPBLAS_OP_N;
    LtCheck(hipblasLtMatmulDescSetAttribute(plan->operation,
                                            HIPBLASLT_MATMUL_DESC_TRANSA,
                                            &transpose_a, sizeof(transpose_a)),
            "set unlimited-svg head-major operationA");
    LtCheck(hipblasLtMatmulDescSetAttribute(plan->operation,
                                            HIPBLASLT_MATMUL_DESC_TRANSB,
                                            &ordinary, sizeof(ordinary)),
            "set unlimited-svg head-major operationB");
    const auto token = static_cast<std::int64_t>(heads * dimension);
    struct Shape {
      std::uint64_t rows, columns;
      std::int64_t ld, stride;
    };
    const Shape a{dimension, keys, token, static_cast<std::int64_t>(dimension)};
    const Shape b = query_key
                        ? Shape{dimension, queries, token,
                                static_cast<std::int64_t>(dimension)}
                        : Shape{keys, queries, static_cast<std::int64_t>(keys),
                                static_cast<std::int64_t>(queries * keys)};
    const Shape d =
        query_key
            ? Shape{keys, queries, static_cast<std::int64_t>(keys),
                    static_cast<std::int64_t>(queries * keys)}
            : Shape{dimension, queries, static_cast<std::int64_t>(dimension),
                    static_cast<std::int64_t>(queries * dimension)};
    const int batch = Int(heads);
    for (auto [layout, shape] :
         {std::pair{&plan->weight, a}, std::pair{&plan->input, b},
          std::pair{&plan->output, d}}) {
      LtCheck(hipblasLtMatrixLayoutCreate(layout, HIP_R_16BF, shape.rows,
                                          shape.columns, shape.ld),
              "create unlimited-svg head-major layout");
      LtCheck(hipblasLtMatrixLayoutSetAttribute(
                  *layout, HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch,
                  sizeof(batch)),
              "set unlimited-svg head-major batch count");
      LtCheck(hipblasLtMatrixLayoutSetAttribute(
                  *layout, HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
                  &shape.stride, sizeof(shape.stride)),
              "set unlimited-svg head-major batch stride");
    }
    hipblasLtMatmulPreference_t preference = nullptr;
    LtCheck(hipblasLtMatmulPreferenceCreate(&preference),
            "create unlimited-svg head-major preference");
    constexpr auto bytes = kWorkspaceBytes;
    const auto status = hipblasLtMatmulPreferenceSetAttribute(
        preference, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &bytes,
        sizeof(bytes));
    if (status != HIPBLAS_STATUS_SUCCESS) {
      LogCleanupError(hipblasLtMatmulPreferenceDestroy(preference));
      LtCheck(status, "set unlimited-svg head-major workspace");
    }
    hipblasLtMatmulHeuristicResult_t result{};
    int returned = 0;
    const auto heuristic = hipblasLtMatmulAlgoGetHeuristic(
        handle, plan->operation, plan->weight, plan->input, plan->output,
        plan->output, preference, 1, &result, &returned);
    LogCleanupError(hipblasLtMatmulPreferenceDestroy(preference));
    LtCheck(heuristic, "select unlimited-svg head-major algorithm");
    if (returned != 1 || result.state != HIPBLAS_STATUS_SUCCESS)
      throw std::runtime_error(
          "hipBLASLt has no unlimited-svg head-major algorithm for this shape");
    plan->algorithm = result.algo;
    return *head_major_plans.emplace(key, std::move(plan)).first->second;
  }
  // Column-major D[m][n] (FP32, ld ldd) = op(A)[m][k] * B[k][n], batched
  // with the given element strides when batch > 1.
  Plan& ResolveF32(const F32Problem& p) {
    const auto key = KeyOf(p);
    if (auto found = f32_plans.find(key); found != f32_plans.end())
      return *found->second;
    auto plan = std::make_unique<Plan>();
    LtCheck(hipblasLtMatmulDescCreate(&plan->operation, HIPBLAS_COMPUTE_32F,
                                      HIP_R_32F),
            "create unlimited-svg FP32 descriptor");
    const auto transpose_a = p.transpose_a ? HIPBLAS_OP_T : HIPBLAS_OP_N;
    const auto ordinary = HIPBLAS_OP_N;
    LtCheck(hipblasLtMatmulDescSetAttribute(plan->operation,
                                            HIPBLASLT_MATMUL_DESC_TRANSA,
                                            &transpose_a, sizeof(transpose_a)),
            "set unlimited-svg FP32 operationA");
    LtCheck(hipblasLtMatmulDescSetAttribute(plan->operation,
                                            HIPBLASLT_MATMUL_DESC_TRANSB,
                                            &ordinary, sizeof(ordinary)),
            "set unlimited-svg FP32 operationB");
    struct Shape {
      hipblasLtMatrixLayout_t* layout;
      hipDataType type;
      std::size_t rows, columns, ld;
      std::int64_t stride;
    };
    const Shape shapes[] = {
        {&plan->weight, p.inputs, p.transpose_a ? p.k : p.m,
         p.transpose_a ? p.m : p.k, p.lda, p.stride_a},
        {&plan->input, p.inputs, p.k, p.n, p.ldb, p.stride_b},
        {&plan->output, HIP_R_32F, p.m, p.n, p.ldd, p.stride_d}};
    for (const auto& shape : shapes) {
      LtCheck(hipblasLtMatrixLayoutCreate(shape.layout, shape.type, shape.rows,
                                          shape.columns, Int(shape.ld)),
              "create unlimited-svg FP32 layout");
      if (p.batch > 1) {
        LtCheck(hipblasLtMatrixLayoutSetAttribute(
                    *shape.layout, HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT,
                    &p.batch, sizeof(p.batch)),
                "set unlimited-svg FP32 batch count");
        LtCheck(hipblasLtMatrixLayoutSetAttribute(
                    *shape.layout, HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
                    &shape.stride, sizeof(shape.stride)),
                "set unlimited-svg FP32 batch stride");
      }
    }
    hipblasLtMatmulPreference_t preference = nullptr;
    LtCheck(hipblasLtMatmulPreferenceCreate(&preference),
            "create unlimited-svg FP32 preference");
    constexpr auto bytes = kWorkspaceBytes;
    const auto status = hipblasLtMatmulPreferenceSetAttribute(
        preference, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &bytes,
        sizeof(bytes));
    if (status != HIPBLAS_STATUS_SUCCESS) {
      LogCleanupError(hipblasLtMatmulPreferenceDestroy(preference));
      LtCheck(status, "set unlimited-svg FP32 workspace");
    }
    hipblasLtMatmulHeuristicResult_t result{};
    int returned = 0;
    const auto heuristic = hipblasLtMatmulAlgoGetHeuristic(
        handle, plan->operation, plan->weight, plan->input, plan->output,
        plan->output, preference, 1, &result, &returned);
    LogCleanupError(hipblasLtMatmulPreferenceDestroy(preference));
    LtCheck(heuristic, "select unlimited-svg FP32 algorithm");
    if (returned != 1 || result.state != HIPBLAS_STATUS_SUCCESS)
      throw std::runtime_error(
          "unlimited-svg: hipBLASLt has no FP32-output algorithm for m=" +
          std::to_string(p.m) + " n=" + std::to_string(p.n) +
          " k=" + std::to_string(p.k) + " batch=" + std::to_string(p.batch));
    plan->algorithm = result.algo;
    return *f32_plans.emplace(key, std::move(plan)).first->second;
  }
  void RunF32(Plan& plan, const void* a, const void* b, float beta, float* d,
              hipStream_t stream) {
    constexpr float alpha = 1.F;
    LtCheck(hipblasLtMatmul(handle, plan.operation, &alpha, a, plan.weight, b,
                            plan.input, &beta, d, plan.output, d, plan.output,
                            &plan.algorithm, workspace.data(), workspace.size(),
                            stream),
            "unlimited-svg FP32 matmul");
  }
  // Grow-only, after the device is idle: a replaced buffer may still be read
  // by queued work.
  static void Grow(DeviceBuffer& buffer, std::size_t bytes) {
    if (bytes <= buffer.size())
      return;
    Check(hipDeviceSynchronize(), "wait before growing unlimited-svg scratch");
    buffer.Resize(bytes);
  }
  // beta 0: output = input * weight^T. beta 1: output += input * weight^T,
  // with output read as C and written as D (same pointer, same layout), so a
  // preloaded bias joins the FP32 accumulation and is rounded once.
  void Linear(const void* input, const void* weight, void* output,
              std::size_t rows, std::size_t out, std::size_t in, float beta,
              hipStream_t stream) {
    if (!rows || !out || !in)
      throw std::invalid_argument("empty unlimited-svg affine");
    auto& plan = Resolve(rows, out, in);
    constexpr float alpha = 1.F;
    LtCheck(hipblasLtMatmul(handle, plan.operation, &alpha, weight, plan.weight,
                            input, plan.input, &beta, output, plan.output,
                            output, plan.output, &plan.algorithm,
                            workspace.data(), workspace.size(), stream),
            "unlimited-svg native affine");
  }
  // Strided-batch plan for the vision attention products, patterned on
  // ResolveAttention. Column-major view of token-major data:
  //   scores: D[k][q] (ld keys, FP32) = op_T(A = key[d][k], ld key_row_stride)
  //           * B = query[d][q] (ld query_row_stride), bf16 inputs.
  //   apply:  D[d][q] (ld output_row_stride, bf16) = A = value[d][k]
  //           (ld value_row_stride) * B = probabilities[k][q] (ld keys).
  Plan& ResolveBatched(bool scores, std::size_t batch, std::size_t queries,
                       std::size_t keys, std::size_t dimension,
                       std::size_t a_stride, std::size_t a_row_stride,
                       std::size_t b_stride, std::size_t b_row_stride,
                       std::size_t d_stride, std::size_t d_row_stride) {
    const auto key = std::make_tuple(scores, batch, queries, keys, dimension,
                                     a_stride, a_row_stride, b_stride,
                                     b_row_stride, d_stride, d_row_stride);
    if (auto found = batched_plans.find(key); found != batched_plans.end())
      return *found->second;
    const auto shape = std::string(scores ? "scores" : "apply") +
                       " batch=" + std::to_string(batch) +
                       " queries=" + std::to_string(queries) +
                       " keys=" + std::to_string(keys) +
                       " dimension=" + std::to_string(dimension);
    auto plan = std::make_unique<Plan>();
    LtCheck(hipblasLtMatmulDescCreate(&plan->operation, HIPBLAS_COMPUTE_32F,
                                      HIP_R_32F),
            "create unlimited-svg batched descriptor");
    const auto transpose_a = scores ? HIPBLAS_OP_T : HIPBLAS_OP_N;
    const auto ordinary = HIPBLAS_OP_N;
    LtCheck(hipblasLtMatmulDescSetAttribute(plan->operation,
                                            HIPBLASLT_MATMUL_DESC_TRANSA,
                                            &transpose_a, sizeof(transpose_a)),
            "set unlimited-svg batched operationA");
    LtCheck(hipblasLtMatmulDescSetAttribute(plan->operation,
                                            HIPBLASLT_MATMUL_DESC_TRANSB,
                                            &ordinary, sizeof(ordinary)),
            "set unlimited-svg batched operationB");
    // A: dimension x keys in both products (key or value rows).
    LtCheck(hipblasLtMatrixLayoutCreate(&plan->weight, HIP_R_16BF, dimension,
                                        keys, Int(a_row_stride)),
            "create unlimited-svg batched A layout");
    // B: query (dimension x queries) or probabilities (keys x queries).
    LtCheck(hipblasLtMatrixLayoutCreate(&plan->input, HIP_R_16BF,
                                        scores ? dimension : keys, queries,
                                        Int(b_row_stride)),
            "create unlimited-svg batched B layout");
    // D: FP32 scores (keys x queries) or bf16 output (dimension x queries).
    LtCheck(hipblasLtMatrixLayoutCreate(
                &plan->output, scores ? HIP_R_32F : HIP_R_16BF,
                scores ? keys : dimension, queries, Int(d_row_stride)),
            "create unlimited-svg batched D layout");
    const int count = Int(batch);
    for (const auto [layout, stride] :
         {std::pair{plan->weight, std::int64_t(Int(a_stride))},
          std::pair{plan->input, std::int64_t(Int(b_stride))},
          std::pair{plan->output, std::int64_t(Int(d_stride))}}) {
      LtCheck(hipblasLtMatrixLayoutSetAttribute(
                  layout, HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &count,
                  sizeof(count)),
              "set unlimited-svg batched batch count");
      LtCheck(hipblasLtMatrixLayoutSetAttribute(
                  layout, HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride,
                  sizeof(stride)),
              "set unlimited-svg batched batch stride");
    }
    hipblasLtMatmulPreference_t preference = nullptr;
    LtCheck(hipblasLtMatmulPreferenceCreate(&preference),
            "create unlimited-svg batched preference");
    constexpr auto bytes = kWorkspaceBytes;
    const auto status = hipblasLtMatmulPreferenceSetAttribute(
        preference, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &bytes,
        sizeof(bytes));
    if (status != HIPBLAS_STATUS_SUCCESS) {
      LogCleanupError(hipblasLtMatmulPreferenceDestroy(preference));
      LtCheck(status, "set unlimited-svg batched workspace");
    }
    hipblasLtMatmulHeuristicResult_t result{};
    int returned = 0;
    const auto heuristic = hipblasLtMatmulAlgoGetHeuristic(
        handle, plan->operation, plan->weight, plan->input, plan->output,
        plan->output, preference, 1, &result, &returned);
    LogCleanupError(hipblasLtMatmulPreferenceDestroy(preference));
    LtCheck(heuristic, "select unlimited-svg batched algorithm");
    if (returned != 1 || result.state != HIPBLAS_STATUS_SUCCESS)
      throw std::runtime_error(
          "unlimited-svg: hipBLASLt has no algorithm for " + shape);
    plan->algorithm = result.algo;
    return *batched_plans.emplace(key, std::move(plan)).first->second;
  }
};

Blas::Blas() : impl_(std::make_unique<Impl>()) {}
Blas::~Blas() = default;
std::size_t Blas::ScratchBytes() const noexcept {
  return impl_->workspace.size() + impl_->scores.size() +
         impl_->repeated_values.size() + impl_->split_input.size() +
         impl_->split_output.size() + impl_->float_scores.size();
}
namespace {
std::size_t CheckedProduct(std::initializer_list<std::size_t> terms) {
  std::size_t product = 1;
  for (const auto term : terms) {
    if (term && product > std::numeric_limits<std::size_t>::max() / term)
      throw std::overflow_error("unlimited-svg: FP32 scratch size overflows");
    product *= term;
  }
  return product;
}
std::size_t CheckedSum(std::initializer_list<std::size_t> terms) {
  std::size_t total = 0;
  for (const auto term : terms) {
    if (term > std::numeric_limits<std::size_t>::max() - total)
      throw std::overflow_error("unlimited-svg: FP32 scratch size overflows");
    total += term;
  }
  return total;
}
}  // namespace
std::size_t Blas::ScratchBytesForF32(std::size_t max_rows,
                                     std::size_t max_input,
                                     std::size_t max_output,
                                     std::size_t max_score_elements) {
  const auto stacked = std::min(max_rows, kStackedRows);
  return CheckedSum(
      {CheckedProduct({3, max_rows, max_input, sizeof(Bf16)}),
       CheckedProduct({3, stacked, max_output, sizeof(float)}),
       CheckedProduct({max_score_elements, sizeof(float)})});
}
void Blas::ReserveF32(std::size_t max_rows, std::size_t max_input,
                      std::size_t max_output, std::size_t max_score_elements) {
  (void)ScratchBytesForF32(max_rows, max_input, max_output,
                           max_score_elements);
  const auto stacked = std::min(max_rows, kStackedRows);
  Impl::Grow(impl_->split_input,
             CheckedProduct({3, max_rows, max_input, sizeof(Bf16)}));
  Impl::Grow(impl_->split_output,
             CheckedProduct({3, stacked, max_output, sizeof(float)}));
  Impl::Grow(impl_->float_scores,
             CheckedProduct({max_score_elements, sizeof(float)}));
}
void Blas::LinearF32(const float* input, const void* weight, float* output,
                     std::size_t rows, std::size_t out, std::size_t in,
                     hipStream_t stream) {
  if (!rows || !out || !in)
    throw std::invalid_argument("empty unlimited-svg FP32 affine");
  // Plan 10 N5 step 3: up to kGemvRows rows (every decode GEMM) one GEMV
  // reads the bf16 weights once and widens them in registers; no split.
  if (detail::GemvF32Fits(input, weight, rows, in)) {
    detail::GemvF32(input, weight, output, rows, out, in, stream);
    return;
  }
  auto& impl = *impl_;
  const auto count = CheckedProduct({rows, in});
  Impl::Grow(impl.split_input, CheckedProduct({3, count, sizeof(Bf16)}));
  auto* parts = static_cast<Bf16*>(impl.split_input.data());
  detail::SplitF32(input, parts, count, stream);
  if (rows <= kStackedRows) {
    Impl::Grow(impl.split_output, CheckedProduct({3, rows, out, sizeof(float)}));
    auto* partials = static_cast<float*>(impl.split_output.data());
    auto& plan = impl.ResolveF32({true, HIP_R_16BF, out, 3 * rows, in, in, in,
                                  out, 0, 0, 0, 1});
    impl.RunF32(plan, weight, parts, 0.F, partials, stream);
    detail::SumSplitF32(partials, output, rows * out, stream);
    return;
  }
  auto& plan =
      impl.ResolveF32({true, HIP_R_16BF, out, rows, in, in, in, out, 0, 0, 0, 1});
  impl.RunF32(plan, weight, parts + 2 * count, 0.F, output, stream);
  impl.RunF32(plan, weight, parts + count, 1.F, output, stream);
  impl.RunF32(plan, weight, parts, 1.F, output, stream);
}
void Blas::AttentionF32(const float* query, const float* key,
                        const float* value, float* output, std::size_t queries,
                        std::size_t keys, std::size_t heads,
                        std::size_t dimension, float divisor,
                        std::size_t start, hipStream_t stream) {
  if (!queries || !keys || !heads || !dimension || start > keys ||
      queries > keys - start)
    throw std::invalid_argument("invalid unlimited-svg FP32 attention geometry");
  auto& impl = *impl_;
  const auto score_elements = CheckedProduct({heads, queries, keys});
  Impl::Grow(impl.float_scores, CheckedProduct({score_elements, sizeof(float)}));
  auto* scores = static_cast<float*>(impl.float_scores.data());
  if (queries == 1 && dimension == 128) {
    // Plan 10 N5 step 3: one-query split-K attention over the start + 1
    // visible keys; its partials fit in the scores it replaces
    // (DecodePartialElements <= heads * keys).
    const auto visible = start + 1;
    if (detail::DecodePartialElements(visible, heads) > score_elements)
      throw std::logic_error("unlimited-svg: decode partials exceed scores");
    detail::DecodeAttentionF32(query, key, value, output, scores, visible,
                               heads, dimension, divisor, stream);
    return;
  }
  const auto token = heads * dimension;
  const auto block = static_cast<std::int64_t>(queries * keys);
  const auto head = static_cast<std::int64_t>(dimension);
  // scores[h] (keys x queries, column-major) = key[h]^T * query[h], read in
  // place from the token-major rows (ld heads * dim, batch stride dim).
  auto& qk = impl.ResolveF32({true, HIP_R_32F, keys, queries, dimension, token,
                              token, keys, head, head, block, Int(heads)});
  impl.RunF32(qk, key, query, 0.F, scores, stream);
  detail::CausalSoftmaxF32(scores, heads, queries, keys, divisor, start,
                           stream);
  // output[h] (dim x queries, token-major ld heads * dim) = value[h] * P[h].
  auto& pv = impl.ResolveF32({false, HIP_R_32F, dimension, queries, keys, token,
                              keys, token, head, block, head, Int(heads)});
  impl.RunF32(pv, value, scores, 0.F, output, stream);
}
std::size_t Blas::ScratchBytesForAttention(std::size_t queries,
                                           std::size_t keys, std::size_t heads,
                                           std::size_t dimension) {
  const auto limit = std::numeric_limits<std::size_t>::max();
  if (heads && keys > (limit - kWorkspaceBytes) / 2 / heads)
    throw std::overflow_error("unlimited-svg attention dimensions overflow");
  const auto row_bytes = keys * heads * 2;
  if (row_bytes && dimension > (limit - kWorkspaceBytes) / row_bytes)
    throw std::overflow_error("unlimited-svg repeated value scratch overflow");
  // Both grow-only buffers remain allocated after prefill and cached decode.
  // Reserve the one-query value expansion even when max_queries is larger.
  const auto repeated_bytes = row_bytes * dimension;
  if (row_bytes &&
      queries > (limit - kWorkspaceBytes - repeated_bytes) / row_bytes)
    throw std::overflow_error("unlimited-svg attention scratch overflow");
  return kWorkspaceBytes + queries * row_bytes + repeated_bytes;
}
void Blas::Linear(const void* input, const void* weight, void* output,
                  std::size_t rows, std::size_t out, std::size_t in,
                  hipStream_t stream) {
  impl_->Linear(input, weight, output, rows, out, in, 0.F, stream);
}
void Blas::LinearBias(const void* input, const void* weight, const void* bias,
                      void* output, std::size_t rows, std::size_t out,
                      std::size_t in, hipStream_t stream) {
  if (!rows || !out || !in)
    throw std::invalid_argument("empty unlimited-svg affine");
  BroadcastRows(bias, output, rows, out, stream);
  impl_->Linear(input, weight, output, rows, out, in, 1.F, stream);
}
void Blas::BatchedScores(const void* query, std::size_t query_stride,
                         std::size_t query_row_stride, const void* key,
                         std::size_t key_stride, std::size_t key_row_stride,
                         float* scores, std::size_t batch, std::size_t queries,
                         std::size_t keys, std::size_t dimension,
                         hipStream_t stream) {
  if (!batch || !queries || !keys || !dimension ||
      query_row_stride < dimension || key_row_stride < dimension)
    throw std::invalid_argument(
        "invalid unlimited-svg batched scores geometry");
  if (queries > std::numeric_limits<std::size_t>::max() / keys)
    throw std::overflow_error("unlimited-svg batched scores size overflows");
  const auto score_stride = queries * keys;
  auto& plan = impl_->ResolveBatched(true, batch, queries, keys, dimension,
                                     key_stride, key_row_stride, query_stride,
                                     query_row_stride, score_stride, keys);
  constexpr float alpha = 1.F, beta = 0.F;
  LtCheck(
      hipblasLtMatmul(impl_->handle, plan.operation, &alpha, key, plan.weight,
                      query, plan.input, &beta, scores, plan.output, scores,
                      plan.output, &plan.algorithm, impl_->workspace.data(),
                      impl_->workspace.size(), stream),
      "unlimited-svg batched scores");
}
void Blas::BatchedApply(const void* probabilities, const void* value,
                        std::size_t value_stride, std::size_t value_row_stride,
                        void* output, std::size_t output_stride,
                        std::size_t output_row_stride, std::size_t batch,
                        std::size_t queries, std::size_t keys,
                        std::size_t dimension, hipStream_t stream) {
  if (!batch || !queries || !keys || !dimension ||
      value_row_stride < dimension || output_row_stride < dimension)
    throw std::invalid_argument("invalid unlimited-svg batched apply geometry");
  if (queries > std::numeric_limits<std::size_t>::max() / keys)
    throw std::overflow_error("unlimited-svg batched apply size overflows");
  const auto probability_stride = queries * keys;
  auto& plan = impl_->ResolveBatched(
      false, batch, queries, keys, dimension, value_stride, value_row_stride,
      probability_stride, keys, output_stride, output_row_stride);
  constexpr float alpha = 1.F, beta = 0.F;
  LtCheck(
      hipblasLtMatmul(impl_->handle, plan.operation, &alpha, value, plan.weight,
                      probabilities, plan.input, &beta, output, plan.output,
                      output, plan.output, &plan.algorithm,
                      impl_->workspace.data(), impl_->workspace.size(), stream),
      "unlimited-svg batched apply");
}
void Blas::Attention(
    const void* query, const void* key, const void* value, void* output,
    std::size_t queries, std::size_t keys, std::size_t heads,
    std::size_t key_heads, std::size_t dimension, float scale, bool causal,
    std::size_t start, hipStream_t stream,
    const std::function<void(std::string_view, const void*, std::size_t,
                             std::size_t)>& observer,
    std::size_t value_capacity) {
  if (!queries || !keys || !key_heads || !heads || heads % key_heads ||
      !dimension || (causal && (start > keys || queries > keys - start)))
    throw std::invalid_argument("invalid unlimited-svg attention geometry");
  const auto reserve_keys = value_capacity ? value_capacity : keys;
  if (reserve_keys < keys)
    throw std::invalid_argument(
        "unlimited-svg value capacity is smaller than KV");
  (void)ScratchBytesForAttention(queries, reserve_keys, heads, dimension);
  impl_->scores.Resize(queries * heads * keys * sizeof(Bf16));
  auto* scores = static_cast<Bf16*>(impl_->scores.data());
  // QK, PV and affine Lt matmuls use this same stream and explicit bounded
  // workspace. No additional BLAS handle or hidden handle workspace is needed.
  constexpr float alpha = 1.F, beta = 0.F;
  const auto group_heads = heads / key_heads;
  // Multi-head prefill: Torch's own strided-batched problems
  // (ResolveHeadMajor); scores and the PV result are head-major. Grouped heads
  // and one-query decode keep the per-head calls below.
  const bool head_major = key_heads == heads && queries > 1;
  if (head_major) {
    auto& plan = impl_->ResolveHeadMajor(true, queries, keys, heads, dimension);
    LtCheck(
        hipblasLtMatmul(impl_->handle, plan.operation, &alpha, key, plan.weight,
                        query, plan.input, &beta, scores, plan.output, scores,
                        plan.output, &plan.algorithm, impl_->workspace.data(),
                        impl_->workspace.size(), stream),
        "unlimited-svg head-major QK bmm");
  }
  for (std::size_t kv_head = 0; !head_major && kv_head < key_heads; ++kv_head) {
    auto& qk = impl_->ResolveAttention(true, queries, keys, heads, key_heads,
                                       dimension);
    const auto head = kv_head * group_heads;
    auto* destination = scores + head * keys;
    LtCheck(
        hipblasLtMatmul(
            impl_->handle, qk.operation, &alpha,
            static_cast<const Bf16*>(key) + kv_head * dimension, qk.weight,
            static_cast<const Bf16*>(query) + head * dimension, qk.input, &beta,
            destination, qk.output, destination, qk.output, &qk.algorithm,
            impl_->workspace.data(), impl_->workspace.size(), stream),
        "unlimited-svg eager QK bmm");
  }
  const auto mask_grid = PointwiseLaunchGrid(queries * heads * keys, kThreads);
  EagerScaleMaskKernel<<<dim3(mask_grid.x, mask_grid.y), kThreads, 0, stream>>>(
      scores, queries * heads * keys, keys, heads, scale, causal, start,
      head_major ? queries : 0);
  Check(hipGetLastError(), "launch unlimited-svg attention scale/mask");
  // Head-major prefill observes [head][query][key] as heads * queries rows.
  if (observer)
    observer("attention.scores", scores, head_major ? heads * queries : queries,
             head_major ? keys : heads * keys);
  if (keys <= 2048) {
    const auto logarithm = std::bit_width(keys - 1);
    const auto warp = std::min<std::size_t>(std::size_t{1} << logarithm, kWave);
    const auto warps_per_block = 128 / warp;
    const auto blocks =
        (queries * heads + warps_per_block - 1) / warps_per_block;
#define UNLIMITED_SVG_SOFTMAX_CASE(L)                                        \
  case L:                                                                    \
    EagerWarpSoftmaxKernel<L>                                                \
        <<<Int(blocks), dim3(Int(warp), Int(warps_per_block)), 0, stream>>>( \
            scores, keys, queries * heads);                                  \
    break
    switch (logarithm) {
      UNLIMITED_SVG_SOFTMAX_CASE(0);
      UNLIMITED_SVG_SOFTMAX_CASE(1);
      UNLIMITED_SVG_SOFTMAX_CASE(2);
      UNLIMITED_SVG_SOFTMAX_CASE(3);
      UNLIMITED_SVG_SOFTMAX_CASE(4);
      UNLIMITED_SVG_SOFTMAX_CASE(5);
      UNLIMITED_SVG_SOFTMAX_CASE(6);
      UNLIMITED_SVG_SOFTMAX_CASE(7);
      UNLIMITED_SVG_SOFTMAX_CASE(8);
      UNLIMITED_SVG_SOFTMAX_CASE(9);
      UNLIMITED_SVG_SOFTMAX_CASE(10);
      UNLIMITED_SVG_SOFTMAX_CASE(11);
    }
#undef UNLIMITED_SVG_SOFTMAX_CASE
  } else {
    EagerLargeSoftmaxKernel<<<Int(queries * heads), 512, 0, stream>>>(
        scores, keys, queries, heads);
  }
  Check(hipGetLastError(), "launch unlimited-svg attention softmax");
  if (observer)
    observer("attention.probabilities", scores,
             head_major ? heads * queries : queries,
             head_major ? keys : heads * keys);
  if (head_major) {
    // repeated_values (claimed as keys * heads * dimension, keys >= queries)
    // holds the head-major PV result before the token-major copy.
    impl_->repeated_values.Resize(reserve_keys * heads * dimension *
                                  sizeof(Bf16));
    auto& plan =
        impl_->ResolveHeadMajor(false, queries, keys, heads, dimension);
    auto* heads_output = static_cast<Bf16*>(impl_->repeated_values.data());
    LtCheck(hipblasLtMatmul(
                impl_->handle, plan.operation, &alpha, value, plan.weight,
                scores, plan.input, &beta, heads_output, plan.output,
                heads_output, plan.output, &plan.algorithm,
                impl_->workspace.data(), impl_->workspace.size(), stream),
            "unlimited-svg head-major PV bmm");
    const auto count = queries * heads * dimension;
    const auto grid = PointwiseLaunchGrid(count, kThreads);
    HeadsToTokensKernel<<<dim3(grid.x, grid.y), kThreads, 0, stream>>>(
        heads_output, static_cast<Bf16*>(output), count, queries, heads,
        dimension);
    Check(hipGetLastError(), "launch unlimited-svg head-major output copy");
    return;
  }
  if (queries == 1 && key_heads == heads) {
    // Plan 10 N5 step 1: with one KV head per query head the copy below is a
    // layout change only; PV reads the strided cache in place.
    auto& pv = impl_->ResolveAttention(false, queries, keys, heads, key_heads,
                                       dimension, true);
    LtCheck(hipblasLtMatmul(impl_->handle, pv.operation, &alpha, value,
                            pv.weight, scores, pv.input, &beta, output,
                            pv.output, output, pv.output, &pv.algorithm,
                            impl_->workspace.data(), impl_->workspace.size(),
                            stream),
            "unlimited-svg one-query PV bmm on the strided cache");
    return;
  }
  auto& pv = impl_->ResolveAttention(false, queries, keys, heads, key_heads,
                                     dimension);
  if (queries == 1) {
    const auto count = keys * heads * dimension;
    // The production decoder supplies its admitted KV capacity, so this
    // allocation is reused throughout decode rather than growing per token.
    impl_->repeated_values.Resize(reserve_keys * heads * dimension *
                                  sizeof(Bf16));
    const auto grid = PointwiseLaunchGrid(count, kThreads);
    RepeatValueHeadsKernel<<<dim3(grid.x, grid.y), kThreads, 0, stream>>>(
        static_cast<const Bf16*>(value),
        static_cast<Bf16*>(impl_->repeated_values.data()), count, keys, heads,
        key_heads, dimension);
    Check(hipGetLastError(), "launch unlimited-svg repeated value heads");
    LtCheck(hipblasLtMatmul(impl_->handle, pv.operation, &alpha,
                            impl_->repeated_values.data(), pv.weight, scores,
                            pv.input, &beta, output, pv.output, output,
                            pv.output, &pv.algorithm, impl_->workspace.data(),
                            impl_->workspace.size(), stream),
            "unlimited-svg eager one-query PV bmm");
    return;
  }
  for (std::size_t kv_head = 0; kv_head < key_heads; ++kv_head) {
    const auto head = kv_head * group_heads;
    // Column-major Y[D,Q] = V[D,K] P[K,Q]. Token-major cache/output
    // leading dimensions retain Gufo's ordinary KV representation, and
    // strideA=0 shares one KV head across its query-head group.
    auto* destination = static_cast<Bf16*>(output) + head * dimension;
    LtCheck(hipblasLtMatmul(
                impl_->handle, pv.operation, &alpha,
                static_cast<const Bf16*>(value) + kv_head * dimension,
                pv.weight, scores + head * keys, pv.input, &beta, destination,
                pv.output, destination, pv.output, &pv.algorithm,
                impl_->workspace.data(), impl_->workspace.size(), stream),
            "unlimited-svg eager PV bmm");
  }
}

}  // namespace unlimited_svg::native
