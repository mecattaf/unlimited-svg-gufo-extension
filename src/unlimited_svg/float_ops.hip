// FP32-activation primitives of --svg-precision fp32 (plan 10 N1); see
// float_ops.hpp. New in 0.2.0; MIT. The three-term bf16 split of FP32
// activations is the technique lfm3's VL GEMMs use (FP32 activations as three
// exact bf16 terms against bf16 weights); no code is copied from it.
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>

#include "float_ops.hpp"
#include "launch_geometry.hpp"
#include "native_ops.hpp"

// Eager PyTorch rounds every elementwise product and sum on its own; nothing
// here may be contracted into a fused multiply-add.
#pragma STDC FP_CONTRACT OFF
#pragma clang fp contract(off)

namespace unlimited_svg::native {
namespace {
using Bf16 = std::uint16_t;
constexpr unsigned kThreads = 256;
constexpr unsigned kWave = 32;

__device__ float Read(Bf16 value) {
  return __uint_as_float(static_cast<unsigned>(value) << 16);
}
// Round to nearest even; the same bits as native_ops.hip's Round.
__device__ Bf16 Round(float value) {
  const unsigned bits = __float_as_uint(value);
  if ((bits & 0x7fffffffU) > 0x7f800000U)
    return static_cast<Bf16>((bits >> 16) | 0x40U);
  return static_cast<Bf16>((bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16);
}

// Block-wide sum or maximum over kThreads threads; every thread gets the
// result.
template<bool Maximum>
__device__ float BlockReduce(float value, float* shared) {
  for (unsigned offset = kWave / 2; offset; offset /= 2) {
    const float other = __shfl_xor(value, offset, kWave);
    value = Maximum ? fmaxf(value, other) : value + other;
  }
  __syncthreads();
  if (threadIdx.x % kWave == 0)
    shared[threadIdx.x / kWave] = value;
  __syncthreads();
  float result = Maximum ? -INFINITY : 0.F;
  for (unsigned i = 0; i < blockDim.x / kWave; ++i)
    result = Maximum ? fmaxf(result, shared[i]) : result + shared[i];
  return result;
}

__device__ std::size_t PointwiseIndex() {
  const auto block = std::size_t(blockIdx.y) * gridDim.x + blockIdx.x;
  return block * blockDim.x + threadIdx.x;
}

__global__ void EmbeddingF32Kernel(const Bf16* table,
                                   const std::uint32_t* tokens, float* output,
                                   std::size_t width) {
  const std::size_t row = blockIdx.x;
  const auto* source = table + std::size_t(tokens[row]) * width;
  for (std::size_t i = threadIdx.x; i < width; i += blockDim.x)
    output[row * width + i] = Read(source[i]);
}

__global__ void RmsNormF32Kernel(const float* input, const Bf16* weight,
                                 float* output, std::size_t width,
                                 float epsilon) {
  __shared__ float shared[kThreads / kWave];
  const std::size_t row = blockIdx.x;
  const float* x = input + row * width;
  float sum = 0.F;
  for (std::size_t i = threadIdx.x; i < width; i += blockDim.x) {
    const float square = x[i] * x[i];
    sum += square;
  }
  sum = BlockReduce<false>(sum, shared);
  // mean as ATen's MeanOps: the sum times the FP32 factor 1 / width.
  const float mean = sum * (1.F / float(width));
  const float inverse = rsqrtf(mean + epsilon);
  for (std::size_t i = threadIdx.x; i < width; i += blockDim.x) {
    const float normalized = x[i] * inverse;
    output[row * width + i] = Read(weight[i]) * normalized;
  }
}

__global__ void AddF32Kernel(const float* left, const float* right,
                             float* output, std::size_t count) {
  const auto i = PointwiseIndex();
  if (i < count)
    output[i] = left[i] + right[i];
}

__global__ void PackedSwiGluF32Kernel(const float* packed, float* output,
                                      std::size_t count, std::size_t width) {
  const auto i = PointwiseIndex();
  if (i < count) {
    const auto offset = (i / width) * width * 2 + i % width;
    const float x = packed[offset];
    const float silu = x / (1.F + expf(-x));
    output[i] = silu * packed[offset + width];
  }
}

__global__ void RopeF32Kernel(float* query, float* key,
                              std::size_t query_heads, std::size_t key_heads,
                              std::size_t dimension, std::size_t start,
                              const float* inverse_frequencies) {
  const std::size_t row = blockIdx.x;
  const std::size_t head = blockIdx.y;
  const std::size_t i = threadIdx.x;
  if (i >= dimension / 2)
    return;
  // The angle of native::Rope (rope_diag: equal to transformers' on the GPU),
  // without the bf16 rounding of cos and sin that the BF16 model applies.
  const float angle = float(start + row) * inverse_frequencies[i];
  const float cosine = cosf(angle);
  const float sine = sinf(angle);
  float* values = head < query_heads
                      ? query + (row * query_heads + head) * dimension
                      : key + (row * key_heads + head - query_heads) * dimension;
  const float x = values[i];
  const float y = values[i + dimension / 2];
  const float x_cos = x * cosine, minus_y_sin = -y * sine;
  const float y_cos = y * cosine, x_sin = x * sine;
  values[i] = x_cos + minus_y_sin;
  values[i + dimension / 2] = y_cos + x_sin;
}

__global__ void SplitF32Kernel(const float* input, Bf16* parts,
                               std::size_t count) {
  const auto i = PointwiseIndex();
  if (i >= count)
    return;
  const float x = input[i];
  const Bf16 high = Round(x);
  const float rest = x - Read(high);
  const Bf16 middle = Round(rest);
  const float low = rest - Read(middle);
  parts[i] = high;
  parts[count + i] = middle;
  parts[2 * count + i] = Round(low);
}

__global__ void SumSplitF32Kernel(const float* partials, float* output,
                                  std::size_t count) {
  const auto i = PointwiseIndex();
  if (i < count) {
    const float small = partials[2 * count + i] + partials[count + i];
    output[i] = small + partials[i];
  }
}

__global__ void CausalSoftmaxF32Kernel(float* scores, std::size_t queries,
                                       std::size_t keys, float divisor,
                                       std::size_t start) {
  __shared__ float shared[kThreads / kWave];
  const std::size_t row = blockIdx.x;  // head * queries + query
  const std::size_t query = row % queries;
  float* values = scores + row * keys;
  const std::size_t visible =
      start + query + 1 < keys ? start + query + 1 : keys;
  float maximum = -INFINITY;
  for (std::size_t k = threadIdx.x; k < visible; k += blockDim.x) {
    const float value = values[k] / divisor;
    maximum = fmaxf(maximum, value);
  }
  maximum = BlockReduce<true>(maximum, shared);
  float sum = 0.F;
  for (std::size_t k = threadIdx.x; k < visible; k += blockDim.x) {
    const float value = values[k] / divisor;
    sum += expf(value - maximum);
  }
  sum = BlockReduce<false>(sum, shared);
  for (std::size_t k = threadIdx.x; k < keys; k += blockDim.x) {
    if (k < visible) {
      const float value = values[k] / divisor;
      values[k] = expf(value - maximum) / sum;
    } else {
      values[k] = 0.F;
    }
  }
}

unsigned GridRows(std::size_t rows) {
  if (rows > std::size_t(std::numeric_limits<int>::max()))
    throw std::overflow_error("unlimited-svg: FP32 grid exceeds int");
  return static_cast<unsigned>(rows);
}
}  // namespace

void EmbeddingF32(const void* table, const std::uint32_t* tokens,
                  float* output, std::size_t rows, std::size_t width,
                  hipStream_t stream) {
  if (!rows || !width)
    return;
  EmbeddingF32Kernel<<<GridRows(rows), kThreads, 0, stream>>>(
      static_cast<const Bf16*>(table), tokens, output, width);
  Check(hipGetLastError(), "launch unlimited-svg FP32 embedding");
}

void RmsNormF32(const float* input, const void* weight, float* output,
                std::size_t rows, std::size_t width, float epsilon,
                hipStream_t stream) {
  if (!rows || !width)
    return;
  RmsNormF32Kernel<<<GridRows(rows), kThreads, 0, stream>>>(
      input, static_cast<const Bf16*>(weight), output, width, epsilon);
  Check(hipGetLastError(), "launch unlimited-svg FP32 RMS normalization");
}

void AddF32(const float* left, const float* right, float* output,
            std::size_t count, hipStream_t stream) {
  if (!count)
    return;
  const auto grid = PointwiseLaunchGrid(count, kThreads);
  AddF32Kernel<<<dim3(grid.x, grid.y), kThreads, 0, stream>>>(left, right,
                                                               output, count);
  Check(hipGetLastError(), "launch unlimited-svg FP32 addition");
}

void PackedSwiGluF32(const float* packed, float* output, std::size_t rows,
                     std::size_t width, hipStream_t stream) {
  if (!rows || !width)
    return;
  const auto count = rows * width;
  const auto grid = PointwiseLaunchGrid(count, kThreads);
  PackedSwiGluF32Kernel<<<dim3(grid.x, grid.y), kThreads, 0, stream>>>(
      packed, output, count, width);
  Check(hipGetLastError(), "launch unlimited-svg FP32 SwiGLU");
}

void RopeF32(float* query, float* key, std::size_t rows,
             std::size_t query_heads, std::size_t key_heads,
             std::size_t dimension, std::size_t start,
             const float* inverse_frequencies, hipStream_t stream) {
  if (dimension > 2 * kThreads || dimension % 2)
    throw std::invalid_argument(
        "unlimited-svg FP32 RoPE requires even head width <= 512");
  if (!rows)
    return;
  RopeF32Kernel<<<dim3(GridRows(rows), GridRows(query_heads + key_heads)),
                  kThreads, 0, stream>>>(query, key, query_heads, key_heads,
                                         dimension, start,
                                         inverse_frequencies);
  Check(hipGetLastError(), "launch unlimited-svg FP32 rotary embedding");
}

void WriteKvF32(const float* keys, const float* values, void* cache_keys,
                void* cache_values, std::size_t rows, std::size_t width,
                std::size_t start, hipStream_t stream) {
  Check(hipMemcpyAsync(static_cast<float*>(cache_keys) + start * width, keys,
                       rows * width * sizeof(float), hipMemcpyDeviceToDevice,
                       stream),
        "append unlimited-svg FP32 keys");
  Check(hipMemcpyAsync(static_cast<float*>(cache_values) + start * width,
                       values, rows * width * sizeof(float),
                       hipMemcpyDeviceToDevice, stream),
        "append unlimited-svg FP32 values");
}

namespace detail {
void SplitF32(const float* input, void* parts, std::size_t count,
              hipStream_t stream) {
  if (!count)
    return;
  const auto grid = PointwiseLaunchGrid(count, kThreads);
  SplitF32Kernel<<<dim3(grid.x, grid.y), kThreads, 0, stream>>>(
      input, static_cast<Bf16*>(parts), count);
  Check(hipGetLastError(), "launch unlimited-svg FP32 split");
}

void SumSplitF32(const float* partials, float* output, std::size_t count,
                 hipStream_t stream) {
  if (!count)
    return;
  const auto grid = PointwiseLaunchGrid(count, kThreads);
  SumSplitF32Kernel<<<dim3(grid.x, grid.y), kThreads, 0, stream>>>(
      partials, output, count);
  Check(hipGetLastError(), "launch unlimited-svg FP32 split sum");
}

void CausalSoftmaxF32(float* scores, std::size_t heads, std::size_t queries,
                      std::size_t keys, float divisor, std::size_t start,
                      hipStream_t stream) {
  if (!heads || !queries || !keys)
    return;
  CausalSoftmaxF32Kernel<<<GridRows(heads * queries), kThreads, 0, stream>>>(
      scores, queries, keys, divisor, start);
  Check(hipGetLastError(), "launch unlimited-svg FP32 attention softmax");
}
}  // namespace detail

}  // namespace unlimited_svg::native
