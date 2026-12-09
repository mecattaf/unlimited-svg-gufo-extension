// FP32-activation primitives of --svg-precision fp32 (plan 10 N1); see
// float_ops.hpp. New in 0.2.0; MIT. The three-term bf16 split of FP32
// activations is the technique lfm3's VL GEMMs use (FP32 activations as three
// exact bf16 terms against bf16 weights); no code is copied from it.
#include <hip/hip_runtime.h>

#include <algorithm>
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

// Plan 10 N5 step 3, fp32 decode only (not PyTorch's summation order; FP32
// arithmetic). Written for this extension; the techniques are those of lfm3's
// one-row GEMVs and split-K decode attention and voxcpm's skinny GEMM, and no
// code is copied from either.
namespace {
// One wave per output column: each lane reads eight bf16 weights (16 bytes)
// per step, widens them exactly and accumulates input * weight with FP32
// fused multiply-adds for each of the Rows rows; the 32 lane sums are then
// added by a butterfly. The weights are read once for all rows.
template<unsigned Rows>
__global__ __launch_bounds__(kThreads) void GemvF32Kernel(
    const float* __restrict__ input, const Bf16* __restrict__ weight,
    float* __restrict__ output, unsigned out, unsigned in) {
  const unsigned lane = threadIdx.x % kWave;
  const unsigned column = blockIdx.x * (kThreads / kWave) + threadIdx.x / kWave;
  if (column >= out)
    return;  // the whole wave: no barrier follows
  const auto* row = reinterpret_cast<const uint4*>(
      weight + static_cast<std::size_t>(column) * in);
  float sum[Rows];
  for (unsigned r = 0; r < Rows; ++r)
    sum[r] = 0.F;
  const unsigned vectors = in / 8;
  for (unsigned v = lane; v < vectors; v += kWave) {
    const uint4 packed = row[v];
    const float w[8] = {__uint_as_float(packed.x << 16),
                        __uint_as_float(packed.x & 0xffff0000U),
                        __uint_as_float(packed.y << 16),
                        __uint_as_float(packed.y & 0xffff0000U),
                        __uint_as_float(packed.z << 16),
                        __uint_as_float(packed.z & 0xffff0000U),
                        __uint_as_float(packed.w << 16),
                        __uint_as_float(packed.w & 0xffff0000U)};
    for (unsigned r = 0; r < Rows; ++r) {
      const auto* x = reinterpret_cast<const float4*>(
          input + static_cast<std::size_t>(r) * in) + 2 * v;
      const float4 a = x[0], b = x[1];
      float t = sum[r];
      t = fmaf(a.x, w[0], t);
      t = fmaf(a.y, w[1], t);
      t = fmaf(a.z, w[2], t);
      t = fmaf(a.w, w[3], t);
      t = fmaf(b.x, w[4], t);
      t = fmaf(b.y, w[5], t);
      t = fmaf(b.z, w[6], t);
      t = fmaf(b.w, w[7], t);
      sum[r] = t;
    }
  }
  for (unsigned r = 0; r < Rows; ++r) {
    float t = sum[r];
    for (unsigned offset = kWave / 2; offset; offset /= 2)
      t += __shfl_xor(t, offset, kWave);
    if (lane == 0)
      output[static_cast<std::size_t>(r) * out + column] = t;
  }
}

// One-query attention over `keys` visible keys of one head (grid: splits x
// heads), head width 128 = 32 lanes x 4. Each wave walks its keys with an
// FP32 online softmax (running maximum m, sum l, unnormalised output acc);
// the block merges its waves. With one split the block writes the output;
// otherwise it writes [acc(128), m, l] for DecodeCombineF32Kernel.
constexpr unsigned kDecodeDim = 128;
constexpr unsigned kDecodeWaves = kThreads / kWave;
__global__ __launch_bounds__(kThreads) void DecodeAttentionF32Kernel(
    const float* __restrict__ query, const float* __restrict__ key,
    const float* __restrict__ value, float* __restrict__ output,
    float* __restrict__ partial, unsigned keys, unsigned span, unsigned heads,
    float divisor) {
  __shared__ float wave_max[kDecodeWaves], wave_sum[kDecodeWaves];
  __shared__ float wave_acc[kDecodeWaves][kDecodeDim];
  const unsigned head = blockIdx.y, split = blockIdx.x, splits = gridDim.x;
  const unsigned wave = threadIdx.x / kWave, lane = threadIdx.x % kWave;
  const std::size_t token = static_cast<std::size_t>(heads) * kDecodeDim;
  const float4 q = reinterpret_cast<const float4*>(
      query + static_cast<std::size_t>(head) * kDecodeDim)[lane];
  const unsigned first = split * span;
  const unsigned last = min(keys, first + span);
  float m = -INFINITY, l = 0.F;
  float4 acc = make_float4(0.F, 0.F, 0.F, 0.F);
  for (unsigned k = first + wave; k < last; k += kDecodeWaves) {
    const std::size_t at = k * token + static_cast<std::size_t>(head) * kDecodeDim;
    const float4 kv = reinterpret_cast<const float4*>(key + at)[lane];
    float dot = q.x * kv.x;
    dot = fmaf(q.y, kv.y, dot);
    dot = fmaf(q.z, kv.z, dot);
    dot = fmaf(q.w, kv.w, dot);
    for (unsigned offset = kWave / 2; offset; offset /= 2)
      dot += __shfl_xor(dot, offset, kWave);
    const float score = dot / divisor;
    const float next = fmaxf(m, score);
    const float rescale = expf(m - next);  // 0 for the first key
    const float p = expf(score - next);
    const float4 vv = reinterpret_cast<const float4*>(value + at)[lane];
    l = l * rescale + p;
    acc.x = fmaf(p, vv.x, acc.x * rescale);
    acc.y = fmaf(p, vv.y, acc.y * rescale);
    acc.z = fmaf(p, vv.z, acc.z * rescale);
    acc.w = fmaf(p, vv.w, acc.w * rescale);
    m = next;
  }
  if (lane == 0) {
    wave_max[wave] = m;
    wave_sum[wave] = l;
  }
  wave_acc[wave][4 * lane + 0] = acc.x;
  wave_acc[wave][4 * lane + 1] = acc.y;
  wave_acc[wave][4 * lane + 2] = acc.z;
  wave_acc[wave][4 * lane + 3] = acc.w;
  __syncthreads();
  if (threadIdx.x >= kDecodeDim)
    return;
  float maximum = -INFINITY;
  for (unsigned w = 0; w < kDecodeWaves; ++w)
    maximum = fmaxf(maximum, wave_max[w]);
  float sum = 0.F, total = 0.F;
  for (unsigned w = 0; w < kDecodeWaves; ++w) {
    // A wave without keys has m = -inf, l = 0, acc = 0: weight 0.
    const float weight = wave_sum[w] > 0.F ? expf(wave_max[w] - maximum) : 0.F;
    sum = fmaf(wave_sum[w], weight, sum);
    total = fmaf(wave_acc[w][threadIdx.x], weight, total);
  }
  if (splits == 1) {
    output[static_cast<std::size_t>(head) * kDecodeDim + threadIdx.x] =
        total / sum;
    return;
  }
  auto* slot =
      partial + (static_cast<std::size_t>(head) * splits + split) * (kDecodeDim + 2);
  slot[threadIdx.x] = total;
  if (threadIdx.x == 0) {
    slot[kDecodeDim] = maximum;
    slot[kDecodeDim + 1] = sum;
  }
}

// Merges the splits of one head (one block of 128 threads per head).
__global__ __launch_bounds__(kDecodeDim) void DecodeCombineF32Kernel(
    const float* __restrict__ partial, float* __restrict__ output,
    unsigned splits) {
  const unsigned head = blockIdx.x;
  const auto* slots =
      partial + static_cast<std::size_t>(head) * splits * (kDecodeDim + 2);
  float maximum = -INFINITY;
  for (unsigned s = 0; s < splits; ++s)
    maximum = fmaxf(maximum, slots[s * (kDecodeDim + 2) + kDecodeDim]);
  float sum = 0.F, total = 0.F;
  for (unsigned s = 0; s < splits; ++s) {
    const auto* slot = slots + s * (kDecodeDim + 2);
    const float weight = expf(slot[kDecodeDim] - maximum);
    sum = fmaf(slot[kDecodeDim + 1], weight, sum);
    total = fmaf(slot[threadIdx.x], weight, total);
  }
  output[static_cast<std::size_t>(head) * kDecodeDim + threadIdx.x] =
      total / sum;
}
}  // namespace

namespace detail {
bool GemvF32Fits(const float* input, const void* weight, std::size_t rows,
                 std::size_t in) {
  return rows && rows <= kGemvRows && in && in % 8 == 0 &&
         in <= std::numeric_limits<unsigned>::max() &&
         reinterpret_cast<std::uintptr_t>(input) % 16 == 0 &&
         reinterpret_cast<std::uintptr_t>(weight) % 16 == 0;
}
void GemvF32(const float* input, const void* weight, float* output,
             std::size_t rows, std::size_t out, std::size_t in,
             hipStream_t stream) {
  if (!GemvF32Fits(input, weight, rows, in) || !out ||
      out > std::numeric_limits<unsigned>::max() - kThreads)
    throw std::invalid_argument("unlimited-svg: FP32 GEMV geometry");
  const unsigned columns_per_block = kThreads / kWave;
  const auto blocks = static_cast<unsigned>((out + columns_per_block - 1) /
                                            columns_per_block);
  const auto* w = static_cast<const Bf16*>(weight);
  const auto o = static_cast<unsigned>(out), i = static_cast<unsigned>(in);
  switch (rows) {
#define UNLIMITED_SVG_GEMV_CASE(R)                                          \
  case R:                                                                   \
    GemvF32Kernel<R><<<blocks, kThreads, 0, stream>>>(input, w, output, o, i); \
    break
    UNLIMITED_SVG_GEMV_CASE(1);
    UNLIMITED_SVG_GEMV_CASE(2);
    UNLIMITED_SVG_GEMV_CASE(3);
    UNLIMITED_SVG_GEMV_CASE(4);
    UNLIMITED_SVG_GEMV_CASE(5);
    UNLIMITED_SVG_GEMV_CASE(6);
    UNLIMITED_SVG_GEMV_CASE(7);
    UNLIMITED_SVG_GEMV_CASE(8);
#undef UNLIMITED_SVG_GEMV_CASE
  }
  Check(hipGetLastError(), "launch unlimited-svg FP32 GEMV");
}

std::size_t DecodeSplits(std::size_t keys) {
  if (keys <= 2 * kDecodeSpan)
    return 1;
  return std::min((keys + kDecodeSpan - 1) / kDecodeSpan, kMaxDecodeSplits);
}
std::size_t DecodePartialElements(std::size_t keys, std::size_t heads) {
  const auto splits = DecodeSplits(keys);
  return splits > 1 ? heads * splits * (kDecodeDim + 2) : 0;
}
void DecodeAttentionF32(const float* query, const float* key,
                        const float* value, float* output, float* partial,
                        std::size_t keys, std::size_t heads,
                        std::size_t dimension, float divisor,
                        hipStream_t stream) {
  if (!keys || !heads || dimension != kDecodeDim ||
      keys > std::numeric_limits<unsigned>::max() / 2 || heads > 65535)
    throw std::invalid_argument("unlimited-svg: FP32 decode attention geometry");
  const auto splits = DecodeSplits(keys);
  if (splits > 1 && !partial)
    throw std::invalid_argument("unlimited-svg: FP32 decode attention partials");
  const auto span = static_cast<unsigned>((keys + splits - 1) / splits);
  DecodeAttentionF32Kernel<<<dim3(static_cast<unsigned>(splits),
                                  static_cast<unsigned>(heads)),
                             kThreads, 0, stream>>>(
      query, key, value, output, partial, static_cast<unsigned>(keys), span,
      static_cast<unsigned>(heads), divisor);
  Check(hipGetLastError(), "launch unlimited-svg FP32 decode attention");
  if (splits == 1)
    return;
  DecodeCombineF32Kernel<<<static_cast<unsigned>(heads), kDecodeDim, 0,
                           stream>>>(partial, output,
                                     static_cast<unsigned>(splits));
  Check(hipGetLastError(), "launch unlimited-svg FP32 decode combine");
}
}  // namespace detail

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
