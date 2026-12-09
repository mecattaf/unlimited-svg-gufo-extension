// Vision tower kernels (plan sections 3.3 to 3.5). Simple by design: one
// thread per output element or per row, FP32 accumulation, no shared-memory
// tiling. The block reduction used by BiasSoftmax and the FP32 layer norms is
// copied from the inherited TorchSoftmaxBlockReduce scaffolding in
// native_ops.hip (mecattaf/hy-memory-gufo-extension by its author, MIT in this
// repository, after
// PyTorch's SoftMax.cu; BSD-3-Clause notice under third_party/).
#include <hipblaslt/hipblaslt.h>

#include <cmath>
#include <compare>
#include <cstdint>
#include <cstdio>
#include <initializer_list>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>

#include "launch_geometry.hpp"
#include "model_config.hpp"
#include "native_ops.hpp"
#include "vision_ops.hpp"

namespace unlimited_svg::native {
namespace {

constexpr unsigned kThreads = 256;
constexpr unsigned kWave = 32;
using Bf16 = std::uint16_t;

// The same bit rules as the device helpers of native_ops.hip.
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
__device__ float Load(float value) {
  return value;
}
__device__ float Load(Bf16 value) {
  return Read(value);
}
__device__ void Store(float* output, float value) {
  *output = value;
}
__device__ void Store(Bf16* output, float value) {
  *output = Round(value);
}

// Flat element index of a PointwiseLaunchGrid launch (x may be 65536 blocks
// wide with y rows of blocks).
__device__ std::size_t Index() {
  const auto block = std::size_t(blockIdx.y) * gridDim.x + blockIdx.x;
  return block * blockDim.x + threadIdx.x;
}

// Block-wide maximum or sum; every thread receives the result. Copied from
// TorchSoftmaxBlockReduce in native_ops.hip (shuffle-down within each wave,
// then wave 0 combines the per-wave values). `shared` holds one float per wave.
template<bool Maximum>
__device__ float BlockReduce(float value, float* shared) {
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

// patches[token][c*patch*patch + kh*patch + kw] = lut[pixel], the
// [out][in][kh][kw] order of the patch-embedding weight (3.3 step 1).
__global__ void PatchifyKernel(const std::uint8_t* pixels, const Bf16* lut,
                               Bf16* patches, std::size_t side,
                               std::size_t patch, std::size_t count) {
  const auto i = Index();
  if (i >= count)
    return;
  const auto area = patch * patch;
  const auto width = 3 * area;
  const auto grid = side / patch;
  const auto token = i / width;
  const auto column = i % width;
  const auto channel = column / area;
  const auto y = (token / grid) * patch + (column / patch) % patch;
  const auto x = (token % grid) * patch + column % patch;
  patches[i] = lut[pixels[(y * side + x) * 3 + channel]];
}

// windows[(wy*per_side + wx)][py*window + px][c] = tokens[y][x][c] with
// y = wy*window + py, x = wx*window + px, zero outside the grid: the order of
// window_partition's view/permute (3.3 step 4).
template<typename T>
__global__ void WindowPartitionKernel(const T* tokens, T* windows,
                                      std::size_t grid, std::size_t window,
                                      std::size_t per_side, std::size_t width,
                                      std::size_t count) {
  const auto i = Index();
  if (i >= count)
    return;
  const auto area = window * window;
  const auto channel = i % width;
  const auto position = (i / width) % area;
  const auto index = i / width / area;
  const auto y = (index / per_side) * window + position / window;
  const auto x = (index % per_side) * window + position % window;
  windows[i] =
      y < grid && x < grid ? tokens[(y * grid + x) * width + channel] : T{0};
}

// The inverse: every grid token reads its window slot; padding is dropped.
template<typename T>
__global__ void WindowUnpartitionKernel(const T* windows, T* tokens,
                                        std::size_t grid, std::size_t window,
                                        std::size_t per_side, std::size_t width,
                                        std::size_t count) {
  const auto i = Index();
  if (i >= count)
    return;
  const auto channel = i % width;
  const auto token = i / width;
  const auto y = token / grid;
  const auto x = token % grid;
  const auto index = (y / window) * per_side + x / window;
  const auto position = (y % window) * window + x % window;
  tokens[i] = windows[(index * window * window + position) * width + channel];
}

// One thread per (head, batch, query, k), head-major output
// [heads][batch][side*side][side]:
//   rel_h = bf16(sum_c q[c] * table_h[qy - k + side - 1][c])
//   rel_w = bf16(sum_c q[c] * table_w[qx - k + side - 1][c])
// over the unscaled query (add_decomposed_rel_pos's two einsums). Each
// product of two BF16 values is exact in FP32, so the sum is rounded only by
// the FP32 additions, in channel order.
__global__ void RelPosKernel(const Bf16* qkv, std::size_t token_width,
                             const Bf16* table_h, const Bf16* table_w,
                             Bf16* rel_h, Bf16* rel_w, std::size_t batch,
                             std::size_t side, std::size_t head_dim,
                             std::size_t count) {
  const auto i = Index();
  if (i >= count)
    return;
  const auto positions = side * side;
  const auto k = i % side;
  const auto query = (i / side) % positions;
  const auto item = (i / side / positions) % batch;
  const auto head = i / side / positions / batch;
  const Bf16* q =
      qkv + (item * positions + query) * token_width + head * head_dim;
  const Bf16* row_h = table_h + (query / side + side - 1 - k) * head_dim;
  const Bf16* row_w = table_w + (query % side + side - 1 - k) * head_dim;
  float sum_h = 0.F, sum_w = 0.F;
  for (std::size_t c = 0; c < head_dim; ++c) {
    const float value = Read(q[c]);
    sum_h += value * Read(row_h[c]);
    sum_w += value * Read(row_w[c]);
  }
  rel_h[i] = Round(sum_h);
  rel_w[i] = Round(sum_w);
}

// One block per score row:
//   s[k] = scores[k] * scale + bf16(rel_h[k / side] + rel_w[k % side])
//   p[k] = bf16(expf(s[k] - max(s)) / sum_j expf(s[j] - max(s)))
// The bias term is skipped when rel_h is null. Contraction is off so the
// product and the sum round as written.
__global__ void BiasSoftmaxKernel(const float* scores, const Bf16* rel_h,
                                  const Bf16* rel_w, Bf16* probabilities,
                                  std::size_t keys, std::size_t side,
                                  float scale) {
#pragma clang fp contract(off)
  __shared__ float shared[kThreads / kWave];
  const auto row = std::size_t(blockIdx.x);
  const float* input = scores + row * keys;
  const Bf16* bias_h = rel_h ? rel_h + row * side : nullptr;
  const Bf16* bias_w = rel_w ? rel_w + row * side : nullptr;
  const auto value = [&](std::size_t k) {
    const float scaled = input[k] * scale;
    if (!bias_h)
      return scaled;
    return scaled + Rounded(Read(bias_h[k / side]) + Read(bias_w[k % side]));
  };
  float maximum = -INFINITY;
  for (std::size_t k = threadIdx.x; k < keys; k += blockDim.x)
    maximum = fmaxf(maximum, value(k));
  maximum = BlockReduce<true>(maximum, shared);
  float sum = 0.F;
  for (std::size_t k = threadIdx.x; k < keys; k += blockDim.x)
    sum += expf(value(k) - maximum);
  sum = BlockReduce<false>(sum, shared);
  Bf16* output = probabilities + row * keys;
  for (std::size_t k = threadIdx.x; k < keys; k += blockDim.x)
    output[k] = Round(expf(value(k) - maximum) / sum);
}

// columns[(oy*out_w + ox)][(c*3 + kh)*3 + kw] = input[y][x][c] with
// y = oy*stride + kh - 1, x = ox*stride + kw - 1, zero outside the image:
// a 3x3 convolution with padding 1 becomes columns * weight[out][in*9]^T.
template<typename T>
__global__ void Im2ColKernel(const T* input, T* columns,
                             std::size_t height, std::size_t width,
                             std::size_t channels, std::size_t stride,
                             std::size_t out_width, std::size_t count) {
  const auto i = Index();
  if (i >= count)
    return;
  const auto taps = channels * 9;
  const auto column = i % taps;
  const auto pixel = i / taps;
  const auto channel = column / 9;
  const auto kh = (column / 3) % 3;
  const auto kw = column % 3;
  // Coordinates in the image padded by one on every side.
  const auto y = (pixel / out_width) * stride + kh;
  const auto x = (pixel % out_width) * stride + kw;
  const bool inside = y >= 1 && x >= 1 && y - 1 < height && x - 1 < width;
  columns[i] = inside ? input[((y - 1) * width + (x - 1)) * channels + channel]
                      : T{0};
}

// One thread per pixel, channels in order, with the reference's rounding
// points (deepencoder.py LayerNorm2d under BF16 autocast):
//   u = bf16(mean(x)); d = bf16(x - u); s = mean_f32(d*d);
//   y = bf16(w * (d / sqrt(s + eps)) + b), the product and the sum rounded
//   separately in FP32 (two eager kernels in the reference).
// Contraction is off so that w*q + b is not fused into one rounding.
__global__ void LayerNorm2dKernel(const Bf16* input, const Bf16* weight,
                                  const Bf16* bias, Bf16* output,
                                  std::size_t pixels, std::size_t channels,
                                  float epsilon) {
#pragma clang fp contract(off)
  const auto pixel = Index();
  if (pixel >= pixels)
    return;
  const Bf16* x = input + pixel * channels;
  Bf16* y = output + pixel * channels;
  const float factor = 1.F / float(channels);
  float sum = 0.F;
  for (std::size_t c = 0; c < channels; ++c)
    sum += Read(x[c]);
  const float mean = Rounded(sum * factor);
  float squares = 0.F;
  for (std::size_t c = 0; c < channels; ++c) {
    const float centered = Rounded(Read(x[c]) - mean);
    squares += centered * centered;
  }
  const float deviation = sqrtf(squares * factor + epsilon);
  for (std::size_t c = 0; c < channels; ++c) {
    const float centered = Rounded(Read(x[c]) - mean);
    const float scaled = Read(weight[c]) * (centered / deviation);
    y[c] = Round(scaled + Read(bias[c]));
  }
}

// One block per row: two-pass FP32 LayerNorm (mean, then centred variance),
// y = w * (rsqrt(var + eps) * (x - mean)) + b, written as Output.
template<typename Input, typename Output>
__global__ void FloatNormKernel(const Input* input, const Bf16* weight,
                                const Bf16* bias, Output* output,
                                std::size_t width, float epsilon) {
  __shared__ float shared[kThreads / kWave];
  const auto row = std::size_t(blockIdx.x);
  const Input* x = input + row * width;
  Output* y = output + row * width;
  float sum = 0.F;
  for (std::size_t i = threadIdx.x; i < width; i += blockDim.x)
    sum += Load(x[i]);
  const float mean = BlockReduce<false>(sum, shared) / float(width);
  float squares = 0.F;
  for (std::size_t i = threadIdx.x; i < width; i += blockDim.x) {
    const float centered = Load(x[i]) - mean;
    squares += centered * centered;
  }
  const float inverse =
      rsqrtf(BlockReduce<false>(squares, shared) / float(width) + epsilon);
  for (std::size_t i = threadIdx.x; i < width; i += blockDim.x)
    Store(y + i,
          Read(weight[i]) * (inverse * (Load(x[i]) - mean)) + Read(bias[i]));
}

// quick_gelu under BF16 autocast: bf16(h * bf16(sigmoid(bf16(1.702f * h)))),
// sigmoid as ATen computes it for reduced types: 1 / (1 + exp(-a)) in FP32.
__global__ void QuickGeluKernel(const Bf16* input, Bf16* output,
                                std::size_t count) {
  const auto i = Index();
  if (i >= count)
    return;
  // The reference's quick_gelu is a torch.jit.script function; under
  // autocast the scripted graph returns FP32 (no rounding between its three
  // operations), and fc2's autocast cast rounds that once to BF16. Measured
  // by I1 (2026-12-09): the eager three-rounding form moves clip_out by a
  // relative L2 of 0.043 with every other stage exact.
  const float h = Read(input[i]);
  const float a = 1.702F * h;
  const float gate = 1.F / (1.F + expf(-a));
  output[i] = Round(h * gate);
}

__global__ void AddToFloatKernel(float* accumulator, const Bf16* values,
                                 std::size_t count) {
  const auto i = Index();
  if (i < count)
    accumulator[i] += Read(values[i]);
}

// features[r][0..width) = bf16(clip[r]), features[r][width..2*width) = sam[r].
__global__ void ConcatFeaturesKernel(const float* clip, const Bf16* sam,
                                     Bf16* features, std::size_t width,
                                     std::size_t count) {
  const auto i = Index();
  if (i >= count)
    return;
  const auto row = i / (2 * width);
  const auto column = i % (2 * width);
  features[i] = column < width ? Round(clip[row * width + column])
                               : sam[row * width + column - width];
}

// ---- fp32 vision mode -----------------------------------------------------

__global__ void PatchifyFloatKernel(const std::uint8_t* pixels, const Bf16* lut,
                                    float* patches, std::size_t side,
                                    std::size_t patch, std::size_t count) {
  const auto i = Index();
  if (i >= count)
    return;
  const auto area = patch * patch;
  const auto width = 3 * area;
  const auto grid = side / patch;
  const auto token = i / width;
  const auto column = i % width;
  const auto channel = column / area;
  const auto y = (token / grid) * patch + (column / patch) % patch;
  const auto x = (token % grid) * patch + column % patch;
  patches[i] = Read(lut[pixels[(y * side + x) * 3 + channel]]);
}

// RelPosKernel in FP32: the two einsums of add_decomposed_rel_pos, channel
// order, no rounding.
__global__ void RelPosFloatKernel(const float* qkv, std::size_t token_width,
                                  const float* table_h, const float* table_w,
                                  float* rel_h, float* rel_w, std::size_t batch,
                                  std::size_t side, std::size_t head_dim,
                                  std::size_t count) {
  const auto i = Index();
  if (i >= count)
    return;
  const auto positions = side * side;
  const auto k = i % side;
  const auto query = (i / side) % positions;
  const auto item = (i / side / positions) % batch;
  const auto head = i / side / positions / batch;
  const float* q =
      qkv + (item * positions + query) * token_width + head * head_dim;
  const float* row_h = table_h + (query / side + side - 1 - k) * head_dim;
  const float* row_w = table_w + (query % side + side - 1 - k) * head_dim;
  float sum_h = 0.F, sum_w = 0.F;
  for (std::size_t c = 0; c < head_dim; ++c) {
    const float value = q[c];
    sum_h = fmaf(value, row_h[c], sum_h);
    sum_w = fmaf(value, row_w[c], sum_w);
  }
  rel_h[i] = sum_h;
  rel_w[i] = sum_w;
}

// BiasSoftmaxKernel in FP32: s[k] = scores[k] * scale + (rel_h + rel_w),
// p = exp(s - max) / sum. Every element is read and written by the same
// thread, so `probabilities` may alias `scores`.
__global__ void BiasSoftmaxFloatKernel(const float* scores, const float* rel_h,
                                       const float* rel_w, float* probabilities,
                                       std::size_t keys, std::size_t side,
                                       float scale) {
  __shared__ float shared[kThreads / kWave];
  const auto row = std::size_t(blockIdx.x);
  const float* input = scores + row * keys;
  const float* bias_h = rel_h ? rel_h + row * side : nullptr;
  const float* bias_w = rel_w ? rel_w + row * side : nullptr;
  const auto value = [&](std::size_t k) {
    const float scaled = input[k] * scale;
    if (!bias_h)
      return scaled;
    return scaled + (bias_h[k / side] + bias_w[k % side]);
  };
  float maximum = -INFINITY;
  for (std::size_t k = threadIdx.x; k < keys; k += blockDim.x)
    maximum = fmaxf(maximum, value(k));
  maximum = BlockReduce<true>(maximum, shared);
  float sum = 0.F;
  for (std::size_t k = threadIdx.x; k < keys; k += blockDim.x)
    sum += expf(value(k) - maximum);
  sum = BlockReduce<false>(sum, shared);
  const float inverse = 1.F / sum;
  float* output = probabilities + row * keys;
  for (std::size_t k = threadIdx.x; k < keys; k += blockDim.x)
    output[k] = expf(value(k) - maximum) * inverse;
}

// One thread per pixel, channels in order: u = mean(x); d = x - u;
// s = mean(d^2); y = w * (d / sqrt(s + eps)) + b, all FP32.
__global__ void LayerNorm2dFloatKernel(const float* input, const Bf16* weight,
                                       const Bf16* bias, float* output,
                                       std::size_t pixels, std::size_t channels,
                                       float epsilon) {
  const auto pixel = Index();
  if (pixel >= pixels)
    return;
  const float* x = input + pixel * channels;
  float* y = output + pixel * channels;
  const float factor = 1.F / float(channels);
  float sum = 0.F;
  for (std::size_t c = 0; c < channels; ++c)
    sum += x[c];
  const float mean = sum * factor;
  float squares = 0.F;
  for (std::size_t c = 0; c < channels; ++c) {
    const float centered = x[c] - mean;
    squares += centered * centered;
  }
  const float deviation = sqrtf(squares * factor + epsilon);
  for (std::size_t c = 0; c < channels; ++c)
    y[c] = Read(weight[c]) * ((x[c] - mean) / deviation) + Read(bias[c]);
}

__global__ void GeluFloatKernel(const float* input, float* output,
                                std::size_t count) {
  const auto i = Index();
  if (i >= count)
    return;
  const float x = input[i];
  output[i] = 0.5F * x * (1.F + erff(x * 0.70710678118654752440F));
}

__global__ void QuickGeluFloatKernel(const float* input, float* output,
                                     std::size_t count) {
  const auto i = Index();
  if (i >= count)
    return;
  const float x = input[i];
  output[i] = x * (1.F / (1.F + expf(-(1.702F * x))));
}

__global__ void AddFloatKernel(const float* left, const float* right,
                               float* output, std::size_t count) {
  const auto i = Index();
  if (i < count)
    output[i] = left[i] + right[i];
}

__global__ void BroadcastWidenKernel(const Bf16* bias, float* output,
                                     std::size_t width, std::size_t count) {
  const auto i = Index();
  if (i < count)
    output[i] = Read(bias[i % width]);
}

std::size_t Product(std::size_t a, std::size_t b) {
  if (b && a > std::numeric_limits<std::size_t>::max() / b)
    throw std::overflow_error("unlimited-svg: vision kernel size overflows");
  return a * b;
}
dim3 Grid(std::size_t count) {
  const auto grid = PointwiseLaunchGrid(count, kThreads);
  return dim3(grid.x, grid.y);
}
// One block per row: the row count is a one-dimensional grid.
unsigned RowBlocks(std::size_t rows) {
  if (rows > std::numeric_limits<std::uint32_t>::max() / kThreads)
    throw std::overflow_error("unlimited-svg: too many rows for one launch");
  return static_cast<unsigned>(rows);
}
void Require(bool condition, const char* message) {
  if (!condition)
    throw std::invalid_argument(std::string("unlimited-svg: ") + message);
}

}  // namespace

void Patchify(const std::uint8_t* pixels, const void* lut, void* patches,
              hipStream_t stream) {
  constexpr std::size_t side = kImageSide, patch = SamConfig{}.patch;
  static_assert(side % patch == 0);
  const auto count =
      Product(Product(side / patch, side / patch), 3 * patch * patch);
  PatchifyKernel<<<Grid(count), kThreads, 0, stream>>>(
      pixels, static_cast<const Bf16*>(lut), static_cast<Bf16*>(patches), side,
      patch, count);
  Check(hipGetLastError(), "launch unlimited-svg patchify");
}

void WindowPartition(const void* tokens, void* windows, std::size_t grid,
                     std::size_t window, std::size_t windows_per_side,
                     std::size_t width, hipStream_t stream) {
  Require(grid && window && width && Product(window, windows_per_side) >= grid,
          "invalid window partition geometry");
  const auto count = Product(
      Product(Product(windows_per_side, windows_per_side), window * window),
      width);
  WindowPartitionKernel<Bf16><<<Grid(count), kThreads, 0, stream>>>(
      static_cast<const Bf16*>(tokens), static_cast<Bf16*>(windows), grid,
      window, windows_per_side, width, count);
  Check(hipGetLastError(), "launch unlimited-svg window partition");
}

void WindowUnpartition(const void* windows, void* tokens, std::size_t grid,
                       std::size_t window, std::size_t windows_per_side,
                       std::size_t width, hipStream_t stream) {
  Require(grid && window && width && Product(window, windows_per_side) >= grid,
          "invalid window unpartition geometry");
  const auto count = Product(Product(grid, grid), width);
  WindowUnpartitionKernel<Bf16><<<Grid(count), kThreads, 0, stream>>>(
      static_cast<const Bf16*>(windows), static_cast<Bf16*>(tokens), grid,
      window, windows_per_side, width, count);
  Check(hipGetLastError(), "launch unlimited-svg window unpartition");
}

void RelPosTerms(const void* qkv, std::size_t token_width,
                 const void* rel_table_h, const void* rel_table_w, void* rel_h,
                 void* rel_w, std::size_t batch, std::size_t heads,
                 std::size_t side, std::size_t head_dim, hipStream_t stream) {
  Require(batch && heads && side && head_dim &&
              Product(heads, head_dim) <= token_width,
          "invalid relative-position geometry");
  const auto count =
      Product(Product(Product(heads, batch), Product(side, side)), side);
  RelPosKernel<<<Grid(count), kThreads, 0, stream>>>(
      static_cast<const Bf16*>(qkv), token_width,
      static_cast<const Bf16*>(rel_table_h),
      static_cast<const Bf16*>(rel_table_w), static_cast<Bf16*>(rel_h),
      static_cast<Bf16*>(rel_w), batch, side, head_dim, count);
  Check(hipGetLastError(), "launch unlimited-svg relative positions");
}

void BiasSoftmax(const float* scores, const void* rel_h, const void* rel_w,
                 void* probabilities, std::size_t rows, std::size_t keys,
                 std::size_t side, float scale, hipStream_t stream) {
  Require(keys && (!rel_h) == (!rel_w), "invalid bias softmax arguments");
  if (rel_h)
    Require(side && Product(side, side) == keys,
            "bias softmax keys must be side*side");
  if (!rows)
    return;
  (void)Product(rows, keys);
  BiasSoftmaxKernel<<<RowBlocks(rows), kThreads, 0, stream>>>(
      scores, static_cast<const Bf16*>(rel_h), static_cast<const Bf16*>(rel_w),
      static_cast<Bf16*>(probabilities), keys, side, scale);
  Check(hipGetLastError(), "launch unlimited-svg bias softmax");
}

void Im2Col3x3(const void* input, void* columns, std::size_t height,
               std::size_t width, std::size_t channels, std::size_t stride,
               hipStream_t stream) {
  Require(height && width && channels && stride, "invalid im2col geometry");
  const auto out_height = (height - 1) / stride + 1;
  const auto out_width = (width - 1) / stride + 1;
  const auto count =
      Product(Product(out_height, out_width), Product(channels, 9));
  Im2ColKernel<Bf16><<<Grid(count), kThreads, 0, stream>>>(
      static_cast<const Bf16*>(input), static_cast<Bf16*>(columns), height,
      width, channels, stride, out_width, count);
  Check(hipGetLastError(), "launch unlimited-svg im2col");
}

void LayerNorm2d(const void* input, const void* weight, const void* bias,
                 void* output, std::size_t pixels, std::size_t channels,
                 float epsilon, hipStream_t stream) {
  Require(channels != 0, "LayerNorm2d needs channels");
  if (!pixels)
    return;
  (void)Product(pixels, channels);
  LayerNorm2dKernel<<<Grid(pixels), kThreads, 0, stream>>>(
      static_cast<const Bf16*>(input), static_cast<const Bf16*>(weight),
      static_cast<const Bf16*>(bias), static_cast<Bf16*>(output), pixels,
      channels, epsilon);
  Check(hipGetLastError(), "launch unlimited-svg LayerNorm2d");
}

void LayerNormFloat(const float* input, const void* weight, const void* bias,
                    void* output, std::size_t rows, std::size_t width,
                    float epsilon, hipStream_t stream) {
  Require(width != 0, "LayerNorm needs a width");
  if (!rows)
    return;
  (void)Product(rows, width);
  FloatNormKernel<float, Bf16><<<RowBlocks(rows), kThreads, 0, stream>>>(
      input, static_cast<const Bf16*>(weight), static_cast<const Bf16*>(bias),
      static_cast<Bf16*>(output), width, epsilon);
  Check(hipGetLastError(), "launch unlimited-svg FP32 layer normalization");
}

void LayerNormToFloat(const void* input, const void* weight, const void* bias,
                      float* output, std::size_t rows, std::size_t width,
                      float epsilon, hipStream_t stream) {
  Require(width != 0, "LayerNorm needs a width");
  if (!rows)
    return;
  (void)Product(rows, width);
  FloatNormKernel<Bf16, float><<<RowBlocks(rows), kThreads, 0, stream>>>(
      static_cast<const Bf16*>(input), static_cast<const Bf16*>(weight),
      static_cast<const Bf16*>(bias), output, width, epsilon);
  Check(hipGetLastError(), "launch unlimited-svg layer normalization to FP32");
}

void QuickGelu(const void* input, void* output, std::size_t count,
               hipStream_t stream) {
  if (!count)
    return;
  QuickGeluKernel<<<Grid(count), kThreads, 0, stream>>>(
      static_cast<const Bf16*>(input), static_cast<Bf16*>(output), count);
  Check(hipGetLastError(), "launch unlimited-svg quick GELU");
}

void AddToFloat(float* accumulator, const void* values, std::size_t count,
                hipStream_t stream) {
  if (!count)
    return;
  AddToFloatKernel<<<Grid(count), kThreads, 0, stream>>>(
      accumulator, static_cast<const Bf16*>(values), count);
  Check(hipGetLastError(), "launch unlimited-svg FP32 residual addition");
}

void ConcatFeatures(const float* clip, const void* sam, void* features,
                    std::size_t rows, std::size_t width, hipStream_t stream) {
  if (!rows || !width)
    return;
  const auto count = Product(Product(rows, width), 2);
  ConcatFeaturesKernel<<<Grid(count), kThreads, 0, stream>>>(
      clip, static_cast<const Bf16*>(sam), static_cast<Bf16*>(features), width,
      count);
  Check(hipGetLastError(), "launch unlimited-svg feature concatenation");
}

// ---- fp32 vision mode -----------------------------------------------------

void PatchifyFloat(const std::uint8_t* pixels, const void* lut, float* patches,
                   hipStream_t stream) {
  constexpr std::size_t side = kImageSide, patch = SamConfig{}.patch;
  const auto count =
      Product(Product(side / patch, side / patch), 3 * patch * patch);
  PatchifyFloatKernel<<<Grid(count), kThreads, 0, stream>>>(
      pixels, static_cast<const Bf16*>(lut), patches, side, patch, count);
  Check(hipGetLastError(), "launch unlimited-svg FP32 patchify");
}

void WindowPartitionFloat(const float* tokens, float* windows, std::size_t grid,
                          std::size_t window, std::size_t windows_per_side,
                          std::size_t width, hipStream_t stream) {
  Require(grid && window && width && Product(window, windows_per_side) >= grid,
          "invalid window partition geometry");
  const auto count = Product(
      Product(Product(windows_per_side, windows_per_side), window * window),
      width);
  WindowPartitionKernel<float><<<Grid(count), kThreads, 0, stream>>>(
      tokens, windows, grid, window, windows_per_side, width, count);
  Check(hipGetLastError(), "launch unlimited-svg FP32 window partition");
}

void WindowUnpartitionFloat(const float* windows, float* tokens,
                            std::size_t grid, std::size_t window,
                            std::size_t windows_per_side, std::size_t width,
                            hipStream_t stream) {
  Require(grid && window && width && Product(window, windows_per_side) >= grid,
          "invalid window unpartition geometry");
  const auto count = Product(Product(grid, grid), width);
  WindowUnpartitionKernel<float><<<Grid(count), kThreads, 0, stream>>>(
      windows, tokens, grid, window, windows_per_side, width, count);
  Check(hipGetLastError(), "launch unlimited-svg FP32 window unpartition");
}

void RelPosTermsFloat(const float* qkv, std::size_t token_width,
                      const float* rel_table_h, const float* rel_table_w,
                      float* rel_h, float* rel_w, std::size_t batch,
                      std::size_t heads, std::size_t side,
                      std::size_t head_dim, hipStream_t stream) {
  Require(batch && heads && side && head_dim &&
              Product(heads, head_dim) <= token_width,
          "invalid relative-position geometry");
  const auto count =
      Product(Product(Product(heads, batch), Product(side, side)), side);
  RelPosFloatKernel<<<Grid(count), kThreads, 0, stream>>>(
      qkv, token_width, rel_table_h, rel_table_w, rel_h, rel_w, batch, side,
      head_dim, count);
  Check(hipGetLastError(), "launch unlimited-svg FP32 relative positions");
}

void BiasSoftmaxFloat(const float* scores, const float* rel_h,
                      const float* rel_w, float* probabilities,
                      std::size_t rows, std::size_t keys, std::size_t side,
                      float scale, hipStream_t stream) {
  Require(keys && (!rel_h) == (!rel_w), "invalid bias softmax arguments");
  if (rel_h)
    Require(side && Product(side, side) == keys,
            "bias softmax keys must be side*side");
  if (!rows)
    return;
  (void)Product(rows, keys);
  BiasSoftmaxFloatKernel<<<RowBlocks(rows), kThreads, 0, stream>>>(
      scores, rel_h, rel_w, probabilities, keys, side, scale);
  Check(hipGetLastError(), "launch unlimited-svg FP32 bias softmax");
}

void Im2Col3x3Float(const float* input, float* columns, std::size_t height,
                    std::size_t width, std::size_t channels, std::size_t stride,
                    hipStream_t stream) {
  Require(height && width && channels && stride, "invalid im2col geometry");
  const auto out_height = (height - 1) / stride + 1;
  const auto out_width = (width - 1) / stride + 1;
  const auto count =
      Product(Product(out_height, out_width), Product(channels, 9));
  Im2ColKernel<float><<<Grid(count), kThreads, 0, stream>>>(
      input, columns, height, width, channels, stride, out_width, count);
  Check(hipGetLastError(), "launch unlimited-svg FP32 im2col");
}

void LayerNorm2dFloat(const float* input, const void* weight, const void* bias,
                      float* output, std::size_t pixels, std::size_t channels,
                      float epsilon, hipStream_t stream) {
  Require(channels != 0, "LayerNorm2d needs channels");
  if (!pixels)
    return;
  (void)Product(pixels, channels);
  LayerNorm2dFloatKernel<<<Grid(pixels), kThreads, 0, stream>>>(
      input, static_cast<const Bf16*>(weight), static_cast<const Bf16*>(bias),
      output, pixels, channels, epsilon);
  Check(hipGetLastError(), "launch unlimited-svg FP32 LayerNorm2d");
}

void LayerNormFloatToFloat(const float* input, const void* weight,
                           const void* bias, float* output, std::size_t rows,
                           std::size_t width, float epsilon,
                           hipStream_t stream) {
  Require(width != 0, "LayerNorm needs a width");
  if (!rows)
    return;
  (void)Product(rows, width);
  FloatNormKernel<float, float><<<RowBlocks(rows), kThreads, 0, stream>>>(
      input, static_cast<const Bf16*>(weight), static_cast<const Bf16*>(bias),
      output, width, epsilon);
  Check(hipGetLastError(), "launch unlimited-svg FP32 to FP32 layer norm");
}

void GeluFloat(const float* input, float* output, std::size_t count,
               hipStream_t stream) {
  if (!count)
    return;
  GeluFloatKernel<<<Grid(count), kThreads, 0, stream>>>(input, output, count);
  Check(hipGetLastError(), "launch unlimited-svg FP32 GELU");
}

void QuickGeluFloat(const float* input, float* output, std::size_t count,
                    hipStream_t stream) {
  if (!count)
    return;
  QuickGeluFloatKernel<<<Grid(count), kThreads, 0, stream>>>(input, output,
                                                             count);
  Check(hipGetLastError(), "launch unlimited-svg FP32 quick GELU");
}

void AddFloat(const float* left, const float* right, float* output,
              std::size_t count, hipStream_t stream) {
  if (!count)
    return;
  AddFloatKernel<<<Grid(count), kThreads, 0, stream>>>(left, right, output,
                                                       count);
  Check(hipGetLastError(), "launch unlimited-svg FP32 addition");
}

void BroadcastWiden(const void* bias, float* output, std::size_t rows,
                    std::size_t width, hipStream_t stream) {
  Require(width != 0, "broadcast needs a width");
  const auto count = Product(rows, width);
  if (!count)
    return;
  BroadcastWidenKernel<<<Grid(count), kThreads, 0, stream>>>(
      static_cast<const Bf16*>(bias), output, width, count);
  Check(hipGetLastError(), "launch unlimited-svg FP32 bias broadcast");
}

// ---- FloatBlas ----------------------------------------------------------------

namespace {

int LtInt(std::size_t size) {
  if (size > std::size_t(std::numeric_limits<int>::max()))
    throw std::overflow_error("unlimited-svg: hipBLASLt dimension exceeds int");
  return static_cast<int>(size);
}
void LtRequire(hipblasStatus_t status, const char* operation) {
  if (status != HIPBLAS_STATUS_SUCCESS)
    throw std::runtime_error(std::string("unlimited-svg: ") + operation +
                             ": hipBLASLt status " +
                             std::to_string(int(status)));
}
void LtLog(hipblasStatus_t status) noexcept {
  if (status != HIPBLAS_STATUS_SUCCESS)
    std::fprintf(stderr, "hipBLAS cleanup failed: %d\n", static_cast<int>(status));
}

}  // namespace

// One column-major problem D[m][n] = op(A) * B + beta * D, FP32 throughout:
// A is m x k (stored k x m when transposed), B is k x n, `batch` strided
// copies of each.
struct FloatBlas::Impl {
  struct Shape {
    bool transpose_a = false;
    std::size_t m = 0, n = 0, k = 0, lda = 0, ldb = 0, ldd = 0;
    std::size_t stride_a = 0, stride_b = 0, stride_d = 0, batch = 1;
    auto operator<=>(const Shape&) const = default;
  };
  struct Plan {
    hipblasLtMatmulDesc_t operation = nullptr;
    hipblasLtMatrixLayout_t a = nullptr, b = nullptr, d = nullptr;
    hipblasLtMatmulAlgo_t algorithm{};
    ~Plan() {
      if (operation)
        LtLog(hipblasLtMatmulDescDestroy(operation));
      for (auto* layout : {a, b, d})
        if (layout)
          LtLog(hipblasLtMatrixLayoutDestroy(layout));
    }
  };
  hipblasLtHandle_t handle = nullptr;
  DeviceBuffer workspace{kWorkspaceBytes};
  std::map<Shape, std::unique_ptr<Plan>> plans;

  Impl() {
    LtRequire(hipblasLtCreate(&handle), "create the FP32 hipBLASLt handle");
  }
  ~Impl() {
    plans.clear();
    if (handle)
      LtLog(hipblasLtDestroy(handle));
  }

  Plan& Resolve(const Shape& shape) {
    if (auto found = plans.find(shape); found != plans.end())
      return *found->second;
    auto plan = std::make_unique<Plan>();
    LtRequire(hipblasLtMatmulDescCreate(&plan->operation, HIPBLAS_COMPUTE_32F,
                                        HIP_R_32F),
              "create an FP32 matmul descriptor");
    const hipblasOperation_t op_a =
        shape.transpose_a ? HIPBLAS_OP_T : HIPBLAS_OP_N;
    const hipblasOperation_t op_b = HIPBLAS_OP_N;
    LtRequire(hipblasLtMatmulDescSetAttribute(plan->operation,
                                              HIPBLASLT_MATMUL_DESC_TRANSA,
                                              &op_a, sizeof(op_a)),
              "set FP32 operation A");
    LtRequire(hipblasLtMatmulDescSetAttribute(plan->operation,
                                              HIPBLASLT_MATMUL_DESC_TRANSB,
                                              &op_b, sizeof(op_b)),
              "set FP32 operation B");
    const auto rows_a = shape.transpose_a ? shape.k : shape.m;
    const auto columns_a = shape.transpose_a ? shape.m : shape.k;
    LtRequire(hipblasLtMatrixLayoutCreate(&plan->a, HIP_R_32F, rows_a,
                                          columns_a, LtInt(shape.lda)),
              "create FP32 layout A");
    LtRequire(hipblasLtMatrixLayoutCreate(&plan->b, HIP_R_32F, shape.k,
                                          shape.n, LtInt(shape.ldb)),
              "create FP32 layout B");
    LtRequire(hipblasLtMatrixLayoutCreate(&plan->d, HIP_R_32F, shape.m,
                                          shape.n, LtInt(shape.ldd)),
              "create FP32 layout D");
    if (shape.batch > 1) {
      const int count = LtInt(shape.batch);
      for (const auto [layout, stride] :
           {std::pair{plan->a, std::int64_t(LtInt(shape.stride_a))},
            std::pair{plan->b, std::int64_t(LtInt(shape.stride_b))},
            std::pair{plan->d, std::int64_t(LtInt(shape.stride_d))}}) {
        LtRequire(hipblasLtMatrixLayoutSetAttribute(
                      layout, HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &count,
                      sizeof(count)),
                  "set FP32 batch count");
        LtRequire(hipblasLtMatrixLayoutSetAttribute(
                      layout, HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
                      &stride, sizeof(stride)),
                  "set FP32 batch stride");
      }
    }
    hipblasLtMatmulPreference_t preference = nullptr;
    LtRequire(hipblasLtMatmulPreferenceCreate(&preference),
              "create an FP32 matmul preference");
    constexpr auto bytes = kWorkspaceBytes;
    const auto status = hipblasLtMatmulPreferenceSetAttribute(
        preference, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &bytes,
        sizeof(bytes));
    if (status != HIPBLAS_STATUS_SUCCESS) {
      LtLog(hipblasLtMatmulPreferenceDestroy(preference));
      LtRequire(status, "set the FP32 matmul workspace");
    }
    hipblasLtMatmulHeuristicResult_t result{};
    int returned = 0;
    const auto heuristic = hipblasLtMatmulAlgoGetHeuristic(
        handle, plan->operation, plan->a, plan->b, plan->d, plan->d, preference,
        1, &result, &returned);
    LtLog(hipblasLtMatmulPreferenceDestroy(preference));
    LtRequire(heuristic, "select an FP32 matmul algorithm");
    if (returned != 1 || result.state != HIPBLAS_STATUS_SUCCESS)
      throw std::runtime_error(
          "unlimited-svg: hipBLASLt has no FP32 algorithm for m=" +
          std::to_string(shape.m) + " n=" + std::to_string(shape.n) +
          " k=" + std::to_string(shape.k) +
          " batch=" + std::to_string(shape.batch));
    plan->algorithm = result.algo;
    return *plans.emplace(shape, std::move(plan)).first->second;
  }

  void Run(const Shape& shape, const float* a, const float* b, float* d,
           float beta, hipStream_t stream) {
    if (!shape.m || !shape.n || !shape.k || !shape.batch)
      throw std::invalid_argument("unlimited-svg: empty FP32 matmul");
    auto& plan = Resolve(shape);
    constexpr float alpha = 1.F;
    LtRequire(hipblasLtMatmul(handle, plan.operation, &alpha, a, plan.a, b,
                              plan.b, &beta, d, plan.d, d, plan.d,
                              &plan.algorithm, workspace.data(),
                              workspace.size(), stream),
              "FP32 matmul");
  }
};

FloatBlas::FloatBlas() : impl_(std::make_unique<Impl>()) {}
FloatBlas::~FloatBlas() = default;
std::size_t FloatBlas::ScratchBytes() const noexcept {
  return impl_->workspace.size();
}

// Column-major view of row-major data: D = output^T [out][rows] = op_T(weight
// stored [in][out]) * input^T [in][rows].
void FloatBlas::Linear(const float* input, const float* weight, float* output,
                       std::size_t rows, std::size_t output_width,
                       std::size_t input_width, float beta,
                       hipStream_t stream) {
  Impl::Shape shape;
  shape.transpose_a = true;
  shape.m = output_width;
  shape.n = rows;
  shape.k = input_width;
  shape.lda = input_width;
  shape.ldb = input_width;
  shape.ldd = output_width;
  impl_->Run(shape, weight, input, output, beta, stream);
}

// scores: D[k][q] (ld keys) = op_T(A = key[d][k]) * B = query[d][q].
void FloatBlas::BatchedScores(const float* query, std::size_t query_stride,
                              std::size_t query_row_stride, const float* key,
                              std::size_t key_stride,
                              std::size_t key_row_stride, float* scores,
                              std::size_t batch, std::size_t queries,
                              std::size_t keys, std::size_t dimension,
                              hipStream_t stream) {
  if (query_row_stride < dimension || key_row_stride < dimension)
    throw std::invalid_argument(
        "unlimited-svg: invalid FP32 batched scores geometry");
  Impl::Shape shape;
  shape.transpose_a = true;
  shape.m = keys;
  shape.n = queries;
  shape.k = dimension;
  shape.lda = key_row_stride;
  shape.ldb = query_row_stride;
  shape.ldd = keys;
  shape.stride_a = key_stride;
  shape.stride_b = query_stride;
  shape.stride_d = Product(queries, keys);
  shape.batch = batch;
  impl_->Run(shape, key, query, scores, 0.F, stream);
}

// apply: D[d][q] (ld output_row_stride) = A = value[d][k] * B = p[k][q].
void FloatBlas::BatchedApply(const float* probabilities, const float* value,
                             std::size_t value_stride,
                             std::size_t value_row_stride, float* output,
                             std::size_t output_stride,
                             std::size_t output_row_stride, std::size_t batch,
                             std::size_t queries, std::size_t keys,
                             std::size_t dimension, hipStream_t stream) {
  if (value_row_stride < dimension || output_row_stride < dimension)
    throw std::invalid_argument(
        "unlimited-svg: invalid FP32 batched apply geometry");
  Impl::Shape shape;
  shape.transpose_a = false;
  shape.m = dimension;
  shape.n = queries;
  shape.k = keys;
  shape.lda = value_row_stride;
  shape.ldb = keys;
  shape.ldd = output_row_stride;
  shape.stride_a = value_stride;
  shape.stride_b = Product(queries, keys);
  shape.stride_d = output_stride;
  shape.batch = batch;
  impl_->Run(shape, value, probabilities, output, 0.F, stream);
}

}  // namespace unlimited_svg::native
