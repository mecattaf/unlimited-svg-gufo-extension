#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>

// All pointers are device pointers; bf16 (stored as uint16) unless said
// otherwise. Each function enqueues on the stream and throws
// std::runtime_error on a launch failure.
namespace unlimited_svg::native {

// pixels: RGB8 [2048][2048][3]; lut: 256 bf16 values; patches: [16384][768],
// column c*256+kh*16+kw.
void Patchify(const std::uint8_t* pixels, const void* lut, void* patches,
              hipStream_t);
// tokens [grid*grid][width] -> windows [wps*wps][window*window][width], zero
// padded.
void WindowPartition(const void* tokens, void* windows, std::size_t grid,
                     std::size_t window, std::size_t windows_per_side,
                     std::size_t width, hipStream_t);
// Inverse of WindowPartition: crops the padding away.
void WindowUnpartition(const void* windows, void* tokens, std::size_t grid,
                       std::size_t window, std::size_t windows_per_side,
                       std::size_t width, hipStream_t);
// qkv: token-major [batch*side*side][token_width], q of head h at column
// h*head_dim. rel_h, rel_w: bf16 [heads][batch][side*side][side] (head-major).
// rel tables: bf16 [2*side-1][head_dim].
void RelPosTerms(const void* qkv, std::size_t token_width,
                 const void* rel_table_h, const void* rel_table_w, void* rel_h,
                 void* rel_w, std::size_t batch, std::size_t heads,
                 std::size_t side, std::size_t head_dim, hipStream_t);
// scores: FP32 [rows][keys]; probabilities: bf16 [rows][keys]. rel_h/rel_w rows
// correspond to score rows (null for no bias): p = softmax(scores*scale +
// bf16(rel_h[k/side] + rel_w[k%side])).
void BiasSoftmax(const float* scores, const void* rel_h, const void* rel_w,
                 void* probabilities, std::size_t rows, std::size_t keys,
                 std::size_t side, float scale, hipStream_t);
// input NHWC [height][width][channels] -> columns [out_h*out_w][channels*9],
// column (c*3+kh)*3+kw, zero padding 1.
void Im2Col3x3(const void* input, void* columns, std::size_t height,
               std::size_t width, std::size_t channels, std::size_t stride,
               hipStream_t);
// Per pixel over `channels`, the rounding points of section 3.3 step 5.
void LayerNorm2d(const void* input, const void* weight, const void* bias,
                 void* output, std::size_t pixels, std::size_t channels,
                 float epsilon, hipStream_t);
// FP32 input rows -> LayerNorm in FP32 -> bf16 output (CLIP).
void LayerNormFloat(const float* input, const void* weight, const void* bias,
                    void* output, std::size_t rows, std::size_t width,
                    float epsilon, hipStream_t);
// Same, FP32 output kept (CLIP pre-layer norm): bf16 input, FP32 output.
void LayerNormToFloat(const void* input, const void* weight, const void* bias,
                      float* output, std::size_t rows, std::size_t width,
                      float epsilon, hipStream_t);
// bf16(h * sigmoid(1.702f * h)), all FP32, one rounding (what the reference's
// scripted quick_gelu returns under autocast, rounded by fc2's cast).
void QuickGelu(const void* input, void* output, std::size_t count, hipStream_t);
void AddToFloat(float* accumulator, const void* values, std::size_t count,
                hipStream_t);  // acc += float(v)
// features[rows][2*width]: bf16(clip[rows][width] FP32) then sam[rows][width]
// bf16.
void ConcatFeatures(const float* clip, const void* sam, void* features,
                    std::size_t rows, std::size_t width, hipStream_t);

// ---- fp32 vision mode (plan 10, N1): FP32 activations, BF16 weights widened
// exactly. Same geometry and layouts as the bf16 functions above; every value
// is FP32 and nothing is rounded to BF16. This is PyTorch's model.float()
// arithmetic up to summation order.

// patches[16384][768] FP32 = float(lut[pixel]) (the pixel values stay the
// card's bf16-rounded values, widened exactly).
void PatchifyFloat(const std::uint8_t* pixels, const void* lut, float* patches,
                   hipStream_t);
void WindowPartitionFloat(const float* tokens, float* windows, std::size_t grid,
                          std::size_t window, std::size_t windows_per_side,
                          std::size_t width, hipStream_t);
void WindowUnpartitionFloat(const float* windows, float* tokens,
                            std::size_t grid, std::size_t window,
                            std::size_t windows_per_side, std::size_t width,
                            hipStream_t);
// rel_h = sum_c q[c] * table_h[qy - k + side - 1][c] (and rel_w), FP32 qkv and
// tables, FP32 output, layout as RelPosTerms.
void RelPosTermsFloat(const float* qkv, std::size_t token_width,
                      const float* rel_table_h, const float* rel_table_w,
                      float* rel_h, float* rel_w, std::size_t batch,
                      std::size_t heads, std::size_t side, std::size_t head_dim,
                      hipStream_t);
// p = softmax(scores*scale + rel_h[k/side] + rel_w[k%side]) in FP32, written
// to `probabilities`, which may be `scores` itself (in place).
void BiasSoftmaxFloat(const float* scores, const float* rel_h,
                      const float* rel_w, float* probabilities,
                      std::size_t rows, std::size_t keys, std::size_t side,
                      float scale, hipStream_t);
void Im2Col3x3Float(const float* input, float* columns, std::size_t height,
                    std::size_t width, std::size_t channels, std::size_t stride,
                    hipStream_t);
// deepencoder.py LayerNorm2d in FP32: u = mean(x); s = mean((x - u)^2);
// y = w * ((x - u) / sqrt(s + eps)) + b; bf16 weight and bias widened.
void LayerNorm2dFloat(const float* input, const void* weight, const void* bias,
                      float* output, std::size_t pixels, std::size_t channels,
                      float epsilon, hipStream_t);
// FP32 rows in and out (the two-pass FP32 LayerNorm of LayerNormFloat).
void LayerNormFloatToFloat(const float* input, const void* weight,
                           const void* bias, float* output, std::size_t rows,
                           std::size_t width, float epsilon, hipStream_t);
// Exact GELU, 0.5 x (1 + erf(x / sqrt 2)), FP32 in place or out of place.
void GeluFloat(const float* input, float* output, std::size_t count,
               hipStream_t);
// x * sigmoid(1.702 x), FP32.
void QuickGeluFloat(const float* input, float* output, std::size_t count,
                    hipStream_t);
// output = left + right, FP32.
void AddFloat(const float* left, const float* right, float* output,
              std::size_t count, hipStream_t);
// output[r][c] = float(bias[c]) for r < rows (bias bf16).
void BroadcastWiden(const void* bias, float* output, std::size_t rows,
                    std::size_t width, hipStream_t);

// FP32 GEMMs through hipBLASLt (FP32 inputs, compute and output) with the
// layouts of Blas::Linear, BatchedScores and BatchedApply. Owns its handle
// and workspace; plans are cached per shape.
class FloatBlas {
public:
  FloatBlas();
  ~FloatBlas();
  FloatBlas(const FloatBlas&) = delete;
  FloatBlas& operator=(const FloatBlas&) = delete;
  // output[rows][out] = input[rows][in] * weight[out][in]^T + beta * output.
  void Linear(const float* input, const float* weight, float* output,
              std::size_t rows, std::size_t output_width,
              std::size_t input_width, float beta, hipStream_t stream);
  void BatchedScores(const float* query, std::size_t query_stride,
                     std::size_t query_row_stride, const float* key,
                     std::size_t key_stride, std::size_t key_row_stride,
                     float* scores, std::size_t batch, std::size_t queries,
                     std::size_t keys, std::size_t dimension,
                     hipStream_t stream);
  void BatchedApply(const float* probabilities, const float* value,
                    std::size_t value_stride, std::size_t value_row_stride,
                    float* output, std::size_t output_stride,
                    std::size_t output_row_stride, std::size_t batch,
                    std::size_t queries, std::size_t keys,
                    std::size_t dimension, hipStream_t stream);
  std::size_t ScratchBytes() const noexcept;
  static constexpr std::size_t kWorkspaceBytes = 32ULL << 20;

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace unlimited_svg::native
