// FP32-activation primitives of --svg-precision fp32 (plan 10 N1). New in
// 0.2.0; MIT. Weights stay bf16 in device memory and are widened exactly
// where they are read; every activation is FP32 and nothing is rounded to
// bf16. This is PyTorch's model.float() arithmetic up to summation order; it
// does not claim PyTorch's bits.
//
// All pointers are device pointers. Every function enqueues on `stream` and
// throws std::runtime_error on a launch failure.
#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace unlimited_svg::native {

// output[r] = float(table[tokens[r]]), `width` values per row (bf16 table).
void EmbeddingF32(const void* table, const std::uint32_t* tokens,
                  float* output, std::size_t rows, std::size_t width,
                  hipStream_t stream);
// DeepseekV2RMSNorm in FP32: weight * (x * rsqrt(mean(x^2) + epsilon)), the
// bf16 weight widened.
void RmsNormF32(const float* input, const void* weight, float* output,
                std::size_t rows, std::size_t width, float epsilon,
                hipStream_t stream);
// output = left + right.
void AddF32(const float* left, const float* right, float* output,
            std::size_t count, hipStream_t stream);
// packed: [rows][2 * width], gate then up per row; output [rows][width] =
// silu(gate) * up with silu(x) = x / (1 + exp(-x)), all FP32.
void PackedSwiGluF32(const float* packed, float* output, std::size_t rows,
                     std::size_t width, hipStream_t stream);
// NeoX rotate-half RoPE in place on FP32 query and key rows at positions
// start..start+rows-1, with FP32 cos and sin of the same FP32 angle as
// native::Rope (not rounded): q' = q * cos + rotate_half(q) * sin, each
// product and the sum rounded on their own as eager PyTorch does.
void RopeF32(float* query, float* key, std::size_t rows,
             std::size_t query_heads, std::size_t key_heads,
             std::size_t dimension, std::size_t start,
             const float* inverse_frequencies, hipStream_t stream);
// Appends `rows` FP32 rows of `width` keys and values at row `start`.
void WriteKvF32(const float* keys, const float* values, void* cache_keys,
                void* cache_values, std::size_t rows, std::size_t width,
                std::size_t start, hipStream_t stream);

namespace detail {
// The exact three-term split of FP32 values into bf16 (Blas::LinearF32):
// parts[0 .. count) = h1 = bf16(x), parts[count .. 2 count) = h2 =
// bf16(x - h1), parts[2 count .. 3 count) = h3 = x - h1 - h2. x - h1 and
// (x - h1) - h2 are exact in FP32 and h3 has at most 8 significant bits, so
// h1 + h2 + h3 == x for every finite x whose terms stay normal.
void SplitF32(const float* input, void* parts, std::size_t count,
              hipStream_t stream);
// output = (partial[2] + partial[1]) + partial[0], each partial `count`
// values apart: the three split products, smallest terms first.
void SumSplitF32(const float* partials, float* output, std::size_t count,
                 hipStream_t stream);
// In place on head-major scores [heads][queries][keys]: s = raw / divisor
// (LlamaAttention's matmul(q, k^T) / math.sqrt(head_dim)), keys after
// start + query masked, then an FP32 softmax per row (maximum,
// expf(s - maximum) summed, divided by the sum).
void CausalSoftmaxF32(float* scores, std::size_t heads, std::size_t queries,
                      std::size_t keys, float divisor, std::size_t start,
                      hipStream_t stream);

// Plan 10 N5 step 3 (fp32 decode). FP32 arithmetic, not PyTorch's order.
// GemvF32: output[rows][out] = input[rows][in] * float(weight[out][in])^T for
// rows <= kGemvRows, one wave per output column, FP32 fused multiply-adds;
// needs in % 8 == 0 and 16-byte aligned input and weight (GemvF32Fits).
inline constexpr std::size_t kGemvRows = 8;
bool GemvF32Fits(const float* input, const void* weight, std::size_t rows,
                 std::size_t in);
void GemvF32(const float* input, const void* weight, float* output,
             std::size_t rows, std::size_t out, std::size_t in,
             hipStream_t stream);
// One-query FP32 attention on the token-major FP32 cache (head width 128):
// query [heads][128], key/value [keys][heads][128], output [heads][128];
// scores divided by `divisor`, online FP32 softmax over the `keys` keys,
// split into DecodeSplits(keys) spans of kDecodeSpan keys (one span up to
// 2 * kDecodeSpan keys) merged by a second kernel through `partial`
// (DecodePartialElements floats; unused with one span).
inline constexpr std::size_t kDecodeSpan = 256, kMaxDecodeSplits = 128;
std::size_t DecodeSplits(std::size_t keys);
std::size_t DecodePartialElements(std::size_t keys, std::size_t heads);
void DecodeAttentionF32(const float* query, const float* key,
                        const float* value, float* output, float* partial,
                        std::size_t keys, std::size_t heads,
                        std::size_t dimension, float divisor,
                        hipStream_t stream);
}  // namespace detail

}  // namespace unlimited_svg::native
