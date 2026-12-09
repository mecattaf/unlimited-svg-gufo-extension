// Adapted from mecattaf/hy-memory-gufo-extension by its author; MIT in this
// repository.
#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string_view>

namespace unlimited_svg::native {

// All pointers are device pointers; values are bf16 (stored as uint16) unless
// a parameter says float. Every function enqueues on `stream` and throws
// std::runtime_error on a launch or library failure.

class DeviceBuffer {
public:
  DeviceBuffer() = default;
  explicit DeviceBuffer(std::size_t bytes);
  ~DeviceBuffer();
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
  DeviceBuffer(DeviceBuffer&& other) noexcept;
  DeviceBuffer& operator=(DeviceBuffer&& other) noexcept;
  // Previous users must be complete before growth. Contents are not retained.
  // Release the old allocation before replacing it, so live device storage
  // never exceeds the bound represented by size(). Failed growth leaves an
  // empty, reusable buffer.
  void Resize(std::size_t bytes);
  // Synchronous host-to-device copy; grows the buffer to bytes.size() first.
  void Upload(std::span<const std::byte> bytes);
  void* data() noexcept { return data_; }
  const void* data() const noexcept { return data_; }
  std::size_t size() const noexcept { return bytes_; }

private:
  void* data_ = nullptr;
  std::size_t bytes_ = 0;
};

void Check(hipError_t result, const char* operation);

// Unchanged from hymemory (declare all of them; hymemory's header omits some
// that its .hip defines).
void FloatToBf16(const float*, void*, std::size_t, hipStream_t);
void Bf16ToFloat(const void*, float*, std::size_t, hipStream_t);
// output = bf16(input * scale)
void Scale(const void* input, void* output, std::size_t count, float scale,
           hipStream_t);
// output = bf16(left + bf16(right * scale))
void Add(const void* left, const void* right, void* output, std::size_t count,
         float scale, hipStream_t);
// values[r][c] = bf16(values[r][c] + bias[c])
void Bias(void* values, const void* bias, std::size_t rows, std::size_t width,
          hipStream_t);
// Torch-ordered LayerNorm over `width` per row, bf16 in and out; bias may be
// null.
void LayerNorm(const void* input, const void* weight, const void* bias,
               void* output, std::size_t rows, std::size_t width, float epsilon,
               hipStream_t);
// Torch-ordered RMSNorm: bf16(weight * bf16(x * rsqrt(mean(x^2) + eps))).
void RmsNorm(const void*, const void*, void*, std::size_t, std::size_t, float,
             hipStream_t, bool canonical_single_query = false);
// Exact (erf) GELU, or the tanh approximation when `approximation`.
void Gelu(const void* input, void* output, std::size_t count,
          bool approximation, hipStream_t);
void SwiGlu(const void*, const void*, void*, std::size_t, hipStream_t);
// packed: [rows][2*width], gate then up per row; output [rows][width] =
// bf16(bf16(silu(gate)) * up).
void PackedSwiGlu(const void*, void*, std::size_t rows, std::size_t width,
                  hipStream_t);
// output[r] = bf16(table[tokens[r]] * scale), `width` values per row.
void Embedding(const void*, const std::uint32_t*, void*, std::size_t,
               std::size_t, float, hipStream_t);
// Uploads the 64 values of rope_table.hpp; throws unless dimension == 128 and
// theta == 10000.
DeviceBuffer RopeFrequencies(std::size_t dimension, float theta);
// NeoX rotate-half RoPE in place on query [rows][query_heads][dimension] and
// key [rows][key_heads][dimension] at positions start..start+rows-1:
// Rope(query, key, rows, query_heads, key_heads, dimension, start,
// inverse_frequencies, stream).
void Rope(void*, void*, std::size_t, std::size_t, std::size_t, std::size_t,
          std::size_t, const float*, hipStream_t);
// Appends `rows` rows of `width` bf16 keys and values at row `start`:
// WriteKv(keys, values, cache_keys, cache_values, rows, width, start, stream).
void WriteKv(const void*, const void*, void*, void*, std::size_t, std::size_t,
             std::size_t, hipStream_t);
// Argmax(logits, tokens, rows, vocabulary, stream): first index wins ties,
// non-finite values are skipped.
void Argmax(const float*, std::uint32_t*, std::size_t, std::size_t,
            hipStream_t);
// output[i] = input[rows[i]] for i < count, `width` bf16 values per row.
void Gather(const void* input, const std::uint32_t* rows, void* output,
            std::size_t count, std::size_t width, hipStream_t stream);

// New. Writes `rows` copies of the `width`-wide bf16 `row` into `output`.
void BroadcastRows(const void* row, void* output, std::size_t rows,
                   std::size_t width, hipStream_t);

class Blas {
public:
  Blas();
  ~Blas();
  Blas(const Blas&) = delete;
  Blas& operator=(const Blas&) = delete;

  // Unchanged: output[rows][out] = input[rows][in] * weight[out][in]^T, bf16 in
  // and out, beta 0.
  void Linear(const void* input, const void* weight, void* output,
              std::size_t rows, std::size_t output_width,
              std::size_t input_width, hipStream_t stream);
  // New: preloads output with `bias` (BroadcastRows) and runs the same GEMM
  // with beta 1 (C == D == output), so the bias joins the FP32 accumulation and
  // the result is rounded once.
  void LinearBias(const void* input, const void* weight, const void* bias,
                  void* output, std::size_t rows, std::size_t output_width,
                  std::size_t input_width, hipStream_t stream);
  // Eager causal attention with hymemory's layouts. One query with grouped
  // heads copies the values to the repeat_kv().contiguous() layout; with one
  // KV head per query head PV reads the cache in place (plan 10 N5).
  // query [queries][query_heads][head_dim], key/value
  // [keys][key_heads][head_dim], output [queries][query_heads][head_dim];
  // scores bf16(qk * scale), causal mask relative to start_position, FP32
  // softmax rounded to bf16, bf16 PV. value_capacity (0: keys) sizes the
  // one-query value copy once.
  void Attention(
      const void* query, const void* key, const void* value, void* output,
      std::size_t queries, std::size_t keys, std::size_t query_heads,
      std::size_t key_heads, std::size_t head_dim, float scale, bool causal,
      std::size_t start_position, hipStream_t stream,
      const std::function<void(std::string_view, const void*, std::size_t,
                               std::size_t)>& observer = {},
      std::size_t value_capacity = 0);
  // New, for vision. `batch` independent products; operand b of batch i starts
  // at base + i * stride (strides in elements). Rows of a matrix are
  // `row_stride` elements apart (token-major data: row_stride is the full token
  // width). scores[i][q][k] = sum_d query_i[q][d] * key_i[k][d]; bf16 in, FP32
  // out, dense output [batch][queries][keys].
  void BatchedScores(const void* query, std::size_t query_stride,
                     std::size_t query_row_stride, const void* key,
                     std::size_t key_stride, std::size_t key_row_stride,
                     float* scores, std::size_t batch, std::size_t queries,
                     std::size_t keys, std::size_t dimension,
                     hipStream_t stream);
  // output_i[q][d] = sum_k probabilities[i][q][k] * value_i[k][d]; bf16 in and
  // out; probabilities dense [batch][queries][keys]; output rows
  // `output_row_stride` apart, batches `output_stride` apart.
  void BatchedApply(const void* probabilities, const void* value,
                    std::size_t value_stride, std::size_t value_row_stride,
                    void* output, std::size_t output_stride,
                    std::size_t output_row_stride, std::size_t batch,
                    std::size_t queries, std::size_t keys,
                    std::size_t dimension, hipStream_t stream);

  // New for --svg-precision fp32 (plan 10 N1; float_ops.hpp).
  // output[rows][out] (FP32) = input[rows][in] (FP32) * weight[out][in]^T
  // (bf16, widened exactly). The input is split into three bf16 terms whose
  // sum is the input exactly (float_ops.hpp detail::SplitF32); each term's
  // products with the bf16 weights are exact in FP32 and hipBLASLt
  // accumulates them in FP32 (bf16 in, FP32 out); the three partial results
  // are added smallest first, (p3 + p2) + p1. FP32 arithmetic up to
  // summation order. Up to detail::kGemvRows rows with aligned operands
  // (float_ops.hpp GemvF32Fits) one FP32 GEMV replaces the split (plan 10 N5);
  // otherwise up to kStackedRows rows the three terms run as one GEMM
  // of 3 * rows rows (the weights are read once); above, as three GEMMs that
  // accumulate into `output` (beta 1), so no partial buffer is needed.
  void LinearF32(const float* input, const void* weight, float* output,
                 std::size_t rows, std::size_t output_width,
                 std::size_t input_width, hipStream_t stream);
  // FP32 causal attention, query heads == key heads. query [queries][heads]
  // [head_dim], key/value [keys][heads][head_dim] (token-major, read in
  // place), output [queries][heads][head_dim], all FP32: scores = FP32 GEMM
  // divided by `divisor`, keys after start + query masked, FP32 softmax,
  // FP32 PV. One query with head_dim 128: the split-K decode kernel over the
  // start + 1 visible keys instead (float_ops.hpp DecodeAttentionF32).
  void AttentionF32(const float* query, const float* key, const float* value,
                    float* output, std::size_t queries, std::size_t keys,
                    std::size_t heads, std::size_t head_dim, float divisor,
                    std::size_t start, hipStream_t stream);
  // Grows the FP32 scratch to these bounds (after waiting for the device),
  // so that later LinearF32 and AttentionF32 calls within them allocate
  // nothing.
  void ReserveF32(std::size_t max_rows, std::size_t max_input,
                  std::size_t max_output, std::size_t max_score_elements);
  static std::size_t ScratchBytesForF32(std::size_t max_rows,
                                        std::size_t max_input,
                                        std::size_t max_output,
                                        std::size_t max_score_elements);
  static constexpr std::size_t kStackedRows = 8;

  // Device bytes currently held: workspace, attention scores, value copy and
  // the FP32 scratch.
  std::size_t ScratchBytes() const noexcept;
  static std::size_t ScratchBytesForAttention(std::size_t max_queries,
                                              std::size_t max_keys,
                                              std::size_t query_heads,
                                              std::size_t head_dim);
  static constexpr std::size_t kWorkspaceBytes = 80ULL << 20;

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace unlimited_svg::native
