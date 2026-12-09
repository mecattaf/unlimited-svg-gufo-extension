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
  // Unchanged: eager causal attention with hymemory's layouts and one-query
  // value copy. query [queries][query_heads][head_dim], key/value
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

  // Device bytes currently held: workspace, attention scores, value copy.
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
