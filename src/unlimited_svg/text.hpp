// Adapted from mecattaf/hy-memory-gufo-extension by its author; MIT in this
// repository.
#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>

#include "model_config.hpp"
#include "native_ops.hpp"
#include "tensor.hpp"

namespace unlimited_svg {

// Device KV rows of one layer: token-major [capacity][heads * head_dim] bf16.
struct LayerKv {
  void* key = nullptr;
  void* value = nullptr;
};
struct KvView {
  std::span<const LayerKv> layers;
  std::size_t capacity = 0;
};

// Hidden rows are bf16, or FP32 when config().precision is kFp32.
struct TextOutput {
  const void* unnormalized_hidden = nullptr;  // device [rows][hidden]
  const void* normalized_hidden = nullptr;    // device [rows][hidden]
  const float* logits = nullptr;  // device FP32 [logit_rows][vocabulary]
  std::size_t rows = 0, logit_rows = 0;
};

// The DeepSeek-V2 MoE decoder of section 3.6. config.precision selects the
// arithmetic (model_config.hpp): bf16 is 0.1.0's PyTorch-BF16-exact path;
// fp32 keeps every activation, the KV rows (LayerKv buffers of FP32 rows)
// and the logits in FP32. Embeddings, inputs and hidden outputs are bf16 or
// FP32 rows accordingly.
class TextDecoder {
public:
  // Uploads every decoder tensor (dtype, shape and byte size checked). `blas`
  // must outlive this.
  TextDecoder(const TensorLookup& tensors, native::Blas& blas,
              DecoderConfig config = {});
  ~TextDecoder();
  TextDecoder(const TextDecoder&) = delete;
  TextDecoder& operator=(const TextDecoder&) = delete;
  const DecoderConfig& config() const noexcept;
  std::size_t ResidentBytes() const noexcept;
  std::size_t ScratchBytes() const noexcept;
  std::size_t ScratchBytesForRows(std::size_t max_rows,
                                  std::size_t max_keys) const;
  // Reserves scratch for prefill of `max_rows` and decode against `max_keys`
  // positions.
  void Reserve(std::size_t max_rows, std::size_t max_keys);
  // Embedding rows for device token ids; the returned buffer is writable (the
  // runner overwrites the image rows) and valid until the next Embed.
  void* Embed(const std::uint32_t* device_tokens, std::size_t rows,
              hipStream_t stream);
  // Appends K/V rows at start_position.., returns the last row's logits
  // (all_logits false) or every row's. `cancelled` is polled between layers;
  // when it returns true Forward throws std::runtime_error("generation
  // cancelled") (as VisionEncoder::Encode does).
  TextOutput Forward(const void* input_embeddings, std::size_t rows,
                     std::size_t start_position, KvView cache, bool all_logits,
                     hipStream_t stream,
                     const std::function<bool()>& cancelled = {},
                     const StageObserver& observer = {});
  // Logits (FP32, bf16-rounded values widened) of `rows` normalized hidden
  // rows; valid until the next Forward or Project.
  const float* Project(const void* normalized_hidden, std::size_t rows,
                       hipStream_t stream);

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace unlimited_svg
