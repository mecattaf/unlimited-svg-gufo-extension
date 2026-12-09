#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <functional>
#include <memory>

#include "image.hpp"
#include "model_config.hpp"
#include "native_ops.hpp"
#include "tensor.hpp"

namespace unlimited_svg {

// Arithmetic of the vision tower (plan 10, N1). The runner maps the provider
// option --svg-precision onto this.
enum class VisionPrecision {
  // The card's run: BF16 weights under BF16 autocast, the rounding points of
  // plan 04 section 3; bf16 image rows. 0.1.0's path, bit for bit.
  kBf16,
  // FP32 activations everywhere, BF16 weights widened exactly (PyTorch's
  // model.float() up to summation order); FP32 image rows.
  kFloat32,
};

// The tower each --svg-precision runs: fp32 -> kFloat32, bf16 -> kBf16.
inline constexpr VisionPrecision VisionPrecisionFor(Precision precision) {
  return precision == Precision::kFp32 ? VisionPrecision::kFloat32
                                       : VisionPrecision::kBf16;
}

struct VisionOutput {
  // device [kImageRows][1280] of `dtype` (bf16 or FP32), valid until the
  // next Encode
  const void* rows = nullptr;
  std::size_t count = 0, width = 0;
  StageDtype dtype = StageDtype::kBf16;
};

// SAM ViT-B at 2048, CLIP-L on SAM features, projector and token layout
// (sections 3.2 to 3.5).
class VisionEncoder {
public:
  // Uploads SAM, CLIP and projector weights and the position tables. `blas`
  // must outlive this.
  VisionEncoder(const TensorLookup& tensors, native::Blas& blas,
                VisionPrecision precision = VisionPrecision::kBf16);
  ~VisionEncoder();
  VisionEncoder(const VisionEncoder&) = delete;
  VisionEncoder& operator=(const VisionEncoder&) = delete;
  VisionPrecision precision() const noexcept;
  std::size_t ResidentBytes() const noexcept;
  std::size_t ScratchBytes()
      const noexcept;  // all scratch is allocated in the constructor
  // `cancelled` is polled between blocks; when it returns true Encode throws
  // std::runtime_error("generation cancelled").
  VisionOutput Encode(const PreparedImage& image, hipStream_t stream,
                      const std::function<bool()>& cancelled = {},
                      const StageObserver& observer = {});

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace unlimited_svg
