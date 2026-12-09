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

struct VisionOutput {
  const void* rows =
      nullptr;  // device bf16 [kImageRows][1280], valid until the next Encode
  std::size_t count = 0, width = 0;
};

// SAM ViT-B at 2048, CLIP-L on SAM features, projector and token layout
// (sections 3.2 to 3.5).
class VisionEncoder {
public:
  // Uploads SAM, CLIP and projector weights and the position tables. `blas`
  // must outlive this.
  VisionEncoder(const TensorLookup& tensors, native::Blas& blas);
  ~VisionEncoder();
  VisionEncoder(const VisionEncoder&) = delete;
  VisionEncoder& operator=(const VisionEncoder&) = delete;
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
