// Stub written by the scaffold; package P3 replaces it.
#include <exception>
#include <stdexcept>

#include "vision.hpp"

namespace unlimited_svg {

struct VisionEncoder::Impl {};

VisionEncoder::VisionEncoder(const TensorLookup&, native::Blas&) {
  throw std::logic_error("unlimited-svg: not implemented");
}
VisionEncoder::~VisionEncoder() = default;
// noexcept stubs cannot throw; they stop the process instead.
std::size_t VisionEncoder::ResidentBytes() const noexcept { std::terminate(); }
std::size_t VisionEncoder::ScratchBytes() const noexcept { std::terminate(); }
VisionOutput VisionEncoder::Encode(const PreparedImage&, hipStream_t,
                                   const std::function<bool()>&,
                                   const StageObserver&) {
  throw std::logic_error("unlimited-svg: not implemented");
}

}  // namespace unlimited_svg
