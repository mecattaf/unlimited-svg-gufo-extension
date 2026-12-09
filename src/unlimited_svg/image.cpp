// Stub written by the scaffold; package P1 replaces it.
#include "image.hpp"

#include <exception>
#include <stdexcept>

namespace unlimited_svg {

PreparedImage PrepareImage(std::span<const std::uint8_t>) {
  throw std::logic_error("unlimited-svg: not implemented");
}
RgbImage CompositeOnWhite(const RgbImage&, std::span<const std::uint8_t>) {
  throw std::logic_error("unlimited-svg: not implemented");
}
RgbImage ResizeBicubicPil(const RgbImage&, std::uint32_t, std::uint32_t) {
  throw std::logic_error("unlimited-svg: not implemented");
}
PreparedImage PadToSquare(const RgbImage&) {
  throw std::logic_error("unlimited-svg: not implemented");
}
// noexcept stubs cannot throw; they stop the process instead.
bool PngHasExifChunk(std::span<const std::uint8_t>) noexcept {
  std::terminate();
}
std::int64_t RoundHalfEven(double) noexcept { std::terminate(); }
std::array<std::uint8_t, 32> PixelDigest(const PreparedImage&) {
  throw std::logic_error("unlimited-svg: not implemented");
}

}  // namespace unlimited_svg
