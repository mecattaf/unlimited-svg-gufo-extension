// Stub written by the scaffold; package P1 replaces it.
#include "position_tables.hpp"

#include <stdexcept>

namespace unlimited_svg {

std::vector<float> ResizeBicubicAntialias(std::span<const float>, std::size_t,
                                          std::size_t, std::size_t, std::size_t,
                                          std::size_t) {
  throw std::logic_error("unlimited-svg: not implemented");
}
std::vector<float> InterpolateLinear(std::span<const float>, std::size_t,
                                     std::size_t, std::size_t) {
  throw std::logic_error("unlimited-svg: not implemented");
}
VisionTables BuildVisionTables(const TensorLookup&) {
  throw std::logic_error("unlimited-svg: not implemented");
}

}  // namespace unlimited_svg
