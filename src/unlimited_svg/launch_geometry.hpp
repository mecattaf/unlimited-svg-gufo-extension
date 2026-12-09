// Adapted from mecattaf/hy-memory-gufo-extension by its author; MIT in this
// repository.
#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace unlimited_svg::native {

struct LaunchGrid {
  std::uint32_t x;
  std::uint32_t y;
};

// CLR validates each grid*block axis against UINT32_MAX before emitting an
// HSA dispatch packet. The product across axes may exceed that limit.
inline LaunchGrid PointwiseLaunchGrid(std::size_t elements,
                                      std::uint32_t threads) {
  if (!elements || !threads)
    throw std::invalid_argument("unlimited-svg: empty pointwise launch");
  const auto blocks = elements / threads + (elements % threads != 0);
  constexpr auto axis_limit = std::numeric_limits<std::uint32_t>::max();
  if (blocks <= axis_limit / threads)
    return {static_cast<std::uint32_t>(blocks), 1};
  constexpr std::size_t width = 65536;
  const auto height = blocks / width + (blocks % width != 0);
  // The pinned CLR also limits grid Y/Z to 65536 on gfx12. Keep this
  // geometry valid there as well as on the qualified gfx1151 target.
  if (width > axis_limit / threads || height > 65536)
    throw std::overflow_error(
        "unlimited-svg: pointwise grid exceeds HIP axis limits");
  return {static_cast<std::uint32_t>(width),
          static_cast<std::uint32_t>(height)};
}

}  // namespace unlimited_svg::native
