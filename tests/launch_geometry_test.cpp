// Adapted from mecattaf/hy-memory-gufo-extension by its author; MIT in this
// repository.
#include "unlimited_svg/launch_geometry.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
void Require(bool condition, const char* message) {
  if (!condition)
    throw std::runtime_error(message);
}
void CheckCoverage(std::size_t count) {
  constexpr std::uint32_t threads = 256;
  const auto grid = unlimited_svg::native::PointwiseLaunchGrid(count, threads);
  const auto x_items = std::uint64_t(grid.x) * threads;
  Require(x_items <= std::numeric_limits<std::uint32_t>::max(),
          "X global work-item count cannot fit the HSA packet");
  Require(grid.y <= 65536, "Y grid exceeds the pinned CLR limit");
  const auto capacity = x_items * grid.y;
  Require(capacity >= count, "launch does not cover every requested element");
  Require(capacity - count < std::uint64_t(grid.x) * threads,
          "launch contains an unnecessary complete grid row");
  // Quotient/remainder decomposition is a bijection between the flattened
  // block index and its (x,y) coordinates; check both endpoints and the
  // crossing between two grid rows using the actual selected geometry.
  for (const auto index :
       {std::size_t{0}, count - 1, std::min(count - 1, std::size_t(x_items))}) {
    const auto block = index / threads;
    const auto x = block % grid.x, y = block / grid.x;
    const auto lane = index % threads;
    Require(x < grid.x && y < grid.y, "valid element is outside the grid");
    Require((std::uint64_t(y) * grid.x + x) * threads + lane == index,
            "flattened 2D launch loses index bits");
  }
}
}  // namespace

int main() {
  try {
    static_assert(sizeof(std::size_t) >= 8);
    constexpr auto axis = std::uint64_t{1} << 32;
    constexpr auto safe_1d = (axis - 1) / 256 * 256;
    Require(unlimited_svg::native::PointwiseLaunchGrid(safe_1d, 256).y == 1,
            "largest legal one-dimensional launch changed");
    Require(unlimited_svg::native::PointwiseLaunchGrid(safe_1d + 1, 256).y > 1,
            "first invalid one-dimensional launch was not split");
    for (const auto count :
         std::array<std::size_t, 10>{1, 255, 256, 257, safe_1d, safe_1d + 1,
                                     axis - 1, axis, axis + 1, 2 * axis})
      CheckCoverage(count);
    const auto long_grid =
        unlimited_svg::native::PointwiseLaunchGrid(2 * axis, 256);
    Require(long_grid.x == 65536 && long_grid.y == 512,
            "16k score geometry must cover 2^33 elements with bounded axes");
    bool rejected_empty = false, rejected_oversized = false;
    try {
      (void)unlimited_svg::native::PointwiseLaunchGrid(0, 256);
    } catch (const std::invalid_argument&) {
      rejected_empty = true;
    }
    try {
      (void)unlimited_svg::native::PointwiseLaunchGrid(
          std::numeric_limits<std::size_t>::max(), 256);
    } catch (const std::overflow_error&) {
      rejected_oversized = true;
    }
    Require(rejected_empty && rejected_oversized,
            "invalid geometry was accepted");
    std::cout << "HSA axis limits and 64-bit index coverage pass; no GPU "
                 "allocation\n";
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
