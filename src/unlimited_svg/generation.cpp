// The loop detector is Limn's (Limn_Image_to_SVG 766159b, Apache-2.0; see
// generation.hpp and THIRD_PARTY_NOTICES.md), reimplemented in C++.
#include "generation.hpp"

#include <algorithm>
#include <stdexcept>

namespace unlimited_svg {

std::optional<std::size_t> LoopPeriod(
    std::span<const std::uint32_t> generated,
    const LoopGuardParameters& parameters) noexcept {
  const auto window = parameters.window;
  const auto max_period = parameters.max_period;
  if (window == 0 || max_period == 0 || generated.size() < window + max_period)
    return std::nullopt;
  // Limn: tail = last window + max_period tokens; period p repeats when
  // tail[-window:] == tail[-window - p : len(tail) - p].
  const auto last = generated.last(window);
  for (std::size_t period = 1; period <= max_period; ++period) {
    const auto earlier =
        generated.subspan(generated.size() - window - period, window);
    if (std::equal(last.begin(), last.end(), earlier.begin()))
      return period;
  }
  return std::nullopt;
}

std::optional<std::size_t> LoopGuardFires(
    std::span<const std::uint32_t> generated,
    const LoopGuardParameters& parameters) noexcept {
  if (parameters.every == 0 || generated.empty() ||
      generated.size() % parameters.every != 0)
    return std::nullopt;
  return LoopPeriod(generated, parameters);
}

bool ParseLoopGuardOption(const std::string* value) {
  if (!value)
    return kLoopGuardDefault;
  if (*value == "on")
    return true;
  if (*value == "off")
    return false;
  throw std::invalid_argument(
      "unlimited-svg: --svg-loop-guard must be on or off");
}

}  // namespace unlimited_svg
