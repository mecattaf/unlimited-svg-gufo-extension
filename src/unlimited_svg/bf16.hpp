#pragma once

#include <bit>
#include <cstdint>

namespace unlimited_svg {

// Host BF16 helpers, bit-identical to the device helpers in native_ops.hip
// (Round and Read). Inside namespace unlimited_svg::native these names are
// hidden by the device launch wrappers native::Bf16ToFloat(...): call the host
// helpers there as ::unlimited_svg::RoundToBf16 / ::unlimited_svg::Bf16ToFloat.

// Round to nearest even; NaN keeps a quiet payload. Same bits as native::Round.
constexpr std::uint16_t RoundToBf16(float value) noexcept {
  const auto bits = std::bit_cast<std::uint32_t>(value);
  if ((bits & 0x7fffffffU) > 0x7f800000U)
    return static_cast<std::uint16_t>((bits >> 16) | 0x40U);
  return static_cast<std::uint16_t>((bits + 0x7fffU + ((bits >> 16) & 1U)) >>
                                    16);
}

// Exact widening; every BF16 value is representable in FP32.
constexpr float Bf16ToFloat(std::uint16_t bits) noexcept {
  return std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16);
}

}  // namespace unlimited_svg
