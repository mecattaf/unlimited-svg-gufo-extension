#pragma once

#include <array>
#include <cstdint>

namespace unlimited_svg::native::detail {

// RoPE inverse frequencies for head width 128 and base 10000, as FP32 bit
// patterns, index 0 first. Provenance: computed on the CPU with the
// reference's torch 2.13.0+rocm10.1.0 (git
// a8ec1f47c5b233927bf23f5cd8f68db3475af226) as
//   1.0 / (10000 ** (torch.arange(0, 128, 2, dtype=torch.int64).float() / 128))
// which is the expression in transformers 4.46.3 LlamaRotaryEmbedding; on the
// same host 1.0f / powf(10000.0f, (2*i)/128.0f) reproduces all 64 values
// (tests/native_ops_test.cpp checks both on the GPU host). Pattern of
// hymemory's released_rope.hpp.
inline constexpr std::array<std::uint32_t, 64> kRopeInverseFrequencyBits{
    0x3f800000U, 0x3f5dafd7U, 0x3f3ff911U, 0x3f263de0U, 0x3f0ff59aU,
    0x3ef953cfU, 0x3ed7e89bU, 0x3ebaf81bU, 0x3ea1e89bU, 0x3e8c3504U,
    0x3e72d423U, 0x3e5247edU, 0x3e361887U, 0x3e1db040U, 0x3e088d77U,
    0x3dec7fd6U, 0x3dcccccdU, 0x3db15978U, 0x3d99940dU, 0x3d84fe4dU,
    0x3d6655c2U, 0x3d47763fU, 0x3d2cba15U, 0x3d159348U, 0x3d0186e3U,
    0x3ce054d2U, 0x3cc2434fU, 0x3ca8398bU, 0x3c91ad39U, 0x3c7c4d33U,
    0x3c5a7bf2U, 0x3c3d3311U, 0x3c23d70aU, 0x3c0de12dU, 0x3bf5b9b0U,
    0x3bd4ca15U, 0x3bb8449cU, 0x3b9f91ccU, 0x3b8a2e77U, 0x3b6f520eU,
    0x3b4f3e38U, 0x3b33770fU, 0x3b1b690dU, 0x3b06946fU, 0x3ae91528U,
    0x3ac9d75cU, 0x3aaec98eU, 0x3a975c0eU, 0x3a83126fU, 0x3a6301e2U,
    0x3a44948cU, 0x3a2a3b44U, 0x3a136a16U, 0x39ff4facU, 0x39dd1725U,
    0x39bf74d7U, 0x39a5cb60U, 0x398f9272U, 0x3978a815U, 0x395753e4U,
    0x393a7753U, 0x39217916U, 0x390bd472U, 0x38f22ce2U,
};

}  // namespace unlimited_svg::native::detail
