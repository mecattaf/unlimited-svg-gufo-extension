#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>

namespace unlimited_svg {

inline constexpr std::string_view kModelId = "unlimited-svg";
inline constexpr std::string_view kArchitecture = "UnlimitedSVGForCausalLM";
inline constexpr std::string_view kNumericProfile = "unlimited-svg-bf16-v1";
inline constexpr std::string_view kPreprocessingVersion =
    "unlimited-svg-prep-v1";
inline constexpr std::string_view kPromptText = "<image> SVG:";

inline constexpr std::size_t kImageSide = 2048;  // pixels of the padded square
inline constexpr std::uint8_t kPadGray = 127;
inline constexpr std::size_t kGrid = 32;  // projected tokens per side
inline constexpr std::size_t kImageRows = kGrid * (kGrid + 1) + 1;  // 1057
inline constexpr std::size_t kPromptTokens = 1 + kImageRows + 2;    // 1060
inline constexpr std::size_t kImageSpanBegin = 1;  // first image row
inline constexpr std::size_t kImageSpanEnd =
    1 + kImageRows;  // 1058, one past the separator
inline constexpr std::size_t kNativeContext = 32768;
inline constexpr std::size_t kVocabulary = 129280;

inline constexpr std::uint32_t kBosToken = 0;
inline constexpr std::uint32_t kEosToken = 1;
inline constexpr std::uint32_t kImageToken = 128815;
inline constexpr std::uint32_t kSvgToken = 125430;  // "ĠSVG"
inline constexpr std::uint32_t kColonToken = 28;    // ":"

// --svg-precision (plan 10 N1): the arithmetic of the activations. kFp32 keeps
// every activation, the KV cache and the logits in FP32 with the BF16 weights
// widened exactly; kBf16 is 0.1.0's path, bit-identical to the model card's
// PyTorch BF16 run. The runner parses the option once and hands this value to
// the decoder and the vision encoder.
enum class Precision { kFp32, kBf16 };
inline constexpr std::string_view kFp32NumericProfile = "unlimited-svg-fp32-v1";

inline Precision ParsePrecision(std::string_view value) {
  if (value == "fp32")
    return Precision::kFp32;
  if (value == "bf16")
    return Precision::kBf16;
  throw std::invalid_argument(
      "unlimited-svg: --svg-precision must be fp32 or bf16");
}
inline std::string_view PrecisionName(Precision precision) {
  return precision == Precision::kFp32 ? "fp32" : "bf16";
}
// The state ABI and cache identity: states of the two modes never mix.
inline std::string_view NumericProfile(Precision precision) {
  return precision == Precision::kFp32 ? kFp32NumericProfile : kNumericProfile;
}
// Bytes of one decoder activation, KV or hidden-frontier element.
inline constexpr std::size_t ActivationBytes(Precision precision) {
  return precision == Precision::kFp32 ? 4 : 2;
}

struct DecoderConfig {
  // bf16 unless the runner (or a test) asks for fp32.
  Precision precision = Precision::kBf16;
  std::size_t hidden = 1280;
  std::size_t intermediate = 6848;  // dense layer 0
  std::size_t expert_intermediate = 896;
  std::size_t shared_intermediate = 1792;  // 2 shared experts as one MLP
  std::size_t layers = 12;
  std::size_t heads = 10;  // query heads == key/value heads
  std::size_t head_dim = 128;
  std::size_t vocabulary = kVocabulary;
  std::size_t experts = 64;
  std::size_t experts_per_token = 6;
  std::size_t first_dense_layers = 1;
  float epsilon = 1e-6F;
  std::string tensor_prefix = "model";
};

struct SamConfig {
  std::size_t width = 768, layers = 12, heads = 12, head_dim = 64, mlp = 3072;
  std::size_t patch = 16, grid = 128, native_grid = 64, window = 14;
  std::size_t padded_grid = 140, windows_per_side = 10;
  std::array<std::size_t, 4> global_blocks{2, 5, 8, 11};
  std::size_t neck = 256, down1 = 512, down2 = 1024;
  float epsilon = 1e-6F;
};

struct ClipConfig {
  std::size_t width = 1024, layers = 24, heads = 16, head_dim = 64, mlp = 4096;
  std::size_t native_grid = 16, grid = 32, tokens = 1025;
  float epsilon = 1e-5F;
};

}  // namespace unlimited_svg
