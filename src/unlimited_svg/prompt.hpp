#pragma once

#include <cstddef>
#include <gufo/ext/text.hpp>
#include <vector>

#include "model_config.hpp"

namespace unlimited_svg {

// [kBosToken] + kImageRows * [kImageToken] + [kSvgToken, kColonToken].
std::vector<gufo::ext::TextRunnerToken> FixedPromptTokens();

// Accepts exactly one message, role user, whose `images` has exactly one entry
// and whose `content`, after trimming ASCII whitespace, is "", "SVG:",
// "<image>SVG:" or "<image> SVG:"; request.tools must be empty. Returns that
// image (its `bytes` are the encoded file, already extracted from the request
// by the host). Otherwise throws std::invalid_argument whose message starts
// with "unlimited-svg: " and states the rule that failed.
const gufo::ext::ChatMessage::ImagePart& RequireSingleImage(
    const gufo::ext::ChatRequest& request);

// Prompt position of image grid cell (row, column): row in 0..kGrid-1,
// column in 0..kGrid, where column kGrid is that row's image_newline.
constexpr std::size_t ImagePosition(std::size_t row,
                                    std::size_t column) noexcept {
  return kImageSpanBegin + row * (kGrid + 1) +
         column;  // column == kGrid is the newline
}
inline constexpr std::size_t kSeparatorPosition = kImageSpanEnd - 1;  // 1057

}  // namespace unlimited_svg
