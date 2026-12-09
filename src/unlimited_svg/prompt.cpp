// The fixed prompt and the request rules of plan D4 and section 5.8.
#include "prompt.hpp"

#include <array>
#include <stdexcept>
#include <string>
#include <string_view>

namespace unlimited_svg {
namespace {

// The model was trained on one prompt; these are its spellings once the
// surrounding ASCII whitespace is trimmed. The host joins a message's text
// parts into `content` and records image parts only as offsets into it, so
// no placeholder text stands where an image was (Gufo v0.41.0,
// src/protocol/chat_request/src/content.rs).
constexpr std::array<std::string_view, 4> kAcceptedTexts{
    "", "SVG:", "<image>SVG:", kPromptText};

bool AsciiWhitespace(char c) {
  return c == ' ' || c == '\t' || c == '\r' || c == '\n';
}

std::string_view TrimAscii(std::string_view text) {
  while (!text.empty() && AsciiWhitespace(text.front()))
    text.remove_prefix(1);
  while (!text.empty() && AsciiWhitespace(text.back()))
    text.remove_suffix(1);
  return text;
}

}  // namespace

std::vector<gufo::ext::TextRunnerToken> FixedPromptTokens() {
  std::vector<gufo::ext::TextRunnerToken> tokens;
  tokens.reserve(kPromptTokens);
  tokens.push_back(kBosToken);
  tokens.insert(tokens.end(), kImageRows, kImageToken);
  tokens.push_back(kSvgToken);
  tokens.push_back(kColonToken);
  return tokens;
}

const gufo::ext::ChatMessage::ImagePart& RequireSingleImage(
    const gufo::ext::ChatRequest& request) {
  if (!request.tools.empty())
    throw std::invalid_argument("unlimited-svg: tools are not supported");
  // Images are counted over the whole request, so that a request with two
  // images gets the image rule even when they sit in two messages.
  std::size_t images = 0;
  for (const auto& message : request.messages)
    images += message.images.size();
  if (images != 1)
    throw std::invalid_argument(
        "unlimited-svg: exactly one image is required, got " +
        std::to_string(images));
  if (request.messages.size() != 1 ||
      request.messages.front().role != gufo::ext::ChatRole::kUser)
    throw std::invalid_argument(
        "unlimited-svg: send exactly one user message with one image");
  const auto& message = request.messages.front();
  const auto text = TrimAscii(message.content);
  bool accepted = false;
  for (const auto candidate : kAcceptedTexts)
    accepted = accepted || text == candidate;
  if (!accepted)
    throw std::invalid_argument(
        "unlimited-svg: the only supported prompt is \"<image> SVG:\"; leave "
        "the text empty or send that");
  const auto& image = message.images.front();
  if (!image.bytes || image.bytes->empty())
    throw std::invalid_argument("unlimited-svg: the image part has no data");
  return image;
}

}  // namespace unlimited_svg
