// Stub written by the scaffold; package P2 replaces it.
#include "prompt.hpp"

#include <stdexcept>

namespace unlimited_svg {

std::vector<gufo::ext::TextRunnerToken> FixedPromptTokens() {
  throw std::logic_error("unlimited-svg: not implemented");
}
const gufo::ext::ChatMessage::ImagePart& RequireSingleImage(
    const gufo::ext::ChatRequest&) {
  throw std::logic_error("unlimited-svg: not implemented");
}

}  // namespace unlimited_svg
