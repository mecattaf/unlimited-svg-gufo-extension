// Stub written by the scaffold; package P2 replaces it.
#include "detokenizer.hpp"

#include <exception>
#include <stdexcept>

namespace unlimited_svg {

Detokenizer::Detokenizer(const std::filesystem::path&) {
  throw std::logic_error("unlimited-svg: not implemented");
}
// noexcept stubs cannot throw; they stop the process instead.
std::uint32_t Detokenizer::VocabularySize() const noexcept { std::terminate(); }
const std::vector<std::string>& Detokenizer::Pieces() const noexcept {
  std::terminate();
}
std::string Detokenizer::Decode(
    std::span<const gufo::ext::TextRunnerToken>) const {
  throw std::logic_error("unlimited-svg: not implemented");
}
bool Detokenizer::IsStop(gufo::ext::TextRunnerToken) const noexcept {
  std::terminate();
}

}  // namespace unlimited_svg
