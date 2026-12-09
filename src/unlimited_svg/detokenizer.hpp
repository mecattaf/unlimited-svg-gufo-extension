#pragma once

#include <cstdint>
#include <filesystem>
#include <gufo/ext/text.hpp>
#include <span>
#include <string>
#include <vector>

#include "model_config.hpp"

namespace unlimited_svg {

// Decode-only token text (section 3.7). Pieces are raw bytes: no UTF-8
// replacement happens here; Gufo holds back incomplete sequences.
class Detokenizer {
public:
  // Reads <tokenizer_json>; throws std::runtime_error on any contract mismatch
  // of section 3.7.
  explicit Detokenizer(const std::filesystem::path& tokenizer_json);
  std::uint32_t VocabularySize() const noexcept;            // kVocabulary
  const std::vector<std::string>& Pieces() const noexcept;  // raw bytes per id
  std::string Decode(std::span<const gufo::ext::TextRunnerToken> ids)
      const;  // throws on id >= size
  bool IsStop(gufo::ext::TextRunnerToken id) const noexcept;  // id == kEosToken

private:
  std::vector<std::string> pieces_;
};

}  // namespace unlimited_svg
