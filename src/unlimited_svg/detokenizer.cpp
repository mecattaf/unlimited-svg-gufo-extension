// Decode-only token text (plan section 3.7). The JSON reading follows the
// decode-only style of the cohere_transcribe extension's src/text.cpp; no
// code is copied. The piece rule restates Hugging Face tokenizers' ByteLevel
// decoder (decode_chain) and Tokenizer::decode (added token first, then the
// model vocabulary), reimplemented here.
#include "detokenizer.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <gufo/ext/json.hpp>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace unlimited_svg {
namespace {

namespace json = gufo::json;

constexpr std::size_t kBaseVocabulary = 128000;
constexpr std::uint32_t kHighestAddedId = 128826;
// tokenizer.json is 10,350,376 bytes.
constexpr std::size_t kMaxTokenizerBytes = std::size_t{64} << 20U;

// GPT-2's ByteLevel alphabet: byte b is the code point b when printable
// ([0x21,0x7E], [0xA1,0xAC], [0xAE,0xFF]) and 0x100 + n otherwise, n counting
// the remapped bytes in increasing order. The largest code point is 0x143.
constexpr std::size_t kAlphabetEnd = 0x144;

std::array<int, kAlphabetEnd> ByteLevelInverse() {
  std::array<int, kAlphabetEnd> inverse{};
  inverse.fill(-1);
  std::size_t remapped = 0;
  for (std::size_t byte = 0; byte < 256; ++byte) {
    const bool printable = (byte >= 0x21 && byte <= 0x7e) ||
                           (byte >= 0xa1 && byte <= 0xac) ||
                           (byte >= 0xae && byte <= 0xff);
    const std::size_t code_point = printable ? byte : 0x100 + remapped++;
    inverse.at(code_point) = static_cast<int>(byte);
  }
  return inverse;
}

// Strict UTF-8: no overlong forms, surrogates or code points past U+10FFFF.
// Returns nothing when `text` is not valid UTF-8.
std::optional<std::u32string> DecodeUtf8(std::string_view text) {
  std::u32string result;
  result.reserve(text.size());
  for (std::size_t i = 0; i < text.size();) {
    const auto lead = static_cast<unsigned char>(text[i]);
    std::size_t length = 0;
    char32_t value = 0;
    if (lead < 0x80) {
      length = 1;
      value = lead;
    } else if (lead >= 0xc2 && lead < 0xe0) {
      length = 2;
      value = lead & 0x1fU;
    } else if (lead >= 0xe0 && lead < 0xf0) {
      length = 3;
      value = lead & 0x0fU;
    } else if (lead >= 0xf0 && lead < 0xf5) {
      length = 4;
      value = lead & 0x07U;
    } else {
      return std::nullopt;
    }
    if (text.size() - i < length)
      return std::nullopt;
    for (std::size_t k = 1; k < length; ++k) {
      const auto next = static_cast<unsigned char>(text[i + k]);
      // The second byte also excludes overlong forms, surrogates and values
      // past U+10FFFF.
      unsigned low = 0x80, high = 0xbf;
      if (k == 1) {
        if (lead == 0xe0)
          low = 0xa0;
        else if (lead == 0xed)
          high = 0x9f;
        else if (lead == 0xf0)
          low = 0x90;
        else if (lead == 0xf4)
          high = 0x8f;
      }
      if (next < low || next > high)
        return std::nullopt;
      value = (value << 6U) | (next & 0x3fU);
    }
    result.push_back(value);
    i += length;
  }
  return result;
}

std::string ReadFile(const std::filesystem::path& path) {
  std::ifstream input(path, std::ios::binary);
  if (!input)
    throw std::runtime_error("unlimited-svg: cannot open " + path.string());
  std::string text;
  std::array<char, 65536> block{};
  while (input.read(block.data(), block.size()) || input.gcount() > 0) {
    const auto count = static_cast<std::size_t>(input.gcount());
    if (text.size() + count > kMaxTokenizerBytes)
      throw std::runtime_error("unlimited-svg: oversized tokenizer " +
                               path.string());
    text.append(block.data(), count);
  }
  if (input.bad())
    throw std::runtime_error("unlimited-svg: cannot read " + path.string());
  return text;
}

[[noreturn]] void Contract(const std::string& what) {
  throw std::runtime_error("unlimited-svg: tokenizer.json: " + what);
}

const json::Value& Member(const json::Value& object, const char* name,
                          const char* path) {
  const auto* found = object.find(name);
  if (!found)
    Contract(std::string(path) + " is missing");
  return *found;
}

// A token id from JSON: an integer below the vocabulary size.
std::uint32_t TokenId(const json::Value& value, const std::string& where) {
  constexpr auto kInvalid = std::numeric_limits<std::size_t>::max();
  const auto id = value.as_size(kInvalid);
  if (!value.is_number() || id >= kVocabulary)
    Contract(where + " has an invalid id " + value.dump());
  return static_cast<std::uint32_t>(id);
}

}  // namespace

Detokenizer::Detokenizer(const std::filesystem::path& tokenizer_json) {
  const json::Value root = [&] {
    const auto text = ReadFile(tokenizer_json);
    try {
      return json::parse(text);
    } catch (const std::runtime_error& error) {
      throw std::runtime_error("unlimited-svg: " + tokenizer_json.string() +
                               " is not valid JSON: " + error.what());
    }
  }();
  if (!root.is_object())
    Contract("the document is not an object");
  const auto& model = Member(root, "model", "model");
  if (model.member_str("type") != "BPE")
    Contract("model.type is not \"BPE\"");
  const auto& decoder = Member(root, "decoder", "decoder");
  if (decoder.member_str("type") != "ByteLevel")
    Contract("decoder.type is not \"ByteLevel\"");

  // The token string of every id: an added token's content when the id has
  // one, otherwise the vocabulary entry (Hugging Face Tokenizer::decode).
  std::vector<std::optional<std::string>> strings(kVocabulary);
  const auto& vocabulary = Member(model, "vocab", "model.vocab");
  if (!vocabulary.is_object() || vocabulary.size() != kBaseVocabulary)
    Contract("model.vocab does not hold " + std::to_string(kBaseVocabulary) +
             " entries");
  for (const auto& [token, value] : vocabulary.members()) {
    const auto id = TokenId(value, "model.vocab entry \"" + token + "\"");
    if (strings[id])
      Contract("model.vocab gives id " + std::to_string(id) + " twice");
    strings[id] = token;
  }
  const auto& added = Member(root, "added_tokens", "added_tokens");
  if (!added.is_array())
    Contract("added_tokens is not an array");
  std::vector<bool> has_added(kVocabulary, false);
  std::uint32_t highest = 0;
  for (const auto& entry : added.items()) {
    const auto* id_value = entry.find("id");
    const auto* content = entry.find("content");
    if (!id_value || !content || !content->is_string())
      Contract("an added token has no id or content");
    const auto id = TokenId(*id_value, "an added token");
    if (has_added[id])
      Contract("added_tokens gives id " + std::to_string(id) + " twice");
    has_added[id] = true;
    strings[id] = content->str();
    highest = std::max(highest, id);
  }
  if (highest != kHighestAddedId)
    Contract("the highest added token id is " + std::to_string(highest) +
             ", expected " + std::to_string(kHighestAddedId));

  const std::array<std::pair<std::uint32_t, std::string_view>, 6> kKnown{{
      {kBosToken, "<\xEF\xBD\x9C" "begin\xE2\x96\x81of\xE2\x96\x81sentence\xEF\xBD\x9C>"},
      {kEosToken, "<\xEF\xBD\x9C" "end\xE2\x96\x81of\xE2\x96\x81sentence\xEF\xBD\x9C>"},
      {kImageToken, "<image>"},
      {kSvgToken, "\xC4\xA0SVG"},  // "ĠSVG"
      {kColonToken, ":"},
      {127993, "<svg"},
  }};
  for (const auto& [id, expected] : kKnown)
    if (!strings[id] || *strings[id] != expected)
      Contract("id " + std::to_string(id) + " is not \"" +
               std::string(expected) + "\"");

  // Piece rule (ByteLevel decode_chain, every token alike): when every code
  // point of the token string is in the ByteLevel alphabet, the piece is the
  // mapped bytes; otherwise it is the string's own UTF-8 bytes. Ids without a
  // token decode to nothing.
  const auto inverse = ByteLevelInverse();
  pieces_.resize(kVocabulary);
  for (std::size_t id = 0; id < kVocabulary; ++id) {
    if (!strings[id])
      continue;
    const auto& text = *strings[id];
    const auto code_points = DecodeUtf8(text);
    if (!code_points)
      Contract("token " + std::to_string(id) + " is not valid UTF-8");
    std::string bytes;
    bytes.reserve(code_points->size());
    bool byte_level = true;
    for (const char32_t c : *code_points) {
      if (c >= kAlphabetEnd || inverse[c] < 0) {
        byte_level = false;
        break;
      }
      bytes.push_back(static_cast<char>(static_cast<unsigned char>(inverse[c])));
    }
    pieces_[id] = byte_level ? std::move(bytes) : text;
  }
}

std::uint32_t Detokenizer::VocabularySize() const noexcept {
  return static_cast<std::uint32_t>(pieces_.size());
}

const std::vector<std::string>& Detokenizer::Pieces() const noexcept {
  return pieces_;
}

std::string Detokenizer::Decode(
    std::span<const gufo::ext::TextRunnerToken> ids) const {
  std::size_t size = 0;
  for (const auto id : ids) {
    if (id >= pieces_.size())
      throw std::invalid_argument("unlimited-svg: token id " +
                                  std::to_string(id) +
                                  " is outside the vocabulary of " +
                                  std::to_string(pieces_.size()));
    size += pieces_[id].size();
  }
  std::string text;
  text.reserve(size);
  for (const auto id : ids)
    text += pieces_[id];
  return text;
}

bool Detokenizer::IsStop(gufo::ext::TextRunnerToken id) const noexcept {
  return id == kEosToken;
}

}  // namespace unlimited_svg
