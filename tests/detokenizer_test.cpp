// The detokenizer against fixtures from Hugging Face tokenizers (plan 3.7).
//
//   unlimited_svg_detokenizer_test --from-env GUFO_UNLIMITED_SVG_MODEL CASES.json
//
// The variable names the model directory, whose tokenizer.json is read. Exits
// 77 (skipped) when the variable is unset or empty, 0 on success, 1 on
// failure. CASES.json is tests/fixtures/detokenizer_cases.json, written by
// tools/reference/fixtures_text.py and cross-checked there against
// tokenizers 0.20.3.
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <gufo/ext/crypto.hpp>
#include <gufo/ext/json.hpp>
#include <iostream>
#include <iterator>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "unlimited_svg/detokenizer.hpp"

namespace {
namespace j = gufo::json;
namespace fs = std::filesystem;
using Token = gufo::ext::TextRunnerToken;

constexpr int kSkip = 77;

void Require(bool condition, const std::string& message) {
  if (!condition)
    throw std::runtime_error(message);
}

std::string ReadFile(const fs::path& path) {
  std::ifstream input(path, std::ios::binary);
  if (!input)
    throw std::runtime_error("cannot open " + path.string());
  return {std::istreambuf_iterator<char>(input), {}};
}

void WriteFile(const fs::path& path, const std::string& text) {
  std::ofstream output(path, std::ios::binary | std::ios::trunc);
  output << text;
  if (!output)
    throw std::runtime_error("cannot write " + path.string());
}

std::string FromHex(const std::string& hex) {
  Require(hex.size() % 2 == 0, "odd hex length in the fixture");
  const auto nibble = [](char c) -> int {
    if (c >= '0' && c <= '9')
      return c - '0';
    if (c >= 'a' && c <= 'f')
      return c - 'a' + 10;
    throw std::runtime_error("bad hex digit in the fixture");
  };
  std::string bytes;
  for (std::size_t i = 0; i < hex.size(); i += 2)
    bytes.push_back(static_cast<char>(nibble(hex[i]) * 16 + nibble(hex[i + 1])));
  return bytes;
}

std::string Hex(std::string_view bytes) {
  constexpr std::string_view kDigits = "0123456789abcdef";
  std::string text;
  for (const char c : bytes) {
    const auto byte = static_cast<unsigned char>(c);
    text += kDigits[byte >> 4U];
    text += kDigits[byte & 15U];
  }
  return text;
}

std::string AllPiecesSha256(const unlimited_svg::Detokenizer& detokenizer) {
  gufo::crypto::Sha256Hasher hasher;
  for (const auto& piece : detokenizer.Pieces()) {
    const auto size = static_cast<std::uint32_t>(piece.size());
    const std::array<std::uint8_t, 4> length{
        static_cast<std::uint8_t>(size & 255U),
        static_cast<std::uint8_t>((size >> 8U) & 255U),
        static_cast<std::uint8_t>((size >> 16U) & 255U),
        static_cast<std::uint8_t>((size >> 24U) & 255U)};
    hasher.Update(length);
    hasher.Update(std::span(
        reinterpret_cast<const std::uint8_t*>(piece.data()), piece.size()));
  }
  return hasher.FinishHex();
}

std::size_t CheckCases(const unlimited_svg::Detokenizer& detokenizer,
                       const j::Value& fixture) {
  const auto* cases = fixture.find("cases");
  Require(cases && cases->is_array() && !cases->empty(),
          "the fixture has no cases");
  std::size_t checked = 0;
  for (const auto& entry : cases->items()) {
    const auto name = entry.member_str("name");
    const auto* ids_value = entry.find("ids");
    Require(ids_value && ids_value->is_array(), name + ": no ids");
    std::vector<Token> ids;
    for (const auto& id : ids_value->items())
      ids.push_back(static_cast<Token>(id.as_size()));
    const auto expected = FromHex(entry.member_str("hex"));
    const auto decoded = detokenizer.Decode(ids);
    Require(decoded == expected, name + ": decoded " + Hex(decoded) +
                                     ", expected " + Hex(expected));
    ++checked;
  }
  return checked;
}

// The contract checks of 3.7 on edited copies of the real tokenizer.json.
std::size_t CheckContract(const fs::path& tokenizer) {
  const auto original = j::parse(ReadFile(tokenizer));
  const auto directory =
      fs::temp_directory_path() /
      ("unlimited-svg-detokenizer-" +
       std::to_string(
           std::chrono::steady_clock::now().time_since_epoch().count()));
  fs::create_directory(directory);
  std::size_t checked = 0;
  const auto refused = [&](const j::Value& changed, const std::string& fragment,
                           const std::string& label) {
    const auto path = directory / "tokenizer.json";
    WriteFile(path, changed.dump());
    try {
      unlimited_svg::Detokenizer detokenizer(path);
    } catch (const std::runtime_error& error) {
      const std::string what = error.what();
      Require(what.find(fragment) != std::string::npos,
              label + ": message does not name \"" + fragment + "\": " + what);
      ++checked;
      return;
    }
    throw std::runtime_error(label + ": accepted");
  };
  try {
    {
      auto changed = original;
      changed["decoder"]["type"] = "Metaspace";
      refused(changed, "decoder.type", "a Metaspace decoder");
    }
    {
      auto changed = original;
      changed["model"]["type"] = "Unigram";
      refused(changed, "model.type", "a Unigram model");
    }
    {
      // id 128815 renamed: the image token is no longer "<image>".
      auto changed = original;
      auto added = j::Value::array();
      for (auto entry : original.find("added_tokens")->items()) {
        if (entry.member_size("id") == 128815)
          entry["content"] = "<img>";
        added.push_back(std::move(entry));
      }
      changed["added_tokens"] = std::move(added);
      refused(changed, "id 128815", "a renamed image token");
    }
    {
      // An added token past the vocabulary.
      auto changed = original;
      auto added = j::Value::array();
      for (const auto& entry : original.find("added_tokens")->items())
        added.push_back(entry);
      auto extra = j::Value::object();
      extra["id"] = 129280;
      extra["content"] = "<extra>";
      added.push_back(std::move(extra));
      changed["added_tokens"] = std::move(added);
      refused(changed, "invalid id", "an added id past the vocabulary");
    }
    {
      // The vocabulary one entry short.
      auto changed = original;
      auto vocabulary = j::Value::object();
      const auto& members = original.find("model")->find("vocab")->members();
      for (std::size_t i = 1; i < members.size(); ++i)
        vocabulary.append_member(members[i].first, members[i].second);
      changed["model"]["vocab"] = std::move(vocabulary);
      refused(changed, "model.vocab", "a short vocabulary");
    }
    bool missing_refused = false;
    try {
      unlimited_svg::Detokenizer detokenizer(directory / "absent.json");
    } catch (const std::runtime_error&) {
      missing_refused = true;
    }
    Require(missing_refused, "a missing tokenizer.json was accepted");
    ++checked;
  } catch (...) {
    std::error_code ignored;
    fs::remove_all(directory, ignored);
    throw;
  }
  std::error_code ignored;
  fs::remove_all(directory, ignored);
  return checked;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 4 || std::string_view(argv[1]) != "--from-env")
      throw std::invalid_argument(
          "usage: unlimited_svg_detokenizer_test --from-env VARIABLE "
          "CASES.json");
    const char* model = std::getenv(argv[2]);
    if (!model || !*model) {
      std::cout << "skipped: " << argv[2]
                << " is not set; it names the model directory whose "
                   "tokenizer.json this test reads\n";
      return kSkip;
    }
    const auto fixture = j::parse(ReadFile(argv[3]));
    const fs::path tokenizer = fs::path(model) / "tokenizer.json";
    const auto sha256 = gufo::crypto::Sha256FileHex(tokenizer);
    Require(sha256 == fixture.member_str("tokenizer_sha256"),
            tokenizer.string() + " has SHA-256 " + sha256 +
                ", but the fixture was made from " +
                fixture.member_str("tokenizer_sha256"));

    const unlimited_svg::Detokenizer detokenizer(tokenizer);
    Require(detokenizer.VocabularySize() == 129280 &&
                detokenizer.VocabularySize() ==
                    fixture.member_size("vocabulary") &&
                detokenizer.Pieces().size() == 129280,
            "vocabulary size is not 129280");
    const auto digest = AllPiecesSha256(detokenizer);
    Require(digest == fixture.member_str("all_pieces_sha256"),
            "all-pieces digest " + digest + " differs from the fixture's " +
                fixture.member_str("all_pieces_sha256"));
    const auto cases = CheckCases(detokenizer, fixture);

    Require(detokenizer.IsStop(1) && !detokenizer.IsStop(0) &&
                !detokenizer.IsStop(127986) && !detokenizer.IsStop(128815),
            "only id 1 stops generation");
    Require(detokenizer.Decode(std::span<const Token>{}).empty(),
            "an empty sequence decodes to text");
    for (const Token id : {Token{129280}, Token{0xffffffffU}}) {
      bool refused = false;
      try {
        const std::array<Token, 2> ids{127993, id};
        (void)detokenizer.Decode(ids);
      } catch (const std::invalid_argument&) {
        refused = true;
      }
      Require(refused, "id " + std::to_string(id) + " was decoded");
    }
    const auto contract = CheckContract(tokenizer);
    std::cout << "{\"status\":\"pass\",\"cases\":" << cases
              << ",\"all_pieces_sha256\":\"" << digest
              << "\",\"contract_checks\":" << contract << "}\n";
    return 0;
  } catch (const std::exception& failure) {
    std::cerr << failure.what() << '\n';
    return 1;
  }
}
