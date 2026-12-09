// The output canvas (plan section 12, A2) against the Python twin's fixture.
//
//   unlimited_svg_svg_canvas_test CASES.json
//
// CASES.json is tests/fixtures/svg_canvas_cases.json, written by
// tools/reference/svg_canvas.py. Every streaming case is fed whole, byte by
// byte and in the fixture's uneven chunk patterns; the published bytes,
// Held() and PassingThrough() must equal the fixture each time, and while the
// root tag is undecided nothing may be published and Held() must be exactly
// the bytes fed so far. Needs no model directory. Exits 0 on success, 1 on
// failure.
#include "unlimited_svg/svg_canvas.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <gufo/ext/json.hpp>
#include <iostream>
#include <iterator>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {
namespace j = gufo::json;
namespace us = unlimited_svg;

void Require(bool condition, const std::string& message) {
  if (!condition)
    throw std::runtime_error(message);
}

std::string ReadFile(const std::string& path) {
  std::ifstream input(path, std::ios::binary);
  if (!input)
    throw std::runtime_error("cannot open " + path);
  return {std::istreambuf_iterator<char>(input), {}};
}

// Keys are string literals: a std::string key would be a temporary bound
// into a returned reference (GCC's -Wdangling-reference).
const j::Value& Member(const j::Value& value, const char* key) {
  const auto* member = value.find(key);
  Require(member != nullptr, std::string("the fixture has no \"") + key + '"');
  return *member;
}

const std::vector<j::Value>& Array(const j::Value& value, const char* key) {
  const auto& member = Member(value, key);
  Require(member.is_array() && !member.empty(),
          std::string("\"") + key + "\" is not a non-empty array");
  return member.items();
}

std::string String(const j::Value& value, const char* key) {
  const auto& member = Member(value, key);
  Require(member.is_string(), std::string("\"") + key + "\" is not a string");
  return member.str();
}

std::uint32_t Uint32(const j::Value& value, const char* key) {
  const auto& member = Member(value, key);
  constexpr auto kNone = std::numeric_limits<std::size_t>::max();
  const auto number = member.as_size(kNone);
  Require(member.is_number() && number != kNone &&
              number <= std::numeric_limits<std::uint32_t>::max(),
          std::string("\"") + key + "\" is not a 32-bit unsigned integer");
  return static_cast<std::uint32_t>(number);
}

us::CanvasBox ReadBox(const j::Value& value) {
  return {Uint32(value, "source_width"),  Uint32(value, "source_height"),
          Uint32(value, "content_x"),     Uint32(value, "content_y"),
          Uint32(value, "content_width"), Uint32(value, "content_height")};
}

std::string Quoted(std::string_view bytes) {
  std::string text = "\"";
  for (const char c : bytes) {
    const auto byte = static_cast<unsigned char>(c);
    if (byte >= 0x20 && byte < 0x7f && c != '"' && c != '\\') {
      text += c;
    } else {
      constexpr std::string_view kDigits = "0123456789abcdef";
      text += "\\x";
      text += kDigits[byte >> 4U];
      text += kDigits[byte & 15U];
    }
  }
  if (text.size() > 400)
    text = text.substr(0, 400) + "...";
  return text + '"';
}

std::size_t CheckParseMode(const j::Value& fixture) {
  const auto message = String(fixture, "mode_error");
  std::size_t checked = 0;
  for (const auto& entry : Array(fixture, "parse_mode")) {
    const auto value = String(entry, "value");
    const auto& mode = Member(entry, "mode");
    if (mode.is_null()) {
      bool refused = false;
      try {
        (void)us::ParseCanvasMode(value);
      } catch (const std::invalid_argument& error) {
        Require(error.what() == message,
                "ParseCanvasMode(" + Quoted(value) + ") says " + error.what());
        refused = true;
      }
      Require(refused, "ParseCanvasMode accepted " + Quoted(value));
    } else {
      const auto expected = mode.str() == "source" ? us::CanvasMode::kSource
                                                   : us::CanvasMode::kModel;
      Require(us::ParseCanvasMode(value) == expected,
              "ParseCanvasMode(" + Quoted(value) + ") is wrong");
    }
    ++checked;
  }
  return checked;
}

std::size_t CheckFormatHalf(const j::Value& fixture) {
  std::size_t checked = 0;
  for (const auto& entry : Array(fixture, "format_half")) {
    const auto pixels = Uint32(entry, "pixels");
    const auto expected = String(entry, "text");
    const auto text = us::FormatHalf(pixels);
    Require(text == expected, "FormatHalf(" + std::to_string(pixels) + ") is " +
                                  text + ", expected " + expected);
    ++checked;
  }
  return checked;
}

std::size_t CheckBoxErrors(const j::Value& fixture) {
  std::size_t checked = 0;
  for (const auto& entry : Array(fixture, "box_errors")) {
    const auto name = String(entry, "name");
    const auto box = ReadBox(Member(entry, "box"));
    bool rewrite_refused = false, canvas_refused = false;
    try {
      (void)us::RewriteRootTag("<svg viewBox=\"0 0 1024 1024\">", box);
    } catch (const std::invalid_argument& error) {
      rewrite_refused =
          std::string_view(error.what()).starts_with("unlimited-svg: ");
    }
    try {
      us::SvgCanvas canvas(us::CanvasMode::kSource, box);
    } catch (const std::invalid_argument& error) {
      canvas_refused =
          std::string_view(error.what()).starts_with("unlimited-svg: ");
    }
    Require(rewrite_refused && canvas_refused,
            name + ": the box was accepted or refused without the prefix");
    // The model canvas ignores the box.
    us::SvgCanvas model(us::CanvasMode::kModel, box);
    Require(model.PassingThrough() && model.Feed("<svg>") == "<svg>",
            name + ": the model canvas did not pass through");
    ++checked;
  }
  return checked;
}

std::size_t CheckRootTags(const j::Value& fixture,
                          const std::map<std::string, us::CanvasBox>& boxes) {
  std::size_t checked = 0;
  for (const auto& entry : Array(fixture, "root_tags")) {
    const auto name = String(entry, "name");
    const auto tag = String(entry, "tag");
    const auto& box = boxes.at(String(entry, "box"));
    const auto& expected = Member(entry, "result");
    const auto result = us::RewriteRootTag(tag, box);
    if (expected.is_null()) {
      Require(!result.has_value(),
              name + ": rewrote " + Quoted(tag) + " to " + Quoted(*result));
    } else {
      Require(result.has_value() && *result == expected.str(),
              name + ": " + Quoted(tag) + " gave " +
                  (result ? Quoted(*result) : std::string("nullopt")) +
                  ", expected " + Quoted(expected.str()));
    }
    ++checked;
  }
  return checked;
}

struct Outcome {
  std::string published;
  std::string held;
  bool passing{};
};

Outcome Run(const std::string& mode, const us::CanvasBox& box,
            const std::vector<std::string_view>& pieces,
            const std::string& label) {
  us::SvgCanvas canvas;
  if (mode == "source")
    canvas = us::SvgCanvas(us::CanvasMode::kSource, box);
  else if (mode == "model")
    canvas = us::SvgCanvas(us::CanvasMode::kModel, box);
  else
    Require(mode == "default", label + ": unknown mode " + mode);
  Outcome outcome;
  std::string fed;
  for (const auto piece : pieces) {
    fed.append(piece);
    outcome.published += canvas.Feed(piece);
    if (canvas.PassingThrough()) {
      Require(canvas.Held().empty(), label + ": holds bytes while passing");
    } else {
      Require(outcome.published.empty() && canvas.Held() == fed,
              label + ": published or lost bytes while undecided");
    }
  }
  outcome.held = std::string(canvas.Held());
  outcome.passing = canvas.PassingThrough();
  return outcome;
}

std::size_t CheckStreaming(const j::Value& fixture,
                           const std::map<std::string, us::CanvasBox>& boxes) {
  std::vector<std::vector<std::size_t>> patterns;
  for (const auto& pattern : Array(fixture, "chunk_patterns")) {
    Require(pattern.is_array() && !pattern.empty(), "bad chunk pattern");
    auto& sizes = patterns.emplace_back();
    for (const auto& size : pattern.items()) {
      Require(size.as_size() > 0, "bad chunk size");
      sizes.push_back(size.as_size());
    }
  }
  Require(
      Member(fixture, "max_root_tag_bytes").as_size() == us::kMaxRootTagBytes,
      "the fixture was written for another root tag limit");

  std::size_t checked = 0;
  for (const auto& entry : Array(fixture, "cases")) {
    const auto name = String(entry, "name");
    const auto mode = String(entry, "mode");
    const auto& box = boxes.at(String(entry, "box"));
    const auto input = String(entry, "input");
    const Outcome expected{String(entry, "output"), String(entry, "held"),
                           Member(entry, "passing").as_bool()};
    const std::string_view text = input;

    std::vector<std::pair<std::string, std::vector<std::string_view>>> feedings;
    feedings.push_back({"whole", {text}});
    auto& bytes =
        feedings.emplace_back("bytes", std::vector<std::string_view>{}).second;
    for (std::size_t i = 0; i < text.size(); ++i)
      bytes.push_back(text.substr(i, 1));
    for (std::size_t p = 0; p < patterns.size(); ++p) {
      auto& chunks = feedings
                         .emplace_back("chunks" + std::to_string(p),
                                       std::vector<std::string_view>{})
                         .second;
      for (std::size_t pos = 0, i = 0; pos < text.size(); ++i) {
        const auto size = patterns[p][i % patterns[p].size()];
        chunks.push_back(text.substr(pos, size));
        pos += std::min(size, text.size() - pos);
      }
    }
    for (const auto& [feeding, pieces] : feedings) {
      const auto label = name + " (" + feeding + ")";
      const auto outcome = Run(mode, box, pieces, label);
      Require(outcome.published == expected.published,
              label + ": published " + Quoted(outcome.published) +
                  ", expected " + Quoted(expected.published));
      Require(outcome.held == expected.held,
              label + ": held " + Quoted(outcome.held) + ", expected " +
                  Quoted(expected.held));
      Require(outcome.passing == expected.passing,
              label + ": PassingThrough() is wrong");
      ++checked;
    }
  }
  return checked;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    Require(argc == 2, "usage: unlimited_svg_svg_canvas_test CASES.json");
    const auto fixture = j::parse(ReadFile(argv[1]));
    std::map<std::string, us::CanvasBox> boxes;
    for (const auto& [name, value] : Member(fixture, "boxes").members())
      boxes.emplace(name, ReadBox(value));
    Require(!boxes.empty(), "the fixture has no boxes");

    us::SvgCanvas fresh;
    Require(fresh.PassingThrough() && fresh.Held().empty() &&
                fresh.Feed("<svg") == "<svg",
            "a default-constructed canvas must pass text through");

    const auto modes = CheckParseMode(fixture);
    const auto halves = CheckFormatHalf(fixture);
    const auto box_errors = CheckBoxErrors(fixture);
    const auto tags = CheckRootTags(fixture, boxes);
    const auto runs = CheckStreaming(fixture, boxes);
    std::cout << "svg canvas: " << modes << " mode values, " << halves
              << " halves, " << box_errors << " refused boxes, " << tags
              << " root tags, " << runs << " streaming runs pass\n";
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
  return 0;
}
