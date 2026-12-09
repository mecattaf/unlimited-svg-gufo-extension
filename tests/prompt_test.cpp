// The fixed prompt, the image positions and the request rules (plan D4, 5.8).
//
//   unlimited_svg_prompt_test
//
// Needs no files. Returns 0 on success, 1 on failure.
#include <cstdint>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "unlimited_svg/prompt.hpp"

namespace {
namespace ext = gufo::ext;
using unlimited_svg::ImagePosition;

void Require(bool condition, const std::string& message) {
  if (!condition)
    throw std::runtime_error(message);
}

constexpr const char* kOneMessage =
    "unlimited-svg: send exactly one user message with one image";
constexpr const char* kOnlyPrompt =
    "unlimited-svg: the only supported prompt is \"<image> SVG:\"; leave the "
    "text empty or send that";
constexpr const char* kNoTools = "unlimited-svg: tools are not supported";

std::string ImageCount(std::size_t n) {
  return "unlimited-svg: exactly one image is required, got " +
         std::to_string(n);
}

ext::ChatMessage::ImagePart Image(std::uint8_t first_byte,
                                  std::size_t offset = 0) {
  ext::ChatMessage::ImagePart part;
  part.offset = offset;
  part.bytes = std::make_shared<const std::vector<std::uint8_t>>(
      std::vector<std::uint8_t>{first_byte, 0x50, 0x4e, 0x47});
  return part;
}

ext::ChatMessage User(std::string text, std::size_t images = 1) {
  ext::ChatMessage message(ext::ChatRole::kUser, std::move(text));
  for (std::size_t i = 0; i < images; ++i)
    message.images.push_back(Image(static_cast<std::uint8_t>(0x89 + i)));
  return message;
}

ext::ChatRequest Request(std::vector<ext::ChatMessage> messages) {
  return ext::ChatRequest(std::move(messages));
}

void Accepts(const ext::ChatRequest& request, const std::string& label) {
  const auto* expected = request.messages.front().images.front().bytes.get();
  const auto& image = unlimited_svg::RequireSingleImage(request);
  Require(image.bytes.get() == expected,
          label + ": did not return the request's image");
}

void Rejects(const ext::ChatRequest& request, const std::string& message,
             const std::string& label) {
  try {
    (void)unlimited_svg::RequireSingleImage(request);
  } catch (const std::invalid_argument& error) {
    Require(error.what() == message,
            label + ": wrong message: " + std::string(error.what()));
    return;
  }
  throw std::runtime_error(label + ": accepted");
}

void CheckTokens() {
  const auto tokens = unlimited_svg::FixedPromptTokens();
  Require(tokens.size() == 1060 && tokens.size() == unlimited_svg::kPromptTokens,
          "the prompt is not 1060 tokens");
  Require(tokens.front() == 0, "the prompt does not start with BOS (0)");
  for (std::size_t i = 1; i <= 1057; ++i)
    Require(tokens[i] == 128815,
            "position " + std::to_string(i) + " is not <image> (128815)");
  Require(tokens[1058] == 125430 && tokens[1059] == 28,
          "the prompt does not end with \" SVG\" (125430) and \":\" (28)");
  Require(unlimited_svg::FixedPromptTokens() == tokens,
          "the prompt is not deterministic");
}

void CheckPositions() {
  static_assert(ImagePosition(0, 0) == 1);
  static_assert(ImagePosition(0, 32) == 33);
  static_assert(ImagePosition(31, 32) == 1056);
  static_assert(unlimited_svg::kSeparatorPosition == 1057);
  Require(ImagePosition(0, 0) == 1 && ImagePosition(0, 31) == 32 &&
              ImagePosition(0, 32) == 33 && ImagePosition(1, 0) == 34 &&
              ImagePosition(31, 31) == 1055 && ImagePosition(31, 32) == 1056,
          "image positions changed");
  Require(unlimited_svg::kSeparatorPosition == 1057 &&
              unlimited_svg::kImageSpanEnd == 1058,
          "separator position changed");
  // Every image row lies strictly between BOS and " SVG".
  const auto tokens = unlimited_svg::FixedPromptTokens();
  for (std::size_t row = 0; row < 32; ++row)
    for (std::size_t column = 0; column <= 32; ++column)
      Require(tokens.at(ImagePosition(row, column)) == 128815,
              "an image position does not hold <image>");
  Require(tokens.at(unlimited_svg::kSeparatorPosition) == 128815,
          "the separator position does not hold <image>");
}

std::size_t CheckRequests() {
  std::size_t checks = 0;
  for (const char* text :
       {"", " SVG: ", "SVG:", "<image> SVG:", "<image>SVG:",
        "\n<image> SVG:\n", "\t\r\n <image> SVG: \t", "   "}) {
    Accepts(Request({User(text)}), std::string("text \"") + text + "\"");
    ++checks;
  }
  // The image's offset in the text does not matter.
  {
    auto message = User("<image> SVG:", 0);
    message.images.push_back(Image(0x89, 12));
    Accepts(Request({std::move(message)}), "image after the text");
    ++checks;
  }

  Rejects(Request({User("Describe this image")}), kOnlyPrompt, "other text");
  Rejects(Request({User("svg:")}), kOnlyPrompt, "lower-case prompt");
  Rejects(Request({User("<image>  SVG:")}), kOnlyPrompt, "two inner spaces");
  Rejects(Request({User("<image>\nSVG:")}), kOnlyPrompt, "inner newline");
  Rejects(Request({User("\xC2\xA0SVG:")}), kOnlyPrompt,
          "non-ASCII whitespace is not trimmed");
  Rejects(Request({User("SVG:", 2)}), ImageCount(2), "two images");
  Rejects(Request({User("SVG:", 0)}), ImageCount(0), "no image");
  Rejects(Request({User("", 1), User("", 1)}), ImageCount(2),
          "two images in two messages");
  Rejects(Request({}), ImageCount(0), "no messages");
  Rejects(Request({ext::ChatMessage(ext::ChatRole::kSystem, "Be brief."),
                   User("")}),
          kOneMessage, "a system message");
  Rejects(Request({User(""), ext::ChatMessage(ext::ChatRole::kAssistant,
                                              "<svg></svg>")}),
          kOneMessage, "an assistant message");
  Rejects(Request({ext::ChatMessage(ext::ChatRole::kUser, "first"), User("")}),
          kOneMessage, "two user messages");
  {
    auto message = User("");
    message.role = ext::ChatRole::kTool;
    Rejects(Request({std::move(message)}), kOneMessage, "a tool message");
  }
  {
    auto request = Request({User("")});
    ext::ChatTool tool;
    tool.name = "echo";
    request.tools.push_back(tool);
    Rejects(request, kNoTools, "tools present");
  }
  {
    auto message = User("");
    message.images.front().bytes.reset();
    Rejects(Request({std::move(message)}),
            "unlimited-svg: the image part has no data", "an empty image part");
  }
  checks += 15;
  return checks;
}

}  // namespace

int main() {
  try {
    CheckTokens();
    CheckPositions();
    const auto requests = CheckRequests();
    std::cout << "{\"status\":\"pass\",\"prompt_tokens\":1060,"
                 "\"request_checks\":"
              << requests << "}\n";
    return 0;
  } catch (const std::exception& failure) {
    std::cerr << failure.what() << '\n';
    return 1;
  }
}
