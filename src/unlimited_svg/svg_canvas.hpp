#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

namespace unlimited_svg {

// Output canvas (plan section 12, A2). The network always draws on a
// 1024x1024 canvas, the padded kImageSide square at half scale. In kSource
// mode only the root <svg ...> tag is rewritten so that the drawing comes back
// in the source image's own frame; every byte after the tag is the model's.
// kModel returns the model's text unchanged. Host only: no Gufo or device
// code, no global state.
enum class CanvasMode { kSource, kModel };

// Copied from PreparedImage (section 5.6): the source size after orientation,
// and the resized image's box inside the padded square, in pixels of the
// kImageSide canvas.
struct CanvasBox {
  std::uint32_t source_width{}, source_height{};
  std::uint32_t content_x{}, content_y{}, content_width{}, content_height{};
};

// The root tag must end within this many bytes of the start of the text,
// leading whitespace included, or the text is published unchanged.
inline constexpr std::size_t kMaxRootTagBytes = 2048;

// "source" or "model". Any other value throws std::invalid_argument
// ("unlimited-svg: --svg-canvas must be source or model").
CanvasMode ParseCanvasMode(std::string_view value);

// Half of a length on the kImageSide canvas: the integer when the length is
// even, "<integer>.5" when it is odd (369 -> "184.5", 2048 -> "1024").
std::string FormatHalf(std::uint32_t pixels_of_2048_canvas);

// The rewritten root tag, or std::nullopt when the tag must be left alone.
// `root_tag` runs from "<svg" to its closing '>' inclusive. Attributes are
// name, optional whitespace, '=', optional whitespace, and a value in double
// or single quotes, each preceded by whitespace; anything else, a missing or
// repeated viewBox, a repeated width or height, or a viewBox other than
// 0 0 1024 1024 (split on ASCII whitespace and commas, compared exactly)
// gives std::nullopt. Otherwise viewBox becomes "X/2 Y/2 CW/2 CH/2", width
// and height become the source size (inserted before the closing '>' or "/>"
// when absent), and every other byte is kept. Throws std::invalid_argument
// when the box is empty or does not fit the kImageSide canvas.
std::optional<std::string> RewriteRootTag(std::string_view root_tag,
                                          const CanvasBox& box);

// One per generation. Feed each raw piece in order; publish what Feed
// returns. While the root tag is incomplete the bytes are held, and Held()
// returns them so that a generation that ends there still publishes its text
// (TextModelRunner::HeldText). Once the tag is decided the canvas passes every
// later piece through unchanged.
class SvgCanvas {
public:
  SvgCanvas() = default;  // passes text through
  // Throws std::invalid_argument in kSource mode for a box RewriteRootTag
  // would refuse; kModel ignores the box.
  SvgCanvas(CanvasMode mode, const CanvasBox& box);
  // The bytes to publish now; may be empty.
  std::string Feed(std::string_view piece);
  // The raw bytes fed but not yet published.
  std::string_view Held() const noexcept;
  bool PassingThrough() const noexcept;

private:
  std::string Release();
  std::string HoldOrRelease();

  CanvasBox box_{};
  std::string held_;
  bool passing_ = true;
};

}  // namespace unlimited_svg
