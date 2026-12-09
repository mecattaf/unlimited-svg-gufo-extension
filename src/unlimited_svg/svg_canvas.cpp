// Output canvas of plan section 12, A2: the model's 1024x1024 canvas mapped
// back to the source image's frame by rewriting the root <svg> tag only.
// tools/reference/svg_canvas.py is the Python twin; it writes the test's
// fixture.
#include "svg_canvas.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

#include "model_config.hpp"

namespace unlimited_svg {
namespace {

constexpr std::string_view kRootOpen = "<svg";
// The model's canvas: viewBox 0 0 1024 1024.
constexpr std::array<std::uint64_t, 4> kModelViewBox{0, 0, kImageSide / 2,
                                                     kImageSide / 2};

bool IsSpace(char c) noexcept {
  return c == ' ' || c == '\t' || c == '\r' || c == '\n';
}

bool IsDigit(char c) noexcept { return c >= '0' && c <= '9'; }

// ASCII letters and digits, '_', ':', '-', '.', and every byte of a UTF-8
// sequence: the bytes an XML attribute name may hold.
bool IsNameByte(char c) noexcept {
  const auto byte = static_cast<unsigned char>(c);
  return (byte >= 'a' && byte <= 'z') || (byte >= 'A' && byte <= 'Z') ||
         IsDigit(c) || byte == '_' || byte == ':' || byte == '-' ||
         byte == '.' || byte >= 0x80;
}

void RequireBox(const CanvasBox& box) {
  const std::uint64_t side = kImageSide;
  if (box.source_width == 0 || box.source_height == 0 ||
      box.content_width == 0 || box.content_height == 0 ||
      std::uint64_t{box.content_x} + box.content_width > side ||
      std::uint64_t{box.content_y} + box.content_height > side)
    throw std::invalid_argument(
        "unlimited-svg: the canvas box must be non-empty and lie inside the "
        "2048x2048 canvas");
}

// True when `token` is an SVG number (sign, digits with an optional fraction,
// optional exponent) whose value is exactly `target`. Decided on the decimal
// digits, so no rounding is involved.
bool NumberEquals(std::string_view token, std::uint64_t target) {
  std::size_t pos = 0;
  bool negative = false;
  if (pos < token.size() && (token[pos] == '+' || token[pos] == '-'))
    negative = token[pos++] == '-';
  const auto integer_begin = pos;
  while (pos < token.size() && IsDigit(token[pos]))
    ++pos;
  const auto integer = token.substr(integer_begin, pos - integer_begin);
  std::string_view fraction;
  if (pos < token.size() && token[pos] == '.') {
    const auto fraction_begin = ++pos;
    while (pos < token.size() && IsDigit(token[pos]))
      ++pos;
    fraction = token.substr(fraction_begin, pos - fraction_begin);
  }
  if (integer.empty() && fraction.empty())
    return false;
  bool exponent_negative = false;
  std::string_view exponent;
  if (pos < token.size() && (token[pos] == 'e' || token[pos] == 'E')) {
    ++pos;
    if (pos < token.size() && (token[pos] == '+' || token[pos] == '-'))
      exponent_negative = token[pos++] == '-';
    const auto exponent_begin = pos;
    while (pos < token.size() && IsDigit(token[pos]))
      ++pos;
    exponent = token.substr(exponent_begin, pos - exponent_begin);
    if (exponent.empty())
      return false;
  }
  if (pos != token.size())
    return false;

  // Significant digits of the mantissa and the power of ten they carry.
  std::string digits;
  digits.reserve(integer.size() + fraction.size());
  digits.append(integer);
  digits.append(fraction);
  const auto first = digits.find_first_not_of('0');
  if (first == std::string::npos)
    return target == 0;  // zero, whatever the sign and exponent
  if (negative || target == 0)
    return false;
  const auto last = digits.find_last_not_of('0');
  const auto significant = std::string_view(digits).substr(first, last - first + 1);
  // value = significant * 10^(exponent - fraction.size() + trailing zeros)
  const auto trailing = digits.size() - 1 - last;
  const auto exponent_first = exponent.find_first_not_of('0');
  std::int64_t power = 0;
  if (exponent_first != std::string_view::npos) {
    const auto magnitude = exponent.substr(exponent_first);
    // A power this large cannot be cancelled by a mantissa held in memory.
    if (magnitude.size() > 18)
      return false;
    for (const char c : magnitude)
      power = power * 10 + (c - '0');
    if (exponent_negative)
      power = -power;
  }
  power -= static_cast<std::int64_t>(fraction.size());
  power += static_cast<std::int64_t>(trailing);

  std::string target_digits = std::to_string(target);
  std::int64_t target_power = 0;
  while (target_digits.size() > 1 && target_digits.back() == '0') {
    target_digits.pop_back();
    ++target_power;
  }
  return significant == target_digits && power == target_power;
}

// The viewBox value split on ASCII whitespace and commas is exactly four
// numbers equal to 0, 0, 1024, 1024.
bool IsModelViewBox(std::string_view value) {
  const auto separator = [](char c) { return IsSpace(c) || c == ','; };
  std::size_t count = 0, pos = 0;
  while (true) {
    while (pos < value.size() && separator(value[pos]))
      ++pos;
    if (pos == value.size())
      break;
    const auto begin = pos;
    while (pos < value.size() && !separator(value[pos]))
      ++pos;
    if (count == kModelViewBox.size() ||
        !NumberEquals(value.substr(begin, pos - begin), kModelViewBox[count]))
      return false;
    ++count;
  }
  return count == kModelViewBox.size();
}

// Index in `text` of the first '>' outside single and double quotes, looking
// at text[from, limit) only; npos when there is none there.
std::size_t FindTagEnd(std::string_view text, std::size_t from,
                       std::size_t limit) noexcept {
  limit = std::min(limit, text.size());
  char quote = 0;
  for (std::size_t i = from; i < limit; ++i) {
    const char c = text[i];
    if (quote != 0) {
      if (c == quote)
        quote = 0;
    } else if (c == '"' || c == '\'') {
      quote = c;
    } else if (c == '>') {
      return i;
    }
  }
  return std::string_view::npos;
}

struct ValueSpan {
  std::size_t begin{}, end{};  // the bytes between the quotes
};

struct Edit {
  std::size_t begin{}, end{};  // bytes of the tag to replace; empty to insert
  std::string text;
};

}  // namespace

CanvasMode ParseCanvasMode(std::string_view value) {
  if (value == "source")
    return CanvasMode::kSource;
  if (value == "model")
    return CanvasMode::kModel;
  throw std::invalid_argument(
      "unlimited-svg: --svg-canvas must be source or model");
}

std::string FormatHalf(std::uint32_t pixels_of_2048_canvas) {
  std::string text = std::to_string(pixels_of_2048_canvas / 2);
  if (pixels_of_2048_canvas % 2 != 0)
    text += ".5";
  return text;
}

std::optional<std::string> RewriteRootTag(std::string_view root_tag,
                                          const CanvasBox& box) {
  RequireBox(box);
  const auto size = root_tag.size();
  if (!root_tag.starts_with(kRootOpen) || root_tag.back() != '>')
    return std::nullopt;

  std::optional<ValueSpan> view_box, width, height;
  std::size_t close = 0;  // where the closing '>' or "/>" starts
  std::size_t pos = kRootOpen.size();
  while (true) {
    const auto separator = pos;
    while (pos < size && IsSpace(root_tag[pos]))
      ++pos;
    if (pos == size)
      return std::nullopt;
    if (root_tag[pos] == '>' || root_tag[pos] == '/') {
      const std::string_view ending = root_tag[pos] == '>' ? ">" : "/>";
      if (root_tag.substr(pos) != ending)
        return std::nullopt;
      close = pos;
      break;
    }
    if (pos == separator)
      return std::nullopt;  // attributes are separated by whitespace
    const auto name_begin = pos;
    while (pos < size && IsNameByte(root_tag[pos]))
      ++pos;
    if (pos == name_begin)
      return std::nullopt;  // a stray character
    const auto name = root_tag.substr(name_begin, pos - name_begin);
    while (pos < size && IsSpace(root_tag[pos]))
      ++pos;
    if (pos == size || root_tag[pos] != '=')
      return std::nullopt;
    ++pos;
    while (pos < size && IsSpace(root_tag[pos]))
      ++pos;
    if (pos == size || (root_tag[pos] != '"' && root_tag[pos] != '\''))
      return std::nullopt;  // an unquoted value
    const char quote = root_tag[pos++];
    const auto value_end = root_tag.find(quote, pos);
    if (value_end == std::string_view::npos)
      return std::nullopt;
    const ValueSpan span{pos, value_end};
    pos = value_end + 1;
    std::optional<ValueSpan>* slot = nullptr;
    if (name == "viewBox")
      slot = &view_box;
    else if (name == "width")
      slot = &width;
    else if (name == "height")
      slot = &height;
    if (slot != nullptr) {
      if (slot->has_value())
        return std::nullopt;  // repeated
      *slot = span;
    }
  }
  if (!view_box ||
      !IsModelViewBox(root_tag.substr(view_box->begin,
                                      view_box->end - view_box->begin)))
    return std::nullopt;

  const auto source_width = std::to_string(box.source_width);
  const auto source_height = std::to_string(box.source_height);
  std::array<Edit, 4> edits;
  std::size_t count = 0;
  edits[count++] = {view_box->begin, view_box->end,
                    FormatHalf(box.content_x) + ' ' + FormatHalf(box.content_y) +
                        ' ' + FormatHalf(box.content_width) + ' ' +
                        FormatHalf(box.content_height)};
  if (width)
    edits[count++] = {width->begin, width->end, source_width};
  if (height)
    edits[count++] = {height->begin, height->end, source_height};
  std::string inserted;
  if (!width)
    inserted += " width=\"" + source_width + '"';
  if (!height)
    inserted += " height=\"" + source_height + '"';
  if (!inserted.empty())
    edits[count++] = {close, close, std::move(inserted)};
  std::sort(edits.begin(), edits.begin() + static_cast<std::ptrdiff_t>(count),
            [](const Edit& a, const Edit& b) { return a.begin < b.begin; });

  std::string result;
  result.reserve(size + 64);
  std::size_t copied = 0;
  for (std::size_t i = 0; i < count; ++i) {
    result.append(root_tag.substr(copied, edits[i].begin - copied));
    result += edits[i].text;
    copied = edits[i].end;
  }
  result.append(root_tag.substr(copied));
  return result;
}

SvgCanvas::SvgCanvas(CanvasMode mode, const CanvasBox& box)
    : box_(box), passing_(mode != CanvasMode::kSource) {
  if (mode == CanvasMode::kSource)
    RequireBox(box);
}

std::string SvgCanvas::Feed(std::string_view piece) {
  if (passing_)
    return std::string(piece);
  held_.append(piece);
  const std::string_view held = held_;
  std::size_t start = 0;
  while (start < held.size() && IsSpace(held[start]))
    ++start;
  const auto rest = held.substr(start);
  if (rest.size() <= kRootOpen.size()) {
    if (!kRootOpen.starts_with(rest))
      return Release();
    return HoldOrRelease();
  }
  if (!rest.starts_with(kRootOpen))
    return Release();
  const char next = rest[kRootOpen.size()];
  if (!IsSpace(next) && next != '/' && next != '>')
    return Release();
  // Only a tag that ends within kMaxRootTagBytes of the start of the text is
  // rewritten. The decision depends on the bytes alone, not on how they were
  // split into pieces.
  const auto limit = start < kMaxRootTagBytes ? kMaxRootTagBytes - start : 0;
  const auto end = FindTagEnd(rest, kRootOpen.size(), limit);
  if (end == std::string_view::npos)
    return HoldOrRelease();
  const auto tag = rest.substr(0, end + 1);
  const auto rewritten = RewriteRootTag(tag, box_);
  if (!rewritten)
    return Release();
  std::string published;
  published.reserve(held.size() + rewritten->size() - tag.size());
  published.append(held.substr(0, start));
  published += *rewritten;
  published.append(rest.substr(tag.size()));
  held_.clear();
  passing_ = true;
  return published;
}

std::string_view SvgCanvas::Held() const noexcept { return held_; }

bool SvgCanvas::PassingThrough() const noexcept { return passing_; }

// Publishes every held byte unchanged and passes through from now on.
std::string SvgCanvas::Release() {
  std::string published;
  published.swap(held_);
  passing_ = true;
  return published;
}

// Keeps holding while the text so far could still have its root tag end
// within kMaxRootTagBytes.
std::string SvgCanvas::HoldOrRelease() {
  if (held_.size() > kMaxRootTagBytes)
    return Release();
  return {};
}

}  // namespace unlimited_svg
