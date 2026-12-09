// Preprocessing of plan section 3.1: decode, flatten alpha on white, contain
// to 2048 with Pillow's bicubic, pad with gray 127. Byte-identical to Pillow
// 12.3.0 for PNG input (tools/reference/fixtures_image.py is the Python twin,
// function for function).
//
// The coefficient and two-pass resize code is adapted from the Pillow (kPil)
// path of mecattaf/granite-gufo-extension src/granite/image.cpp by its
// author; MIT in this repository.
// Pillow's algorithm (Resample.c, Paste.c) is reimplemented from its
// behaviour; no Pillow code is copied.
#include "image.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <gufo/ext/crypto.hpp>
#include <gufo/ext/image.hpp>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace unlimited_svg {
namespace {

constexpr std::array<std::uint8_t, 8> kPngSignature{0x89, 'P',  'N',  'G',
                                                    '\r', '\n', 0x1a, '\n'};
// Pillow's PRECISION_BITS for 8-bit resampling: 32 - 8 - 2.
constexpr unsigned kPrecisionBits = 22;
constexpr std::int64_t kHalf = std::int64_t{1} << (kPrecisionBits - 1);
constexpr std::uint32_t kSide = static_cast<std::uint32_t>(kImageSide);
constexpr const char* kExifError =
    "unlimited-svg: a transparent PNG with EXIF metadata is not supported; "
    "strip the metadata or flatten the image";
// Gufo's WebP decode drops alpha without compositing and ignores the EXIF
// orientation, where the reference (Pillow) composites on white and rotates
// (plan 10 N7), so such files are refused rather than prepared differently.
constexpr const char* kWebpAlphaError =
    "unlimited-svg: a WebP image with an alpha channel is not supported; "
    "send it as PNG (transparent PNG is flattened on white) or flatten it";
constexpr const char* kWebpOrientationError =
    "unlimited-svg: a WebP image with an EXIF orientation is not supported; "
    "rotate the pixels and strip the metadata, or send it as PNG or JPEG";

std::size_t CheckedMul(std::size_t a, std::size_t b) {
  if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a)
    throw std::invalid_argument("unlimited-svg: the image size overflows");
  return a * b;
}

// Checks an RGB image's shape and returns its pixel count.
std::size_t CheckImage(const RgbImage& image) {
  if (image.width == 0 || image.height == 0)
    throw std::invalid_argument("unlimited-svg: the image has no pixels");
  const auto pixels = CheckedMul(image.width, image.height);
  if (pixels > gufo::core::kMaxImagePixels)
    throw std::invalid_argument(
        "unlimited-svg: the image exceeds the decoded pixel limit");
  if (image.pixels.size() != CheckedMul(pixels, 3))
    throw std::invalid_argument(
        "unlimited-svg: the RGB pixel buffer does not match the image size");
  return pixels;
}

[[noreturn]] void ThrowUndecodable(const std::exception& error) {
  throw std::invalid_argument(
      std::string("unlimited-svg: the image could not be decoded: ") +
      error.what());
}

bool IsPng(std::span<const std::uint8_t> bytes) noexcept {
  return bytes.size() >= kPngSignature.size() &&
         std::equal(kPngSignature.begin(), kPngSignature.end(), bytes.begin());
}

// The test Gufo's DecodeImage uses for WebP.
bool IsWebp(std::span<const std::uint8_t> bytes) noexcept {
  return bytes.size() >= 12 && std::memcmp(bytes.data(), "RIFF", 4) == 0 &&
         std::memcmp(bytes.data() + 8, "WEBP", 4) == 0;
}

std::uint32_t LittleEndian32(const std::uint8_t* bytes) noexcept {
  return std::uint32_t{bytes[0]} | (std::uint32_t{bytes[1]} << 8) |
         (std::uint32_t{bytes[2]} << 16) | (std::uint32_t{bytes[3]} << 24);
}

// Walks the chunk list after the PNG signature, bounds-checked, and reports
// whether an eXIf chunk is found. With stop_at_image_data the walk ends at
// the first IDAT (the PngHasExifChunk contract). Without it the walk visits
// every chunk Gufo's decoder reads an EXIF orientation from: that loop does
// not stop at IDAT or IEND, so neither does this one.
bool FindExifChunk(std::span<const std::uint8_t> bytes,
                   bool stop_at_image_data) noexcept {
  constexpr std::uint32_t kMaxChunkLength = 0x7fffffffU;  // PNG: 2^31 - 1
  std::size_t offset = kPngSignature.size();
  while (offset <= bytes.size() && bytes.size() - offset >= 12) {
    const std::uint32_t length = (std::uint32_t{bytes[offset]} << 24) |
                                 (std::uint32_t{bytes[offset + 1]} << 16) |
                                 (std::uint32_t{bytes[offset + 2]} << 8) |
                                 std::uint32_t{bytes[offset + 3]};
    if (length > kMaxChunkLength || length > bytes.size() - offset - 12)
      return false;
    const auto* type = bytes.data() + offset + 4;
    if (stop_at_image_data && std::memcmp(type, "IDAT", 4) == 0)
      return false;
    if (std::memcmp(type, "eXIf", 4) == 0)
      return true;
    offset += std::size_t{12} + length;
  }
  return false;
}

// Pillow's x86-64 wheels are built without fused multiply-add, and the 22-bit
// coefficients depend on every product of the filter being rounded before it
// is added. A compiler may contract a * b + c where the target has FMA (GCC
// does by default in C++); a product passed through here stays rounded.
double Rounded(double product) {
  volatile double stored = product;
  return stored;
}

// Pillow's bicubic_filter (a = -0.5) in double:
// ((a + 2) * x - (a + 3)) * x * x + 1 below 1, (((x - 5) * x + 8) * x - 4) * a
// below 2.
double Cubic(double x) {
  constexpr double a = -0.5;
  if (x < 0.0)
    x = -x;
  if (x < 1.0) {
    const double inner = Rounded((a + 2.0) * x) - (a + 3.0);
    return Rounded(inner * x * x) + 1;
  }
  if (x < 2.0) {
    const double inner = Rounded((x - 5) * x) + 8;
    return (Rounded(inner * x) - 4) * a;
  }
  return 0.0;
}

struct Coefficients {
  std::size_t first{};
  std::vector<std::int32_t> weights;
};

// Pillow's precompute_coeffs followed by normalize_coeffs_8bpc: support
// 2 * max(scale, 1), weights normalised in double, then quantised to 22-bit
// fixed point with round half away from zero.
std::vector<Coefficients> PillowCoefficients(std::size_t input,
                                             std::size_t output) {
  const double scale = static_cast<double>(input) / static_cast<double>(output);
  const double filterscale = std::max(scale, 1.0);
  const double support = 2.0 * filterscale;
  const double ss = 1.0 / filterscale;
  std::vector<Coefficients> result(output);
  std::vector<double> weights;
  for (std::size_t xx = 0; xx < output; ++xx) {
    const double center = (static_cast<double>(xx) + 0.5) * scale;
    const auto xmin = std::max<std::int64_t>(
        static_cast<std::int64_t>(center - support + 0.5), 0);
    const auto xmax = std::min<std::int64_t>(
        static_cast<std::int64_t>(center + support + 0.5),
        static_cast<std::int64_t>(input));
    if (xmax <= xmin)
      throw std::logic_error("unlimited-svg: empty resampling window");
    weights.clear();
    double total = 0.0;
    for (std::int64_t x = 0; x < xmax - xmin; ++x) {
      const double w =
          Cubic((static_cast<double>(x + xmin) - center + 0.5) * ss);
      weights.push_back(w);
      total += w;
    }
    auto& coefficient = result[xx];
    coefficient.first = static_cast<std::size_t>(xmin);
    coefficient.weights.reserve(weights.size());
    for (double w : weights) {
      if (total != 0.0)
        w /= total;
      const double fixed = w * (1 << kPrecisionBits);
      coefficient.weights.push_back(
          static_cast<std::int32_t>(w < 0 ? -0.5 + fixed : 0.5 + fixed));
    }
  }
  return result;
}

// Pillow's clip8: the arithmetic shift of the 22-bit sum, clamped to a byte.
std::uint8_t Clip8(std::int64_t sum) {
  return static_cast<std::uint8_t>(
      std::clamp<std::int64_t>(sum >> kPrecisionBits, 0, 255));
}

// ImageOps.contain's size for the 2048 square (height / width * 2048 equals
// height * 2048 / width in double: scaling by a power of two commutes with
// rounding), with the side that would round to 0 clamped to 1 (plan 3.1;
// Pillow 12.3.0 raises there).
std::pair<std::uint32_t, std::uint32_t> ContainSize(std::uint32_t width,
                                                    std::uint32_t height) {
  constexpr double side = static_cast<double>(kImageSide);
  if (width >= height) {
    const auto rounded = RoundHalfEven(static_cast<double>(height) * side /
                                       static_cast<double>(width));
    return {kSide, static_cast<std::uint32_t>(
                       std::clamp<std::int64_t>(rounded, 1, kSide))};
  }
  const auto rounded = RoundHalfEven(static_cast<double>(width) * side /
                                     static_cast<double>(height));
  return {
      static_cast<std::uint32_t>(std::clamp<std::int64_t>(rounded, 1, kSide)),
      kSide};
}

}  // namespace

std::int64_t RoundHalfEven(double value) noexcept {
  if (std::isnan(value))
    return 0;
  if (value >= 0x1p63)
    return std::numeric_limits<std::int64_t>::max();
  if (value < -0x1p63)
    return std::numeric_limits<std::int64_t>::min();
  double whole = std::floor(value);
  // Exact: below 2^52 the fraction is representable, above it is 0.
  const double fraction = value - whole;
  if (fraction > 0.5 || (fraction == 0.5 && std::fmod(whole, 2.0) != 0.0))
    whole += 1.0;
  if (whole >= 0x1p63)
    return std::numeric_limits<std::int64_t>::max();
  return static_cast<std::int64_t>(whole);
}

bool PngHasExifChunk(std::span<const std::uint8_t> encoded) noexcept {
  return IsPng(encoded) && FindExifChunk(encoded, true);
}

unsigned ExifOrientation(std::span<const std::uint8_t> exif) noexcept {
  // Pillow's Exif.load drops an "Exif\0\0" prefix.
  constexpr std::array<std::uint8_t, 6> kPrefix{'E', 'x', 'i', 'f', 0, 0};
  if (exif.size() >= kPrefix.size() &&
      std::equal(kPrefix.begin(), kPrefix.end(), exif.begin()))
    exif = exif.subspan(kPrefix.size());
  if (exif.size() < 8)
    return 1;
  const bool little = exif[0] == 'I' && exif[1] == 'I';
  if (!little && !(exif[0] == 'M' && exif[1] == 'M'))
    return 1;
  const auto read = [&](std::size_t at, std::size_t size) -> std::uint32_t {
    if (at > exif.size() || size > exif.size() - at)
      return 0;
    std::uint32_t value = 0;
    for (std::size_t i = 0; i < size; ++i)
      value |= std::uint32_t{exif[at + i]} << (8 * (little ? i : size - 1 - i));
    return value;
  };
  if (read(2, 2) != 42)
    return 1;
  const std::size_t directory = read(4, 4);
  if (directory > exif.size() || exif.size() - directory < 2)
    return 1;
  const std::size_t count = read(directory, 2);
  if (count > (exif.size() - directory - 2) / 12)
    return 1;
  for (std::size_t i = 0; i < count; ++i) {
    const auto entry = directory + 2 + i * 12;
    if (read(entry, 2) != 0x112 || read(entry + 4, 4) != 1)
      continue;
    // SHORT, or LONG from writers that use it; the value sits in the entry.
    const auto type = read(entry + 2, 2);
    const auto value = type == 3   ? read(entry + 8, 2)
                       : type == 4 ? read(entry + 8, 4)
                                   : 0;
    return value >= 1 && value <= 8 ? value : 1;
  }
  return 1;
}

std::optional<WebpFeatures> InspectWebp(
    std::span<const std::uint8_t> encoded) noexcept {
  if (!IsWebp(encoded))
    return std::nullopt;
  WebpFeatures features;
  bool image_chunk = false, alpha_chunk = false;
  std::size_t offset = 12;
  while (offset <= encoded.size() && encoded.size() - offset >= 8) {
    const auto* header = encoded.data() + offset;
    const std::size_t size = LittleEndian32(header + 4);
    if (size > encoded.size() - offset - 8)
      break;
    const auto payload = encoded.subspan(offset + 8, size);
    if (std::memcmp(header, "VP8X", 4) == 0) {
      // Flags: ICC 0x20, alpha 0x10, EXIF 0x08, XMP 0x04, animation 0x02.
      if (!payload.empty())
        features.alpha = (payload[0] & 0x10) != 0;
    } else if (std::memcmp(header, "ALPH", 4) == 0 && !image_chunk) {
      alpha_chunk = true;
    } else if (std::memcmp(header, "VP8L", 4) == 0 && !image_chunk) {
      // Signature 0x2f, then 14 bits width - 1, 14 bits height - 1 and the
      // alpha_is_used bit, little-endian; libwebp takes alpha from here.
      image_chunk = true;
      if (payload.size() >= 5 && payload[0] == 0x2f)
        features.alpha = ((LittleEndian32(payload.data() + 1) >> 28) & 1) != 0;
    } else if (std::memcmp(header, "VP8 ", 4) == 0) {
      image_chunk = true;
    } else if (std::memcmp(header, "EXIF", 4) == 0 && !features.exif) {
      features.exif = true;
      features.orientation = ExifOrientation(payload);
    }
    offset += std::size_t{8} + size + (size & 1);
  }
  // As libwebp's WebPGetFeatures: alpha data before the image counts too.
  features.alpha = features.alpha || alpha_chunk;
  return features;
}

RgbImage CompositeOnWhite(const RgbImage& rgb,
                          std::span<const std::uint8_t> alpha) {
  const auto pixels = CheckImage(rgb);
  if (alpha.size() != pixels)
    throw std::invalid_argument(
        "unlimited-svg: the alpha plane does not match the image size");
  RgbImage result{rgb.width, rgb.height,
                  std::vector<std::uint8_t>(rgb.pixels.size())};
  for (std::size_t i = 0; i < pixels; ++i) {
    const std::uint32_t a = alpha[i];
    for (std::size_t c = 0; c < 3; ++c) {
      // Pillow's paste with an "L" mask onto white:
      // BLEND(a, 255, c) = DIV255(255 * (255 - a) + c * a).
      const std::uint32_t t =
          std::uint32_t{rgb.pixels[i * 3 + c]} * a + 255 * (255 - a) + 128;
      result.pixels[i * 3 + c] = static_cast<std::uint8_t>(((t >> 8) + t) >> 8);
    }
  }
  return result;
}

RgbImage ResizeBicubicPil(const RgbImage& image, std::uint32_t width,
                          std::uint32_t height) {
  CheckImage(image);
  if (width == 0 || height == 0 ||
      CheckedMul(width, height) > gufo::core::kMaxImagePixels)
    throw std::invalid_argument("unlimited-svg: invalid resize dimensions");
  if (width == image.width && height == image.height)
    return image;  // Image.resize returns a copy

  const std::size_t source_width = image.width;
  const std::size_t source_height = image.height;
  // Horizontal pass first, as Pillow does when both sides change. Pillow
  // only resamples the rows the vertical pass reads; every row here gives the
  // same bytes for those rows.
  std::vector<std::uint8_t> horizontal;
  if (width != image.width) {
    const auto coefficients = PillowCoefficients(source_width, width);
    horizontal.resize(CheckedMul(CheckedMul(width, source_height), 3));
    for (std::size_t y = 0; y < source_height; ++y) {
      const auto* in = image.pixels.data() + y * source_width * 3;
      auto* out = horizontal.data() + y * std::size_t{width} * 3;
      for (std::size_t x = 0; x < width; ++x) {
        const auto& coefficient = coefficients[x];
        if (coefficient.first + coefficient.weights.size() > source_width)
          throw std::logic_error("unlimited-svg: resampling window overflows");
        std::int64_t sum[3] = {kHalf, kHalf, kHalf};
        for (std::size_t k = 0; k < coefficient.weights.size(); ++k) {
          const auto* pixel = in + (coefficient.first + k) * 3;
          const std::int64_t weight = coefficient.weights[k];
          sum[0] += std::int64_t{pixel[0]} * weight;
          sum[1] += std::int64_t{pixel[1]} * weight;
          sum[2] += std::int64_t{pixel[2]} * weight;
        }
        out[x * 3 + 0] = Clip8(sum[0]);
        out[x * 3 + 1] = Clip8(sum[1]);
        out[x * 3 + 2] = Clip8(sum[2]);
      }
    }
    if (height == image.height)
      return RgbImage{width, height, std::move(horizontal)};
  }

  const auto& rows = width != image.width ? horizontal : image.pixels;
  const std::size_t stride = std::size_t{width} * 3;
  const auto coefficients = PillowCoefficients(source_height, height);
  std::vector<std::uint8_t> result(CheckedMul(height, stride));
  // Integer sums are exact, so accumulating tap by tap over a whole row
  // gives Pillow's bytes.
  std::vector<std::int64_t> sums(stride);
  for (std::size_t y = 0; y < height; ++y) {
    const auto& coefficient = coefficients[y];
    if (coefficient.first + coefficient.weights.size() > source_height)
      throw std::logic_error("unlimited-svg: resampling window overflows");
    std::fill(sums.begin(), sums.end(), kHalf);
    for (std::size_t k = 0; k < coefficient.weights.size(); ++k) {
      const auto* in = rows.data() + (coefficient.first + k) * stride;
      const std::int64_t weight = coefficient.weights[k];
      for (std::size_t i = 0; i < stride; ++i)
        sums[i] += std::int64_t{in[i]} * weight;
    }
    auto* out = result.data() + y * stride;
    for (std::size_t i = 0; i < stride; ++i)
      out[i] = Clip8(sums[i]);
  }
  return RgbImage{width, height, std::move(result)};
}

PreparedImage PadToSquare(const RgbImage& image) {
  CheckImage(image);
  const auto [width, height] = ContainSize(image.width, image.height);
  const RgbImage resized = ResizeBicubicPil(image, width, height);

  PreparedImage result;
  result.source_width = image.width;
  result.source_height = image.height;
  result.content_width = width;
  result.content_height = height;
  // ImageOps.pad: round((2048 - side) * 0.5), ties to even.
  result.content_x = static_cast<std::uint32_t>(
      RoundHalfEven(static_cast<double>(kSide - width) * 0.5));
  result.content_y = static_cast<std::uint32_t>(
      RoundHalfEven(static_cast<double>(kSide - height) * 0.5));
  const std::size_t row = std::size_t{width} * 3;
  if (result.content_x + std::size_t{width} > kImageSide ||
      result.content_y + std::size_t{height} > kImageSide ||
      resized.pixels.size() != row * height)
    throw std::logic_error("unlimited-svg: padded image geometry is invalid");
  result.pixels.assign(kImageSide * kImageSide * 3, kPadGray);
  for (std::size_t y = 0; y < height; ++y)
    std::memcpy(
        result.pixels.data() +
            ((result.content_y + y) * kImageSide + result.content_x) * 3,
        resized.pixels.data() + y * row, row);
  return result;
}

PreparedImage PrepareImage(std::span<const std::uint8_t> encoded) {
  RgbImage rgb;
  try {
    // RGB8 in display orientation (PNG eXIf and JPEG EXIF orientation are
    // applied); alpha is dropped without blending.
    auto decoded = gufo::core::DecodeImage(encoded);
    rgb.width = decoded.width;
    rgb.height = decoded.height;
    rgb.pixels = std::move(decoded.pixels);
  } catch (const std::invalid_argument& error) {
    ThrowUndecodable(error);
  } catch (const std::runtime_error& error) {
    ThrowUndecodable(error);
  }
  const auto pixels = CheckImage(rgb);

  if (const auto webp = InspectWebp(encoded)) {
    if (webp->alpha)
      throw std::invalid_argument(kWebpAlphaError);
    if (webp->orientation != 1)
      throw std::invalid_argument(kWebpOrientationError);
  }
  if (IsPng(encoded)) {
    // Only the alpha is taken from this decode: it converts colour from the
    // file gamma to sRGB and ignores EXIF orientation.
    gufo::core::RgbaImage rgba;
    try {
      rgba = gufo::core::DecodeImageRgba(encoded);
    } catch (const std::invalid_argument& error) {
      ThrowUndecodable(error);
    } catch (const std::runtime_error& error) {
      ThrowUndecodable(error);
    }
    if (rgba.rgba.size() != CheckedMul(CheckedMul(rgba.width, rgba.height), 4))
      throw std::invalid_argument(
          "unlimited-svg: the image could not be decoded: inconsistent RGBA "
          "size");
    bool transparent = false;
    for (std::size_t i = 3; i < rgba.rgba.size(); i += 4) {
      if (rgba.rgba[i] != 255) {
        transparent = true;
        break;
      }
    }
    if (transparent) {
      // The alpha plane is in file orientation; Gufo's decoder applies an
      // eXIf orientation from any chunk, before or after IDAT, so any eXIf
      // chunk is refused here (PngHasExifChunk stops at IDAT).
      if (FindExifChunk(encoded, false) || rgba.width != rgb.width ||
          rgba.height != rgb.height)
        throw std::invalid_argument(kExifError);
      std::vector<std::uint8_t> alpha(pixels);
      for (std::size_t i = 0; i < pixels; ++i)
        alpha[i] = rgba.rgba[i * 4 + 3];
      rgb = CompositeOnWhite(rgb, alpha);
    }
  }
  return PadToSquare(rgb);
}

std::array<std::uint8_t, 32> PixelDigest(const PreparedImage& image) {
  if (image.pixels.size() != kImageSide * kImageSide * 3)
    throw std::invalid_argument(
        "unlimited-svg: a prepared image holds 2048x2048 RGB pixels");
  const std::string header = std::string(kPreprocessingVersion) + "\n" +
                             std::to_string(kImageSide) + "x" +
                             std::to_string(kImageSide) + "\n";
  gufo::crypto::Sha256Hasher hasher;
  hasher.Update(std::span<const std::uint8_t>(
      reinterpret_cast<const std::uint8_t*>(header.data()), header.size()));
  hasher.Update(image.pixels);
  return hasher.Finish();
}

}  // namespace unlimited_svg
