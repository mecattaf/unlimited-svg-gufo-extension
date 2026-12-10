#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

#include "model_config.hpp"

namespace unlimited_svg {

struct RgbImage {
  std::uint32_t width{}, height{};
  std::vector<std::uint8_t> pixels;  // RGB8, row-major, width*height*3
};

struct PreparedImage {
  std::vector<std::uint8_t> pixels;  // kImageSide*kImageSide*3, RGB8
  std::uint32_t source_width{}, source_height{};  // after orientation
  // The resized image's box inside the padded square, in pixels.
  std::uint32_t content_x{}, content_y{}, content_width{}, content_height{};
};

// Section 3.1, steps 1 to 6: decode (EXIF orientation applied by Gufo's
// decoder for PNG and JPEG), flatten PNG alpha on white, contain-resize to
// kImageSide on the long side with Pillow's bicubic, pad with kPadGray.
// Throws std::invalid_argument (message starting "unlimited-svg: ") for
// undecodable or unsupported input, which includes a transparent PNG with
// eXIf and a WebP that declares alpha or an EXIF orientation other than 1
// (Gufo's WebP decode applies neither; plan 10 N7).
PreparedImage PrepareImage(std::span<const std::uint8_t> encoded);

// Pure steps, unit-tested without files.
// `alpha` holds one byte per pixel (rgb.width * rgb.height, row-major).
// Pillow's DIV255 composite of each channel onto white; throws
// std::invalid_argument when the sizes disagree.
RgbImage CompositeOnWhite(const RgbImage& rgb,
                          std::span<const std::uint8_t> alpha);
// Pillow Image.resize(BICUBIC): 22-bit fixed-point coefficients, horizontal
// pass then vertical pass. Returns a copy when the size is unchanged.
RgbImage ResizeBicubicPil(const RgbImage& image, std::uint32_t width,
                          std::uint32_t height);
// Steps 3 to 6 on an already decoded, already flattened image: contain,
// resize, gray pad. source_width/height are the input's size.
PreparedImage PadToSquare(const RgbImage& image);  // contain, resize, gray pad
// Walks the PNG chunk list (bounds-checked) up to the first IDAT; true if an
// eXIf chunk is found on the way. False without the PNG signature, at IDAT,
// at the end of the data, or at a malformed chunk length.
bool PngHasExifChunk(std::span<const std::uint8_t> encoded) noexcept;
// What a WebP file declares, read from its RIFF chunks without decoding.
struct WebpFeatures {
  // An alpha channel as libwebp's WebPGetFeatures reports it: the VP8L
  // header's alpha bit for lossless, else the VP8X alpha flag; an ALPH chunk
  // before the image also counts. Declared, not measured: it may be opaque.
  bool alpha{false};
  bool exif{false};         // an EXIF chunk was found
  unsigned orientation{1};  // that chunk's orientation, 1 to 8; 1 without
};
// nullopt unless the bytes start RIFF....WEBP. The chunk walk is
// bounds-checked and ends at the first chunk that overruns the data.
std::optional<WebpFeatures> InspectWebp(
    std::span<const std::uint8_t> encoded) noexcept;
// The orientation tag (0x0112, SHORT or LONG, count 1) of a TIFF-structured
// EXIF block, optionally prefixed "Exif\0\0"; 1 when absent, out of range
// or malformed.
unsigned ExifOrientation(std::span<const std::uint8_t> exif) noexcept;
std::int64_t RoundHalfEven(double value) noexcept;
// SHA-256 over kPreprocessingVersion + "\n2048x2048\n" + pixels.
std::array<std::uint8_t, 32> PixelDigest(const PreparedImage& image);

}  // namespace unlimited_svg
