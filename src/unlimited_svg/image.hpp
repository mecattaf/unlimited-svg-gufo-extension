#pragma once

#include <array>
#include <cstdint>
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
// decoder), flatten PNG alpha on white, contain-resize to kImageSide on the
// long side with Pillow's bicubic, pad with kPadGray. Throws
// std::invalid_argument (message starting "unlimited-svg: ") for undecodable
// or unsupported input.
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
std::int64_t RoundHalfEven(double value) noexcept;
// SHA-256 over kPreprocessingVersion + "\n2048x2048\n" + pixels.
std::array<std::uint8_t, 32> PixelDigest(const PreparedImage& image);

}  // namespace unlimited_svg
