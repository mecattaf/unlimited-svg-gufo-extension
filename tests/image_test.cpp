// unlimited_svg_image_test <preprocess_cases.json> <fixtures dir>
//
// Regenerates every case of tests/fixtures/preprocess_cases.json with the
// generators of tools/reference/fixtures_image.py, prepares it with
// CompositeOnWhite and PadToSquare and compares the geometry and SHA-256 with
// Pillow's; runs PrepareImage on the two sample PNGs; and checks the pure
// helpers on hand-built inputs. Returns 0 when every check passes, else 1.
#include "unlimited_svg/image.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <gufo/ext/crypto.hpp>
#include <gufo/ext/image.hpp>
#include <gufo/ext/json.hpp>
#include <initializer_list>
#include <iostream>
#include <iterator>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using unlimited_svg::RgbImage;

int failures = 0;

void Check(bool condition, const std::string& what) {
  if (!condition) {
    ++failures;
    std::cerr << "FAIL " << what << "\n";
  }
}

std::vector<std::uint8_t> ReadBytes(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in)
    throw std::runtime_error("cannot open " + path.string());
  return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

std::string Hex(std::span<const std::uint8_t> bytes) {
  static constexpr char kDigits[] = "0123456789abcdef";
  std::string text;
  for (const auto byte : bytes) {
    text += kDigits[byte >> 4];
    text += kDigits[byte & 15];
  }
  return text;
}

std::string Sha256(std::span<const std::uint8_t> bytes) {
  return gufo::crypto::Sha256Hex(bytes);
}

std::size_t Member(const gufo::json::Value& value, const std::string& key) {
  const auto* member = value.find(key);
  if (member == nullptr || !member->is_number())
    throw std::runtime_error("fixture member " + key + " is missing");
  return member->as_size();
}

// The fixture LCG: every draw is the state after one step.
class Lcg {
public:
  explicit Lcg(std::uint32_t seed) : state_(seed) {}
  std::uint32_t Next() {
    state_ = state_ * 1664525U + 1013904223U;
    return state_;
  }

private:
  std::uint32_t state_;
};

// generate_image of fixtures_image.py: [height][width][channels] bytes.
std::vector<std::uint8_t> Generate(const gufo::json::Value& entry) {
  const std::size_t width = Member(entry, "width");
  const std::size_t height = Member(entry, "height");
  const std::size_t channels = Member(entry, "channels");
  const std::size_t seed = Member(entry, "seed");
  const std::string generator = entry.member_str("generator");
  if (channels != 3 && channels != 4)
    throw std::runtime_error("fixture channels must be 3 or 4");
  std::vector<std::uint8_t> image(width * height * channels);
  if (generator == "lcg") {
    Lcg lcg(static_cast<std::uint32_t>(seed));
    for (auto& byte : image)
      byte = static_cast<std::uint8_t>(lcg.Next() >> 24);
  } else if (generator == "gradient") {
    for (std::size_t y = 0; y < height; ++y)
      for (std::size_t x = 0; x < width; ++x) {
        auto* pixel = image.data() + (y * width + x) * channels;
        pixel[0] = static_cast<std::uint8_t>(
            x * 255 / std::max<std::size_t>(width - 1, 1));
        pixel[1] = static_cast<std::uint8_t>(
            y * 255 / std::max<std::size_t>(height - 1, 1));
        pixel[2] = static_cast<std::uint8_t>(
            (x + y) * 255 / std::max<std::size_t>(width + height - 2, 1));
        if (channels == 4)
          pixel[3] = static_cast<std::uint8_t>((x * 7 + y * 13 + seed) & 255);
      }
  } else if (generator == "checker") {
    const std::size_t cell = 1 + seed % 17;
    for (std::size_t y = 0; y < height; ++y)
      for (std::size_t x = 0; x < width; ++x) {
        auto* pixel = image.data() + (y * width + x) * channels;
        const bool odd = ((x / cell + y / cell) & 1) != 0;
        pixel[0] = odd ? 230 : 20;
        pixel[1] = odd ? 40 : 60;
        pixel[2] = odd ? 20 : 200;
        if (channels == 4)
          pixel[3] = ((x / cell) & 1) != 0 ? 255 : 0;
      }
  } else {
    throw std::runtime_error("unknown fixture generator " + generator);
  }
  if (channels == 4) {
    const std::string alpha = entry.member_str("alpha", "data");
    if (alpha == "opaque" || alpha == "clear") {
      const std::uint8_t value = alpha == "opaque" ? 255 : 0;
      for (std::size_t i = 3; i < image.size(); i += 4)
        image[i] = value;
    } else if (alpha != "data") {
      throw std::runtime_error("unknown fixture alpha mode " + alpha);
    }
  }
  return image;
}

void CheckPrepared(const unlimited_svg::PreparedImage& prepared,
                   const gufo::json::Value& expect, const std::string& name) {
  Check(prepared.content_x == Member(expect, "content_x") &&
            prepared.content_y == Member(expect, "content_y") &&
            prepared.content_width == Member(expect, "content_width") &&
            prepared.content_height == Member(expect, "content_height"),
        name + ": content box " + std::to_string(prepared.content_width) + "x" +
            std::to_string(prepared.content_height) + " at (" +
            std::to_string(prepared.content_x) + "," +
            std::to_string(prepared.content_y) + ")");
  Check(prepared.pixels.size() ==
            unlimited_svg::kImageSide * unlimited_svg::kImageSide * 3,
        name + ": prepared size");
  Check(Sha256(prepared.pixels) == expect.member_str("sha256"),
        name + ": pixels differ from Pillow's");
  Check(Hex(unlimited_svg::PixelDigest(prepared)) ==
            expect.member_str("pixel_digest"),
        name + ": PixelDigest");
}

void CheckCases(const gufo::json::Value& fixture) {
  const auto* cases = fixture.find("cases");
  if (cases == nullptr || !cases->is_array() || cases->items().empty())
    throw std::runtime_error("fixture has no cases");
  for (const auto& entry : cases->items()) {
    const std::string name = entry.member_str("name");
    const auto* expect = entry.find("expect");
    if (expect == nullptr)
      throw std::runtime_error(name + ": no expectation");
    auto pixels = Generate(entry);
    const auto width = static_cast<std::uint32_t>(Member(entry, "width"));
    const auto height = static_cast<std::uint32_t>(Member(entry, "height"));
    const std::size_t count = std::size_t{width} * height;
    RgbImage rgb{width, height, {}};
    if (Member(entry, "channels") == 4) {
      rgb.pixels.resize(count * 3);
      std::vector<std::uint8_t> alpha(count);
      for (std::size_t i = 0; i < count; ++i) {
        std::copy_n(pixels.data() + i * 4, 3, rgb.pixels.data() + i * 3);
        alpha[i] = pixels[i * 4 + 3];
      }
      rgb = unlimited_svg::CompositeOnWhite(rgb, alpha);
    } else {
      rgb.pixels = std::move(pixels);
    }
    const auto prepared = unlimited_svg::PadToSquare(rgb);
    Check(prepared.source_width == width && prepared.source_height == height,
          name + ": source size");
    CheckPrepared(prepared, *expect, name);
    std::cout << "case " << name << " checked\n";
  }
}

void CheckSamples(const gufo::json::Value& fixture,
                  const std::filesystem::path& directory) {
  const auto* samples = fixture.find("samples");
  if (samples == nullptr || !samples->is_array() || samples->items().empty())
    throw std::runtime_error("fixture has no samples");
  for (const auto& entry : samples->items()) {
    const std::string file = entry.member_str("file");
    const auto* expect = entry.find("expect");
    if (expect == nullptr)
      throw std::runtime_error(file + ": no expectation");
    const auto bytes = ReadBytes(directory / file);
    Check(Sha256(bytes) == entry.member_str("file_sha256"),
          file + ": file differs from the one the fixture was made from");
    const auto prepared = unlimited_svg::PrepareImage(bytes);
    Check(prepared.source_width == Member(*expect, "source_width") &&
              prepared.source_height == Member(*expect, "source_height"),
          file + ": source size");
    CheckPrepared(prepared, *expect, file);
    std::cout << "sample " << file << " checked\n";
  }
}

void CheckRoundHalfEven() {
  constexpr auto kMax = std::numeric_limits<std::int64_t>::max();
  constexpr auto kMin = std::numeric_limits<std::int64_t>::min();
  struct Row {
    double value;
    std::int64_t expected;
  };
  const Row rows[] = {
      {0.0, 0},
      {-0.0, 0},
      {0.5, 0},
      {1.5, 2},
      {2.5, 2},
      {3.5, 4},
      {-0.5, 0},
      {-1.5, -2},
      {-2.5, -2},
      {0.49999999999999994, 0},
      {0.5000000000000001, 1},
      {1.0, 1},
      {1023.5, 1024},
      {1024.5, 1024},
      {2047.5, 2048},
      {1.9999999999999998, 2},
      {-1.2, -1},
      {-1.7, -2},
      {4503599627370497.0, 4503599627370497},  // 2^52 + 1, already whole
      {0x1p62, std::int64_t{1} << 62},
      {-0x1p63, kMin},
      {0x1p63, kMax},
      {1e300, kMax},
      {-1e300, kMin},
      {std::numeric_limits<double>::infinity(), kMax},
      {-std::numeric_limits<double>::infinity(), kMin},
      {std::numeric_limits<double>::quiet_NaN(), 0},
  };
  for (const auto& row : rows)
    Check(unlimited_svg::RoundHalfEven(row.value) == row.expected,
          "RoundHalfEven(" + std::to_string(row.value) + ")");
}

// PNG chunk with a correct CRC-32 (ISO 3309, as PNG uses).
void AppendChunk(std::vector<std::uint8_t>& out, std::string_view type,
                 std::span<const std::uint8_t> data) {
  const auto length = static_cast<std::uint32_t>(data.size());
  for (int shift = 24; shift >= 0; shift -= 8)
    out.push_back(static_cast<std::uint8_t>(length >> shift));
  const std::size_t crc_start = out.size();
  out.insert(out.end(), type.begin(), type.end());
  out.insert(out.end(), data.begin(), data.end());
  std::uint32_t crc = 0xffffffffU;
  for (std::size_t i = crc_start; i < out.size(); ++i) {
    crc ^= out[i];
    for (int bit = 0; bit < 8; ++bit)
      crc = (crc >> 1) ^ (0xedb88320U & (0U - (crc & 1U)));
  }
  crc ^= 0xffffffffU;
  for (int shift = 24; shift >= 0; shift -= 8)
    out.push_back(static_cast<std::uint8_t>(crc >> shift));
}

constexpr std::array<std::uint8_t, 8> kSignature{0x89, 'P',  'N',  'G',
                                                 '\r', '\n', 0x1a, '\n'};

// Little-endian TIFF with one IFD entry: Orientation (0x0112), SHORT, value.
std::vector<std::uint8_t> ExifOrientation(std::uint8_t value) {
  return {'I',  'I',  42, 0, 8, 0, 0, 0,                  // header, IFD at 8
          1,    0,                                        // one entry
          0x12, 0x01, 3,  0, 1, 0, 0, 0, value, 0, 0, 0,  // Orientation
          0,    0,    0,  0};                             // no next IFD
}

struct Chunk {
  std::string type;
  std::span<const std::uint8_t> data;
};

// The chunks of a PNG, from the bytes after the signature.
std::vector<Chunk> Chunks(std::span<const std::uint8_t> png) {
  std::vector<Chunk> chunks;
  std::size_t offset = kSignature.size();
  while (png.size() - offset >= 12) {
    const std::size_t length = (std::size_t{png[offset]} << 24) |
                               (std::size_t{png[offset + 1]} << 16) |
                               (std::size_t{png[offset + 2]} << 8) |
                               png[offset + 3];
    if (length > png.size() - offset - 12)
      throw std::runtime_error("malformed sample PNG");
    chunks.push_back(
        {std::string(reinterpret_cast<const char*>(png.data() + offset + 4), 4),
         png.subspan(offset + 8, length)});
    offset += 12 + length;
  }
  return chunks;
}

// The PNG with an eXIf chunk inserted before the chunk named `before`.
std::vector<std::uint8_t> WithExif(std::span<const std::uint8_t> png,
                                   std::string_view before,
                                   std::span<const std::uint8_t> exif) {
  std::vector<std::uint8_t> out(kSignature.begin(), kSignature.end());
  bool inserted = false;
  for (const auto& chunk : Chunks(png)) {
    if (!inserted && chunk.type == before) {
      AppendChunk(out, "eXIf", exif);
      inserted = true;
    }
    AppendChunk(out, chunk.type, chunk.data);
  }
  if (!inserted)
    throw std::runtime_error("sample PNG has no " + std::string(before));
  return out;
}

void CheckPngHasExifChunk() {
  const std::vector<std::uint8_t> ihdr{0, 0, 0, 1, 0, 0, 0, 1, 8, 2, 0, 0, 0};
  const std::vector<std::uint8_t> idat{1, 2, 3};
  const auto exif = ExifOrientation(1);
  const auto png = [&](std::initializer_list<std::string_view> types) {
    std::vector<std::uint8_t> out(kSignature.begin(), kSignature.end());
    for (const auto type : types) {
      if (type == "IHDR")
        AppendChunk(out, type, ihdr);
      else if (type == "eXIf")
        AppendChunk(out, type, exif);
      else if (type == "IDAT")
        AppendChunk(out, type, idat);
      else
        AppendChunk(out, type, {});
    }
    return out;
  };
  using unlimited_svg::PngHasExifChunk;
  Check(PngHasExifChunk(png({"IHDR", "eXIf", "IDAT", "IEND"})),
        "PngHasExifChunk: eXIf before IDAT");
  Check(PngHasExifChunk(png({"eXIf"})),
        "PngHasExifChunk: eXIf as the only chunk");
  Check(!PngHasExifChunk(png({"IHDR", "IDAT", "IEND"})),
        "PngHasExifChunk: no eXIf");
  Check(!PngHasExifChunk(png({"IHDR", "IDAT", "eXIf", "IEND"})),
        "PngHasExifChunk: eXIf after IDAT is not seen");
  auto unsigned_bytes = png({"IHDR", "eXIf", "IDAT", "IEND"});
  unsigned_bytes[0] = 0;
  Check(!PngHasExifChunk(unsigned_bytes), "PngHasExifChunk: no signature");
  Check(!PngHasExifChunk(std::span<const std::uint8_t>(kSignature)),
        "PngHasExifChunk: signature only");
  Check(!PngHasExifChunk({}), "PngHasExifChunk: empty");
  // A length past the end stops the walk before the eXIf that follows.
  auto malformed = png({"IHDR", "eXIf", "IDAT", "IEND"});
  malformed[8] = 0x7f;
  Check(!PngHasExifChunk(malformed), "PngHasExifChunk: malformed length");
  malformed[8] = 0xff;
  Check(!PngHasExifChunk(malformed), "PngHasExifChunk: length above 2^31");
  // A truncated eXIf chunk is not reported.
  auto truncated = png({"IHDR", "eXIf"});
  truncated.resize(truncated.size() - 5);
  Check(!PngHasExifChunk(truncated), "PngHasExifChunk: truncated eXIf");
}

template<typename Function>
void CheckThrowsInvalid(Function function, const std::string& name,
                        std::string_view message = {}) {
  try {
    function();
    Check(false, name + ": no exception");
  } catch (const std::invalid_argument& error) {
    Check(message.empty() || std::string_view(error.what()).find(message) !=
                                 std::string_view::npos,
          name + ": unexpected message: " + error.what());
  } catch (const std::exception& error) {
    Check(false, name + ": not std::invalid_argument: " + error.what());
  }
}

void CheckPrepareImageErrors(const std::filesystem::path& directory) {
  using unlimited_svg::PrepareImage;
  const std::string garbage = "this is not an image, only some text bytes";
  CheckThrowsInvalid(
      [&] {
        (void)PrepareImage(std::span<const std::uint8_t>(
            reinterpret_cast<const std::uint8_t*>(garbage.data()),
            garbage.size()));
      },
      "PrepareImage(garbage)",
      "unlimited-svg: the image could not be decoded: ");
  CheckThrowsInvalid([&] { (void)PrepareImage({}); }, "PrepareImage(empty)",
                     "unlimited-svg: the image could not be decoded: ");
  const auto diagram = ReadBytes(directory / "sample-diagram.png");
  const std::span<const std::uint8_t> half(diagram.data(), diagram.size() / 2);
  CheckThrowsInvalid([&] { (void)PrepareImage(half); },
                     "PrepareImage(truncated PNG)",
                     "unlimited-svg: the image could not be decoded: ");
  const std::span<const std::uint8_t> header_only(diagram.data(), 20);
  CheckThrowsInvalid([&] { (void)PrepareImage(header_only); },
                     "PrepareImage(PNG cut inside IHDR)",
                     "unlimited-svg: the image could not be decoded: ");

  // A transparent PNG with eXIf, before or after the image data, is refused:
  // the decoder would orient the colour but not the alpha.
  const auto logo = ReadBytes(directory / "sample-logo-rgba.png");
  const auto rgba = gufo::core::DecodeImageRgba(logo);
  bool transparent = false;
  for (std::size_t i = 3; i < rgba.rgba.size(); i += 4)
    transparent = transparent || rgba.rgba[i] != 255;
  Check(transparent, "sample-logo-rgba.png has transparent pixels");
  constexpr std::string_view kExifMessage =
      "unlimited-svg: a transparent PNG with EXIF metadata is not supported";
  const auto exif = ExifOrientation(1);
  CheckThrowsInvalid([&] { (void)PrepareImage(WithExif(logo, "IDAT", exif)); },
                     "PrepareImage(transparent PNG, eXIf before IDAT)",
                     kExifMessage);
  CheckThrowsInvalid([&] { (void)PrepareImage(WithExif(logo, "IEND", exif)); },
                     "PrepareImage(transparent PNG, eXIf after IDAT)",
                     kExifMessage);

  // An opaque PNG with eXIf is prepared in display orientation.
  const auto upright = unlimited_svg::PrepareImage(diagram);
  const auto same =
      unlimited_svg::PrepareImage(WithExif(diagram, "IDAT", exif));
  Check(same.pixels == upright.pixels,
        "PrepareImage(opaque PNG, orientation 1)");
  const auto rotated = unlimited_svg::PrepareImage(
      WithExif(diagram, "IDAT", ExifOrientation(6)));
  Check(rotated.source_width == upright.source_height &&
            rotated.source_height == upright.source_width &&
            rotated.content_width == upright.content_height &&
            rotated.content_height == upright.content_width &&
            rotated.content_x == upright.content_y,
        "PrepareImage(opaque PNG, orientation 6) is rotated");
}

void CheckPureHelpers() {
  // PixelDigest covers every pixel.
  unlimited_svg::PreparedImage image;
  image.pixels.assign(unlimited_svg::kImageSide * unlimited_svg::kImageSide * 3,
                      unlimited_svg::kPadGray);
  const auto digest = unlimited_svg::PixelDigest(image);
  image.pixels[image.pixels.size() / 2 + 1] ^= 1;
  Check(unlimited_svg::PixelDigest(image) != digest,
        "PixelDigest changes with one pixel");
  image.pixels.back() ^= 0x80;
  const auto last = unlimited_svg::PixelDigest(image);
  image.pixels.back() ^= 0x80;
  Check(last != unlimited_svg::PixelDigest(image),
        "PixelDigest covers the last byte");
  image.pixels.pop_back();
  CheckThrowsInvalid([&] { (void)unlimited_svg::PixelDigest(image); },
                     "PixelDigest(wrong size)");

  // CompositeOnWhite: DIV255 at the corners, and a size mismatch.
  const RgbImage two{2, 1, {0, 128, 255, 10, 20, 30}};
  const std::array<std::uint8_t, 2> alpha{0, 255};
  const auto composited = unlimited_svg::CompositeOnWhite(two, alpha);
  Check((composited.pixels ==
         std::vector<std::uint8_t>{255, 255, 255, 10, 20, 30}),
        "CompositeOnWhite at alpha 0 and 255");
  const std::array<std::uint8_t, 1> half_alpha{128};
  const auto mid = unlimited_svg::CompositeOnWhite(
      RgbImage{1, 1, {0, 100, 255}}, half_alpha);
  // DIV255(c * 128 + 255 * 127): 127, 177 (127 + 50.2 rounded), 255.
  Check((mid.pixels == std::vector<std::uint8_t>{127, 177, 255}),
        "CompositeOnWhite at alpha 128");
  CheckThrowsInvalid(
      [&] {
        (void)unlimited_svg::CompositeOnWhite(two, std::span(alpha).first(1));
      },
      "CompositeOnWhite(alpha size mismatch)");

  // ResizeBicubicPil keeps an image of the requested size and rejects sizes 0.
  const RgbImage four{2, 2, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}};
  Check(unlimited_svg::ResizeBicubicPil(four, 2, 2).pixels == four.pixels,
        "ResizeBicubicPil at the same size is a copy");
  CheckThrowsInvalid([&] { (void)unlimited_svg::ResizeBicubicPil(four, 0, 2); },
                     "ResizeBicubicPil(width 0)");
  CheckThrowsInvalid(
      [&] { (void)unlimited_svg::PadToSquare(RgbImage{2, 2, {1, 2, 3}}); },
      "PadToSquare(short buffer)");
  // A uniform image stays uniform through the 22-bit coefficients.
  const RgbImage flat{3, 5, std::vector<std::uint8_t>(3 * 5 * 3, 77)};
  const auto resized = unlimited_svg::ResizeBicubicPil(flat, 7, 2);
  Check(resized.width == 7 && resized.height == 2 &&
            std::all_of(resized.pixels.begin(), resized.pixels.end(),
                        [](std::uint8_t v) { return v == 77; }),
        "ResizeBicubicPil keeps a uniform image");
}

// A RIFF WEBP file of the given chunks, each padded to an even length.
std::vector<std::uint8_t> Riff(
    std::initializer_list<
        std::pair<std::string_view, std::vector<std::uint8_t>>>
        chunks) {
  std::vector<std::uint8_t> body{'W', 'E', 'B', 'P'};
  const auto le32 = [](std::vector<std::uint8_t>& out, std::uint32_t value) {
    for (int i = 0; i < 4; ++i)
      out.push_back(static_cast<std::uint8_t>(value >> (8 * i)));
  };
  for (const auto& [type, payload] : chunks) {
    body.insert(body.end(), type.begin(), type.end());
    le32(body, static_cast<std::uint32_t>(payload.size()));
    body.insert(body.end(), payload.begin(), payload.end());
    if (payload.size() & 1)
      body.push_back(0);
  }
  std::vector<std::uint8_t> out{'R', 'I', 'F', 'F'};
  le32(out, static_cast<std::uint32_t>(body.size()));
  out.insert(out.end(), body.begin(), body.end());
  return out;
}

// A TIFF block with one IFD entry (tag, type, count 1, value).
std::vector<std::uint8_t> Tiff(bool little, std::uint16_t type,
                               std::uint32_t value, std::uint16_t tag = 0x112) {
  std::vector<std::uint8_t> out;
  const auto put = [&](std::uint32_t number, int size) {
    for (int i = 0; i < size; ++i)
      out.push_back(static_cast<std::uint8_t>(
          number >> (8 * (little ? i : size - 1 - i))));
  };
  out.push_back(little ? 'I' : 'M');
  out.push_back(little ? 'I' : 'M');
  put(42, 2);
  put(8, 4);
  put(1, 2);
  put(tag, 2);
  put(type, 2);
  put(1, 4);
  if (type == 3) {
    put(value, 2);
    put(0, 2);
  } else {
    put(value, 4);
  }
  put(0, 4);
  return out;
}

void CheckWebpInspection() {
  using unlimited_svg::ExifOrientation;
  using unlimited_svg::InspectWebp;
  const std::vector<std::uint8_t> vp8(10, 0);
  const auto vp8l = [](bool alpha) {
    return std::vector<std::uint8_t>{
        0x2f, 0, 0, 0, static_cast<std::uint8_t>(alpha ? 0x10 : 0)};
  };
  const auto vp8x = [](std::uint8_t flags) {
    return std::vector<std::uint8_t>{flags, 0, 0, 0, 0, 0, 0, 0, 0, 0};
  };
  const auto check = [](const std::vector<std::uint8_t>& bytes, bool alpha,
                        bool exif, unsigned orientation,
                        const std::string& name) {
    const auto features = InspectWebp(bytes);
    Check(features && features->alpha == alpha && features->exif == exif &&
              features->orientation == orientation,
          "InspectWebp: " + name);
  };
  Check(!InspectWebp({}), "InspectWebp: empty is not WebP");
  auto not_webp = Riff({{"VP8 ", vp8}});
  not_webp[11] = 'X';
  Check(!InspectWebp(not_webp), "InspectWebp: RIFF without WEBP");
  check(Riff({{"VP8 ", vp8}}), false, false, 1, "lossy, simple");
  check(Riff({{"VP8L", vp8l(false)}}), false, false, 1, "lossless, opaque");
  check(Riff({{"VP8L", vp8l(true)}}), true, false, 1, "lossless, alpha bit");
  auto unsigned_vp8l = vp8l(true);
  unsigned_vp8l[0] = 0x2e;
  check(Riff({{"VP8L", unsigned_vp8l}}), false, false, 1,
        "lossless without its signature byte");
  check(Riff({{"VP8X", vp8x(0x10)}, {"VP8 ", vp8}}), true, false, 1,
        "VP8X alpha flag");
  check(Riff({{"VP8X", vp8x(0)}, {"ALPH", {1, 2, 3}}, {"VP8 ", vp8}}), true,
        false, 1, "ALPH chunk before the image");
  check(Riff({{"VP8X", vp8x(0)}, {"VP8 ", vp8}, {"ALPH", {1, 2, 3}}}), false,
        false, 1, "ALPH chunk after the image does not count");
  check(Riff({{"VP8X", vp8x(0x10)}, {"VP8L", vp8l(false)}}), false, false, 1,
        "VP8L alpha bit decides over the VP8X flag (libwebp)");
  check(Riff({{"VP8X", vp8x(0x08)}, {"VP8 ", vp8}, {"EXIF", Tiff(true, 3, 6)}}),
        false, true, 6, "EXIF orientation 6, little-endian SHORT");
  check(
      Riff({{"VP8X", vp8x(0x08)}, {"VP8 ", vp8}, {"EXIF", Tiff(false, 3, 3)}}),
      false, true, 3, "EXIF orientation 3, big-endian SHORT");
  check(Riff({{"VP8X", vp8x(0x08)}, {"VP8 ", vp8}, {"EXIF", Tiff(true, 4, 8)}}),
        false, true, 8, "EXIF orientation 8, LONG");
  check(Riff({{"VP8X", vp8x(0x08)}, {"VP8 ", vp8}, {"EXIF", Tiff(true, 3, 1)}}),
        false, true, 1, "EXIF orientation 1");
  auto prefixed = Tiff(true, 3, 5);
  prefixed.insert(prefixed.begin(), {'E', 'x', 'i', 'f', 0, 0});
  check(Riff({{"VP8X", vp8x(0x08)}, {"VP8 ", vp8}, {"EXIF", prefixed}}), false,
        true, 5, "EXIF with the Exif\\0\\0 prefix");
  check(Riff({{"VP8 ", std::vector<std::uint8_t>(11, 0)},
              {"EXIF", Tiff(true, 3, 6)}}),
        false, true, 6, "odd-sized chunk is padded");
  // A chunk that overruns the data ends the walk before the EXIF chunk.
  auto overrun = Riff({{"VP8 ", vp8}, {"EXIF", Tiff(true, 3, 6)}});
  overrun[16] = 0xff;
  check(overrun, false, false, 1, "overrunning chunk ends the walk");
  Check(ExifOrientation({}) == 1, "ExifOrientation: empty");
  Check(ExifOrientation(Tiff(true, 3, 9)) == 1,
        "ExifOrientation: 9 is out of range");
  Check(ExifOrientation(Tiff(true, 3, 0)) == 1, "ExifOrientation: 0");
  Check(ExifOrientation(Tiff(true, 3, 6, 0x110)) == 1,
        "ExifOrientation: another tag");
  Check(ExifOrientation(Tiff(true, 7, 6)) == 1,
        "ExifOrientation: type UNDEFINED");
  auto bad_magic = Tiff(true, 3, 6);
  bad_magic[2] = 43;
  Check(ExifOrientation(bad_magic) == 1, "ExifOrientation: bad magic");
  auto many = Tiff(true, 3, 6);
  many[8] = 200;  // entry count past the end
  Check(ExifOrientation(many) == 1, "ExifOrientation: count past the end");
}

// The WebP files of tests/fixtures (tools/reference/make_webp_fixtures.py):
// opaque ones are prepared, those declaring alpha or an orientation refused.
void CheckWebpFiles(const std::filesystem::path& directory) {
  using unlimited_svg::InspectWebp;
  using unlimited_svg::PrepareImage;
  for (const auto* name :
       {"webp-opaque-lossless.webp", "webp-opaque-lossy.webp",
        "webp-exif-orientation-1.webp"}) {
    try {
      const auto bytes = ReadBytes(directory / name);
      const auto prepared = PrepareImage(bytes);
      Check(prepared.source_width == 6 && prepared.source_height == 4,
            std::string(name) + ": source 6x4");
    } catch (const std::exception& error) {
      Check(false, std::string(name) + ": " + error.what());
    }
  }
  const auto alpha = ReadBytes(directory / "webp-alpha-lossless.webp");
  Check(InspectWebp(alpha) && InspectWebp(alpha)->alpha,
        "webp-alpha-lossless.webp declares alpha");
  CheckThrowsInvalid([&] { (void)PrepareImage(alpha); },
                     "PrepareImage(webp-alpha-lossless.webp)",
                     "unlimited-svg: a WebP image with an alpha channel is "
                     "not supported");
  const auto lossy = ReadBytes(directory / "webp-alpha-lossy.webp");
  Check(InspectWebp(lossy) && InspectWebp(lossy)->alpha,
        "webp-alpha-lossy.webp declares alpha");
  CheckThrowsInvalid([&] { (void)PrepareImage(lossy); },
                     "PrepareImage(webp-alpha-lossy.webp)",
                     "unlimited-svg: a WebP image with an alpha channel is "
                     "not supported");
  const auto turned = ReadBytes(directory / "webp-exif-orientation-6.webp");
  Check(InspectWebp(turned) && InspectWebp(turned)->orientation == 6,
        "webp-exif-orientation-6.webp has orientation 6");
  CheckThrowsInvalid([&] { (void)PrepareImage(turned); },
                     "PrepareImage(webp-exif-orientation-6.webp)",
                     "unlimited-svg: a WebP image with an EXIF orientation is "
                     "not supported");
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 3) {
    std::cerr << "usage: unlimited_svg_image_test <preprocess_cases.json> "
                 "<fixtures dir>\n";
    return 1;
  }
  try {
    const auto text = ReadBytes(argv[1]);
    const auto fixture = gufo::json::parse(std::string_view(
        reinterpret_cast<const char*>(text.data()), text.size()));
    Check(fixture.member_str("preprocessing_version") ==
              unlimited_svg::kPreprocessingVersion,
          "fixture preprocessing_version");
    CheckRoundHalfEven();
    CheckPngHasExifChunk();
    CheckPureHelpers();
    CheckCases(fixture);
    CheckSamples(fixture, argv[2]);
    CheckPrepareImageErrors(argv[2]);
    CheckWebpInspection();
    CheckWebpFiles(argv[2]);
  } catch (const std::exception& error) {
    std::cerr << "FAIL " << error.what() << "\n";
    return 1;
  }
  if (failures != 0) {
    std::cerr << failures << " check(s) failed\n";
    return 1;
  }
  std::cout << "image: all checks passed\n";
  return 0;
}
