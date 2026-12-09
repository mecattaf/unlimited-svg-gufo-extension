// unlimited_svg_position_tables_test [--from-env VAR | MODEL_DIR] <position_tables.json>
//
// Regenerates the synthetic cases of tests/fixtures/position_tables.json with
// the LCG of tools/reference/fixtures_image.py and checks ResizeBicubicAntialias
// and InterpolateLinear within 1 FP32 ulp of CPU torch; checks
// BuildVisionTables on fake tensors. With a model directory (given, or named
// by the environment variable VAR) it also builds the real tables through
// ModelFiles and checks the sampled BF16 values within 1 BF16 ulp of torch and
// at least 99.5 % identical. Without one it says so and still returns 0.
#include "unlimited_svg/model_files.hpp"
#include "unlimited_svg/position_tables.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <functional>
#include <gufo/ext/json.hpp>
#include <iostream>
#include <iterator>
#include <map>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "unlimited_svg/bf16.hpp"

namespace {

int failures = 0;

void Check(bool condition, const std::string& what) {
  if (!condition) {
    ++failures;
    std::cerr << "FAIL " << what << "\n";
  }
}

std::string ReadText(const char* path) {
  std::ifstream in(path, std::ios::binary);
  if (!in)
    throw std::runtime_error(std::string("cannot open ") + path);
  return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

std::vector<std::size_t> Sizes(const gufo::json::Value& entry, const std::string& key) {
  const auto* member = entry.find(key);
  if (member == nullptr || !member->is_array())
    throw std::runtime_error("fixture member " + key + " is missing");
  std::vector<std::size_t> sizes;
  for (const auto& item : member->items()) {
    if (!item.is_number())
      throw std::runtime_error("fixture member " + key + " is not a size list");
    sizes.push_back(item.as_size());
  }
  return sizes;
}

// Fixture values: LCG states after each step, (x >> 8) * 2^-23 - 1, exact.
std::vector<float> TableValues(std::uint32_t seed, std::size_t count) {
  std::vector<float> values(count);
  std::uint32_t state = seed;
  for (auto& value : values) {
    state = state * 1664525U + 1013904223U;
    value = static_cast<float>(static_cast<double>(state >> 8) * 0x1p-23 - 1.0);
  }
  return values;
}

std::uint32_t Bits(float value) {
  std::uint32_t bits;
  std::memcpy(&bits, &value, sizeof bits);
  return bits;
}

// Distance in units in the last place between two finite values, with -0 = +0.
std::int64_t UlpF32(float a, float b) {
  const auto ordered = [](float value) {
    const auto bits = static_cast<std::int64_t>(Bits(value));
    return (bits & 0x80000000) != 0 ? -(bits & 0x7fffffff) : bits;
  };
  return std::abs(ordered(a) - ordered(b));
}

std::int64_t UlpBf16(std::uint16_t a, std::uint16_t b) {
  const auto ordered = [](std::uint16_t bits) {
    const auto value = static_cast<std::int64_t>(bits);
    return (value & 0x8000) != 0 ? -(value & 0x7fff) : value;
  };
  return std::abs(ordered(a) - ordered(b));
}

std::vector<std::uint32_t> ParseHex32(const std::string& text) {
  if (text.size() % 8 != 0)
    throw std::runtime_error("expect_f32 is not a list of 8-digit words");
  std::vector<std::uint32_t> words(text.size() / 8);
  for (std::size_t i = 0; i < words.size(); ++i) {
    std::uint32_t word = 0;
    for (std::size_t d = 0; d < 8; ++d) {
      const char c = text[i * 8 + d];
      std::uint32_t digit;
      if (c >= '0' && c <= '9')
        digit = static_cast<std::uint32_t>(c - '0');
      else if (c >= 'a' && c <= 'f')
        digit = static_cast<std::uint32_t>(c - 'a' + 10);
      else
        throw std::runtime_error("expect_f32 has a non-hex digit");
      word = (word << 4) | digit;
    }
    words[i] = word;
  }
  return words;
}

void CheckSyntheticCases(const gufo::json::Value& fixture) {
  const auto* cases = fixture.find("cases");
  if (cases == nullptr || !cases->is_array() || cases->items().empty())
    throw std::runtime_error("fixture has no cases");
  for (const auto& entry : cases->items()) {
    const std::string name = entry.member_str("name");
    const std::string kind = entry.member_str("kind");
    const auto source_shape = Sizes(entry, "source");
    const auto size = Sizes(entry, "size");
    std::size_t count = 1;
    for (const auto dimension : source_shape)
      count *= dimension;
    const auto source =
        TableValues(static_cast<std::uint32_t>(entry.member_size("seed")), count);
    std::vector<float> result;
    if (kind == "bicubic_aa" && source_shape.size() == 3 && size.size() == 2) {
      result = unlimited_svg::ResizeBicubicAntialias(source, source_shape[0],
                                                     source_shape[1], source_shape[2],
                                                     size[0], size[1]);
    } else if (kind == "linear" && source_shape.size() == 2 && size.size() == 1) {
      result = unlimited_svg::InterpolateLinear(source, source_shape[0],
                                                source_shape[1], size[0]);
    } else {
      throw std::runtime_error(name + ": unknown case kind " + kind);
    }
    const auto expected = ParseHex32(entry.member_str("expect_f32"));
    if (result.size() != expected.size()) {
      Check(false, name + ": " + std::to_string(result.size()) + " values, fixture has " +
                       std::to_string(expected.size()));
      continue;
    }
    std::int64_t worst = 0;
    std::size_t identical = 0;
    for (std::size_t i = 0; i < result.size(); ++i) {
      float want;
      std::memcpy(&want, &expected[i], sizeof want);
      const auto distance = UlpF32(result[i], want);
      worst = std::max(worst, distance);
      identical += distance == 0 ? 1 : 0;
    }
    Check(worst <= 1, name + ": max " + std::to_string(worst) + " FP32 ulp");
    std::cout << "case " << name << ": max " << worst << " ulp, " << identical << "/"
              << result.size() << " identical\n";
  }
}

template <typename Exception, typename Function>
void CheckThrows(Function function, const std::string& name,
                 std::string_view message = {}) {
  try {
    function();
    Check(false, name + ": no exception");
  } catch (const Exception& error) {
    Check(message.empty() ||
              std::string_view(error.what()).find(message) != std::string_view::npos,
          name + ": unexpected message: " + error.what());
  } catch (const std::exception& error) {
    Check(false, name + ": wrong exception type: " + error.what());
  }
}

void CheckArguments() {
  using unlimited_svg::InterpolateLinear;
  using unlimited_svg::ResizeBicubicAntialias;
  const std::vector<float> four(4, 1.0F);
  CheckThrows<std::invalid_argument>(
      [&] { (void)ResizeBicubicAntialias(four, 2, 2, 2, 4, 4); },
      "ResizeBicubicAntialias(short source)");
  CheckThrows<std::invalid_argument>(
      [&] { (void)ResizeBicubicAntialias(four, 2, 2, 1, 0, 4); },
      "ResizeBicubicAntialias(height 0)");
  CheckThrows<std::invalid_argument>([&] { (void)InterpolateLinear(four, 3, 1, 5); },
                                     "InterpolateLinear(short table)");
  CheckThrows<std::invalid_argument>([&] { (void)InterpolateLinear(four, 4, 1, 0); },
                                     "InterpolateLinear(length 0)");
  // Equal sizes leave the values unchanged.
  const auto values = TableValues(7, 6 * 5 * 3);
  Check(ResizeBicubicAntialias(values, 6, 5, 3, 6, 5) == values,
        "ResizeBicubicAntialias at the same size");
  Check(InterpolateLinear(values, 30, 3, 30) == values, "InterpolateLinear at the same length");
  // A constant table stays constant up to rounding (the weights are
  // normalised), for upsampling and for downsampling.
  const std::vector<float> constant(12 * 10 * 2, 0.75F);
  for (const auto& [height, width] :
       {std::array<std::size_t, 2>{24, 20}, std::array<std::size_t, 2>{5, 3}}) {
    const auto resized = ResizeBicubicAntialias(constant, 12, 10, 2, height, width);
    Check(resized.size() == height * width * 2 &&
              std::all_of(resized.begin(), resized.end(),
                          [](float v) { return UlpF32(v, 0.75F) <= 16; }),
          "ResizeBicubicAntialias keeps a constant table at " + std::to_string(height) +
              "x" + std::to_string(width));
  }
}

// Fake BF16 tensors of the model's shapes; `edit` may change one entry.
struct FakeTensor {
  gufo::safetensors::Dtype dtype{gufo::safetensors::Dtype::kBF16};
  std::vector<std::uint64_t> shape;
  std::vector<std::byte> bytes;
};

const char* const kSamName = "model.sam_model.pos_embed";
const char* const kClipName = "model.vision_model.embeddings.position_embedding.weight";

std::map<std::string, FakeTensor, std::less<>> FakeModel() {
  std::map<std::string, FakeTensor, std::less<>> tensors;
  const auto add = [&](const std::string& name, std::vector<std::uint64_t> shape) {
    std::size_t count = 1;
    for (const auto dimension : shape)
      count *= dimension;
    tensors[name] = FakeTensor{gufo::safetensors::Dtype::kBF16, std::move(shape),
                               std::vector<std::byte>(count * 2)};
  };
  add(kSamName, {1, 64, 64, 768});
  for (const int block : {2, 5, 8, 11})
    for (const char axis : {'h', 'w'})
      add("model.sam_model.blocks." + std::to_string(block) + ".attn.rel_pos_" + axis,
          {127, 64});
  add(kClipName, {257, 1024});
  // Row 0 of the CLIP table (the class position) holds distinct values.
  auto& clip = tensors[kClipName].bytes;
  for (std::size_t c = 0; c < 1024; ++c) {
    const auto bits = static_cast<std::uint16_t>(0x3f80 + c);
    clip[2 * c] = static_cast<std::byte>(bits & 0xff);
    clip[2 * c + 1] = static_cast<std::byte>(bits >> 8);
  }
  return tensors;
}

unlimited_svg::TensorLookup Lookup(
    const std::map<std::string, FakeTensor, std::less<>>& tensors) {
  return [&tensors](std::string_view name) {
    const auto found = tensors.find(name);
    if (found == tensors.end())
      throw std::invalid_argument("missing model tensor " + std::string(name));
    return unlimited_svg::TensorView{found->second.dtype, found->second.shape,
                                     found->second.bytes};
  };
}

void CheckFakeModel() {
  {
    const auto tensors = FakeModel();
    const auto tables = unlimited_svg::BuildVisionTables(Lookup(tensors));
    Check(tables.sam_positions.size() == 16384 * 768, "sam_positions size");
    Check(std::all_of(tables.sam_positions.begin(), tables.sam_positions.end(),
                      [](std::uint16_t v) { return v == 0; }),
          "sam_positions of a zero table are zero");
    for (std::size_t i = 0; i < 4; ++i)
      Check(tables.global_rel_h[i].size() == 255 * 64 &&
                tables.global_rel_w[i].size() == 255 * 64,
            "global table " + std::to_string(i) + " size");
    Check(tables.clip_positions.size() == 1025 * 1024, "clip_positions size");
    bool row0 = tables.clip_positions.size() == 1025 * 1024;
    for (std::size_t c = 0; row0 && c < 1024; ++c)
      row0 = tables.clip_positions[c] == static_cast<std::uint16_t>(0x3f80 + c);
    Check(row0, "clip_positions row 0 is the class position, unchanged");
    Check(tables.clip_positions.size() == 1025 * 1024 &&
              std::all_of(tables.clip_positions.begin() + 1024, tables.clip_positions.end(),
                          [](std::uint16_t v) { return v == 0; }),
          "clip_positions rows 1.. come from the zero grid");
  }
  const auto expect_error = [](const std::string& tensor, const auto& edit,
                               const std::string& what) {
    auto tensors = FakeModel();
    edit(tensors.at(tensor));
    CheckThrows<std::runtime_error>(
        [&] { (void)unlimited_svg::BuildVisionTables(Lookup(tensors)); },
        "BuildVisionTables(" + what + ")", tensor);
  };
  expect_error(kSamName, [](FakeTensor& t) { t.dtype = gufo::safetensors::Dtype::kF16; },
               "F16 SAM positions");
  expect_error(kSamName, [](FakeTensor& t) { t.shape = {64, 64, 768}; },
               "SAM positions without the batch axis");
  expect_error("model.sam_model.blocks.5.attn.rel_pos_h",
               [](FakeTensor& t) {
                 t.shape = {27, 64};
                 t.bytes.resize(27 * 64 * 2);
               },
               "window-sized global table");
  expect_error("model.sam_model.blocks.11.attn.rel_pos_w",
               [](FakeTensor& t) { t.dtype = gufo::safetensors::Dtype::kF32; },
               "F32 global table");
  expect_error(kClipName, [](FakeTensor& t) { t.bytes.pop_back(); },
               "CLIP positions one byte short");
  expect_error(kClipName, [](FakeTensor& t) { t.shape = {1024, 257}; },
               "transposed CLIP positions");
}

const std::vector<std::uint16_t>* TableByName(const unlimited_svg::VisionTables& tables,
                                              const std::string& name) {
  if (name == "sam_positions")
    return &tables.sam_positions;
  if (name == "clip_positions")
    return &tables.clip_positions;
  for (std::size_t i = 0; i < 4; ++i) {
    if (name == "global_rel_h." + std::to_string(i))
      return &tables.global_rel_h[i];
    if (name == "global_rel_w." + std::to_string(i))
      return &tables.global_rel_w[i];
  }
  return nullptr;
}

void CheckModel(const gufo::json::Value& fixture, const char* directory) {
  const auto* model = fixture.find("model");
  const auto* entries = model == nullptr ? nullptr : model->find("tables");
  if (entries == nullptr || !entries->is_array() || entries->items().size() != 10)
    throw std::runtime_error("fixture has no model section with 10 tables");
  const unlimited_svg::ModelFiles files(directory);
  const auto tables = unlimited_svg::BuildVisionTables(files.Lookup());
  std::size_t total = 0;
  std::size_t identical = 0;
  for (const auto& entry : entries->items()) {
    const std::string name = entry.member_str("name");
    const auto* table = TableByName(tables, name);
    if (table == nullptr)
      throw std::runtime_error("fixture names an unknown table " + name);
    Check(table->size() == entry.member_size("rows") * entry.member_size("width"),
          name + ": table size");
    const auto* samples = entry.find("samples");
    if (samples == nullptr || !samples->is_array() || samples->items().empty())
      throw std::runtime_error(name + ": no samples");
    std::int64_t worst = 0;
    std::size_t same = 0;
    for (const auto& sample : samples->items()) {
      if (!sample.is_array() || sample.items().size() != 2)
        throw std::runtime_error(name + ": malformed sample");
      const std::size_t index = sample.items()[0].as_size();
      const auto bits = static_cast<std::uint16_t>(sample.items()[1].as_size());
      if (index >= table->size()) {
        Check(false, name + ": sample index " + std::to_string(index) + " out of range");
        continue;
      }
      const auto distance = UlpBf16((*table)[index], bits);
      worst = std::max(worst, distance);
      same += distance == 0 ? 1 : 0;
      ++total;
    }
    identical += same;
    Check(worst <= 1, name + ": max " + std::to_string(worst) + " BF16 ulp");
    std::cout << "model " << name << ": " << same << "/" << samples->items().size()
              << " identical, max " << worst << " BF16 ulp\n";
  }
  // At least 99.5 % identical (plan section 3.2).
  Check(identical * 1000 >= total * 995, "model samples: " + std::to_string(identical) +
                                             "/" + std::to_string(total) + " identical");
}

}  // namespace

int main(int argc, char** argv) {
  const char* model = nullptr;
  const char* fixture_path = nullptr;
  std::string source;
  if (argc == 4 && std::string_view(argv[1]) == "--from-env") {
    model = std::getenv(argv[2]);
    source = std::string("$") + argv[2];
    fixture_path = argv[3];
  } else if (argc == 3) {
    model = argv[1];
    source = "the command line";
    fixture_path = argv[2];
  } else if (argc == 2) {
    fixture_path = argv[1];
  } else {
    std::cerr << "usage: unlimited_svg_position_tables_test [--from-env VAR | MODEL_DIR] "
                 "<position_tables.json>\n";
    return 1;
  }
  if (model != nullptr && *model == '\0')
    model = nullptr;
  try {
    const auto text = ReadText(fixture_path);
    const auto fixture = gufo::json::parse(text);
    CheckArguments();
    CheckSyntheticCases(fixture);
    CheckFakeModel();
    if (model != nullptr) {
      CheckModel(fixture, model);
    } else {
      std::cout << "position_tables: no model directory"
                << (source.empty() ? std::string() : " in " + source)
                << "; the real tables were not checked\n";
    }
  } catch (const std::exception& error) {
    std::cerr << "FAIL " << error.what() << "\n";
    return 1;
  }
  if (failures != 0) {
    std::cerr << failures << " check(s) failed\n";
    return 1;
  }
  std::cout << "position_tables: all checks passed\n";
  return 0;
}
