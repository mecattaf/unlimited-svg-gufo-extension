// GPU unit tests of the vision kernels (plan section 6, P3): each kernel on a
// tiny input against a host formula with the documented rounding points.
#include "unlimited_svg/vision_ops.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "unlimited_svg/bf16.hpp"
#include "unlimited_svg/model_config.hpp"
#include "unlimited_svg/native_ops.hpp"

namespace {

namespace native = unlimited_svg::native;
using native::DeviceBuffer;
using Bf16 = std::uint16_t;

float Read(Bf16 value) {
  return unlimited_svg::Bf16ToFloat(value);
}
Bf16 Round(float value) {
  return unlimited_svg::RoundToBf16(value);
}
float Rounded(float value) {
  return Read(Round(value));
}

template<typename T>
DeviceBuffer Upload(const std::vector<T>& values) {
  DeviceBuffer result;
  result.Upload(std::as_bytes(std::span(values)));
  return result;
}
template<typename T>
std::vector<T> Readback(const DeviceBuffer& buffer, std::size_t count) {
  std::vector<T> result(count);
  native::Check(hipDeviceSynchronize(), "finish vision kernel");
  native::Check(hipMemcpy(result.data(), buffer.data(), count * sizeof(T),
                          hipMemcpyDeviceToHost),
                "read vision test output");
  return result;
}
void Require(bool condition, const std::string& message) {
  if (!condition)
    throw std::runtime_error(message);
}

// Deterministic values: x = x * 1664525 + 1013904223 (mod 2^32).
struct Lcg {
  std::uint32_t state;
  std::uint32_t Next() {
    state = state * 1664525U + 1013904223U;
    return state;
  }
  // A short dyadic value in [-2, 2) with at most 8 significant bits, so it
  // is exactly a BF16 value and products of two are exact in FP32.
  float Dyadic() { return float(int(Next() >> 24) - 128) / 64.F; }
  // An arbitrary BF16 value of moderate magnitude.
  Bf16 Bits(float scale) {
    return Round((float(Next() >> 8) / 16777216.F - 0.5F) * scale);
  }
};

// Distance in BF16 steps between two finite values (adjacent values: 1).
long Steps(Bf16 a, Bf16 b) {
  const auto ordered = [](Bf16 bits) {
    return (bits & 0x8000U) ? -long(bits & 0x7fffU) : long(bits);
  };
  return std::labs(ordered(a) - ordered(b));
}

void Patchify() {
  constexpr std::size_t side = unlimited_svg::kImageSide, patch = 16;
  constexpr std::size_t grid = side / patch, width = 3 * patch * patch;
  std::vector<std::uint8_t> pixels(side * side * 3);
  for (std::size_t y = 0; y < side; ++y)
    for (std::size_t x = 0; x < side; ++x)
      for (std::size_t c = 0; c < 3; ++c)
        pixels[(y * side + x) * 3 + c] = static_cast<std::uint8_t>(
            (y * 7 + x * 13 + c * 101 + (y * x) % 251) & 255U);
  std::vector<Bf16> lut(256);
  for (std::size_t v = 0; v < lut.size(); ++v)
    lut[v] = Round((float(v) / 255.F - 0.5F) / 0.5F);
  Require(lut[127] == 0xbb81U, "pixel table: 127 must map to 0xbb81");
  const auto pixels_gpu = Upload(pixels), lut_gpu = Upload(lut);
  DeviceBuffer patches(grid * grid * width * sizeof(Bf16));
  native::Patchify(static_cast<const std::uint8_t*>(pixels_gpu.data()),
                   lut_gpu.data(), patches.data(), nullptr);
  const auto actual = Readback<Bf16>(patches, grid * grid * width);
  for (std::size_t token = 0; token < grid * grid; ++token)
    for (std::size_t c = 0; c < 3; ++c)
      for (std::size_t kh = 0; kh < patch; ++kh)
        for (std::size_t kw = 0; kw < patch; ++kw) {
          const auto y = (token / grid) * patch + kh;
          const auto x = (token % grid) * patch + kw;
          const auto column = c * patch * patch + kh * patch + kw;
          if (actual[token * width + column] !=
              lut[pixels[(y * side + x) * 3 + c]])
            throw std::runtime_error("Patchify mismatch at token " +
                                     std::to_string(token) + " column " +
                                     std::to_string(column));
        }
}

// Grid 5, window 3: padded to 6, 2x2 windows, width 4.
void Windows() {
  constexpr std::size_t grid = 5, window = 3, per_side = 2, width = 4;
  std::vector<Bf16> tokens(grid * grid * width);
  for (std::size_t i = 0; i < tokens.size(); ++i)
    tokens[i] = Round(float(i + 1));
  const auto tokens_gpu = Upload(tokens);
  const auto window_values = per_side * per_side * window * window * width;
  DeviceBuffer windows(window_values * sizeof(Bf16));
  native::Check(hipMemset(windows.data(), 0x5a, windows.size()),
                "fill window output");
  native::WindowPartition(tokens_gpu.data(), windows.data(), grid, window,
                          per_side, width, nullptr);
  const auto actual = Readback<Bf16>(windows, window_values);
  std::size_t padded = 0;
  for (std::size_t w = 0; w < per_side * per_side; ++w)
    for (std::size_t p = 0; p < window * window; ++p)
      for (std::size_t c = 0; c < width; ++c) {
        const auto y = (w / per_side) * window + p / window;
        const auto x = (w % per_side) * window + p % window;
        const bool inside = y < grid && x < grid;
        padded += !inside;
        const Bf16 expected = inside ? tokens[(y * grid + x) * width + c] : 0;
        Require(actual[(w * window * window + p) * width + c] == expected,
                "WindowPartition mismatch at window " + std::to_string(w) +
                    " position " + std::to_string(p));
      }
  Require(padded == (36 - 25) * width, "WindowPartition padding count");
  DeviceBuffer restored(tokens.size() * sizeof(Bf16));
  native::WindowUnpartition(windows.data(), restored.data(), grid, window,
                            per_side, width, nullptr);
  Require(Readback<Bf16>(restored, tokens.size()) == tokens,
          "WindowUnpartition does not invert WindowPartition");
}

// side 3, 2 heads, head_dim 4, batch 2; qkv tokens of width 24 (q, k, v).
void RelPosTerms() {
  constexpr std::size_t side = 3, heads = 2, dim = 4, batch = 2;
  constexpr std::size_t positions = side * side, token_width = 3 * heads * dim;
  Lcg random{7};
  std::vector<Bf16> qkv(batch * positions * token_width);
  for (auto& value : qkv)
    value = Round(random.Dyadic());
  std::vector<Bf16> table_h((2 * side - 1) * dim), table_w(table_h.size());
  for (auto& value : table_h)
    value = Round(random.Dyadic());
  for (auto& value : table_w)
    value = Round(random.Dyadic());
  const auto qkv_gpu = Upload(qkv), h_gpu = Upload(table_h),
             w_gpu = Upload(table_w);
  const auto count = heads * batch * positions * side;
  DeviceBuffer rel_h(count * sizeof(Bf16)), rel_w(count * sizeof(Bf16));
  native::RelPosTerms(qkv_gpu.data(), token_width, h_gpu.data(), w_gpu.data(),
                      rel_h.data(), rel_w.data(), batch, heads, side, dim,
                      nullptr);
  const auto actual_h = Readback<Bf16>(rel_h, count);
  const auto actual_w = Readback<Bf16>(rel_w, count);
  for (std::size_t head = 0; head < heads; ++head)
    for (std::size_t b = 0; b < batch; ++b)
      for (std::size_t q = 0; q < positions; ++q)
        for (std::size_t k = 0; k < side; ++k) {
          float sum_h = 0.F, sum_w = 0.F;
          for (std::size_t c = 0; c < dim; ++c) {
            const float value =
                Read(qkv[(b * positions + q) * token_width + head * dim + c]);
            sum_h += value * Read(table_h[(q / side + side - 1 - k) * dim + c]);
            sum_w += value * Read(table_w[(q % side + side - 1 - k) * dim + c]);
          }
          const auto i = ((head * batch + b) * positions + q) * side + k;
          Require(actual_h[i] == Round(sum_h) && actual_w[i] == Round(sum_w),
                  "RelPosTerms mismatch at head " + std::to_string(head) +
                      " batch " + std::to_string(b) + " query " +
                      std::to_string(q) + " k " + std::to_string(k));
        }
}

// Host statement of BiasSoftmax: the logits exactly as the kernel forms
// them, then softmax in double.
std::vector<float> HostSoftmax(const std::vector<float>& scores,
                               const std::vector<Bf16>* rel_h,
                               const std::vector<Bf16>* rel_w, std::size_t row,
                               std::size_t keys, std::size_t side,
                               float scale) {
  std::vector<float> logits(keys);
  for (std::size_t k = 0; k < keys; ++k) {
    volatile float scaled = scores[row * keys + k] * scale;
    float value = scaled;
    if (rel_h)
      value += Rounded(Read((*rel_h)[row * side + k / side]) +
                       Read((*rel_w)[row * side + k % side]));
    logits[k] = value;
  }
  const float maximum = *std::max_element(logits.begin(), logits.end());
  double sum = 0.;
  for (const auto value : logits)
    sum += std::exp(double(value) - double(maximum));
  std::vector<float> result(keys);
  for (std::size_t k = 0; k < keys; ++k)
    result[k] = float(std::exp(double(logits[k]) - double(maximum)) / sum);
  return result;
}

void CheckSoftmax(const std::vector<Bf16>& actual,
                  const std::vector<float>& scores,
                  const std::vector<Bf16>* rel_h,
                  const std::vector<Bf16>* rel_w, std::size_t rows,
                  std::size_t keys, std::size_t side, float scale,
                  const char* name) {
  for (std::size_t row = 0; row < rows; ++row) {
    const auto expected =
        HostSoftmax(scores, rel_h, rel_w, row, keys, side, scale);
    double sum = 0.;
    for (std::size_t k = 0; k < keys; ++k) {
      const auto value = actual[row * keys + k];
      sum += Read(value);
      Require(Steps(value, Round(expected[k])) <= 1,
              std::string(name) +
                  " differs from the host softmax by more "
                  "than one BF16 step at row " +
                  std::to_string(row) + " key " + std::to_string(k));
    }
    Require(std::fabs(sum - 1.) <= 1. / 256.,
            std::string(name) + " row does not sum to 1 within BF16 rounding");
  }
}

void BiasSoftmax() {
  Lcg random{11};
  // With bias: side 3 (9 keys), 4 rows; one row is dominated by one score.
  {
    constexpr std::size_t side = 3, keys = side * side, rows = 4;
    constexpr float scale = 0.125F;
    std::vector<float> scores(rows * keys);
    for (auto& value : scores)
      value = random.Dyadic() * 4.F;
    scores[3 * keys + 5] = 400.F;  // dominant: 50 after scaling
    std::vector<Bf16> rel_h(rows * side), rel_w(rows * side);
    for (auto& value : rel_h)
      value = Round(random.Dyadic());
    for (auto& value : rel_w)
      value = Round(random.Dyadic());
    // A bias sum that is a BF16 tie: 1 + 2^-8 rounds to 1.
    rel_h[0] = Round(1.F);
    rel_w[0] = Round(0.00390625F);
    const auto scores_gpu = Upload(scores), h_gpu = Upload(rel_h),
               w_gpu = Upload(rel_w);
    DeviceBuffer probabilities(rows * keys * sizeof(Bf16));
    native::BiasSoftmax(static_cast<const float*>(scores_gpu.data()),
                        h_gpu.data(), w_gpu.data(), probabilities.data(), rows,
                        keys, side, scale, nullptr);
    const auto actual = Readback<Bf16>(probabilities, rows * keys);
    CheckSoftmax(actual, scores, &rel_h, &rel_w, rows, keys, side, scale,
                 "BiasSoftmax with bias");
    Require(actual[3 * keys + 5] == Round(1.F),
            "BiasSoftmax dominant key is not 1");
    for (std::size_t k = 0; k < keys; ++k)
      if (k != 5)
        Require(Read(actual[3 * keys + k]) < 1e-6F,
                "BiasSoftmax dominated key is not negligible");
  }
  // Without bias: 1025 keys (CLIP's width), 3 rows.
  {
    constexpr std::size_t keys = 1025, rows = 3;
    constexpr float scale = 0.125F;
    std::vector<float> scores(rows * keys);
    for (auto& value : scores)
      value = random.Dyadic() * 8.F;
    const auto scores_gpu = Upload(scores);
    DeviceBuffer probabilities(rows * keys * sizeof(Bf16));
    native::BiasSoftmax(static_cast<const float*>(scores_gpu.data()), nullptr,
                        nullptr, probabilities.data(), rows, keys, 0, scale,
                        nullptr);
    CheckSoftmax(Readback<Bf16>(probabilities, rows * keys), scores, nullptr,
                 nullptr, rows, keys, 0, scale, "BiasSoftmax without bias");
  }
}

// 4x4x2 input, stride 1 (4x4 output) and stride 2 (2x2 output).
void Im2Col() {
  constexpr std::size_t height = 4, width = 4, channels = 2;
  std::vector<Bf16> input(height * width * channels);
  for (std::size_t y = 0; y < height; ++y)
    for (std::size_t x = 0; x < width; ++x)
      for (std::size_t c = 0; c < channels; ++c)
        input[(y * width + x) * channels + c] =
            Round(float(y * 16 + x * 2 + c + 1));
  const auto input_gpu = Upload(input);
  for (const std::size_t stride : {std::size_t{1}, std::size_t{2}}) {
    const auto out_h = (height - 1) / stride + 1,
               out_w = (width - 1) / stride + 1;
    const auto count = out_h * out_w * channels * 9;
    DeviceBuffer columns(count * sizeof(Bf16));
    native::Check(hipMemset(columns.data(), 0x5a, columns.size()),
                  "fill im2col output");
    native::Im2Col3x3(input_gpu.data(), columns.data(), height, width, channels,
                      stride, nullptr);
    const auto actual = Readback<Bf16>(columns, count);
    for (std::size_t oy = 0; oy < out_h; ++oy)
      for (std::size_t ox = 0; ox < out_w; ++ox)
        for (std::size_t c = 0; c < channels; ++c)
          for (std::size_t kh = 0; kh < 3; ++kh)
            for (std::size_t kw = 0; kw < 3; ++kw) {
              const long y = long(oy * stride + kh) - 1;
              const long x = long(ox * stride + kw) - 1;
              const bool inside =
                  y >= 0 && x >= 0 && y < long(height) && x < long(width);
              const Bf16 expected =
                  inside ? input[(std::size_t(y) * width + std::size_t(x)) *
                                     channels +
                                 c]
                         : 0;
              const auto column = (c * 3 + kh) * 3 + kw;
              Require(
                  actual[(oy * out_w + ox) * channels * 9 + column] == expected,
                  "Im2Col3x3 mismatch at stride " + std::to_string(stride) +
                      " pixel " + std::to_string(oy * out_w + ox) + " column " +
                      std::to_string(column));
            }
  }
}

// The kernel's own order and rounding points, serially on the host.
void LayerNorm2d() {
  constexpr std::size_t pixels = 7, channels = 256;
  constexpr float epsilon = 1e-6F;
  Lcg random{13};
  std::vector<Bf16> input(pixels * channels), weight(channels), bias(channels);
  for (auto& value : input)
    value = random.Bits(6.F);
  for (std::size_t c = 0; c < channels; ++c)
    input[c] = Round(float(c % 5) * 0.75F + 3.F);  // an offset mean
  for (auto& value : weight)
    value = random.Bits(2.F);
  for (auto& value : bias)
    value = random.Bits(0.5F);
  const auto input_gpu = Upload(input), weight_gpu = Upload(weight),
             bias_gpu = Upload(bias);
  DeviceBuffer output(input.size() * sizeof(Bf16));
  native::LayerNorm2d(input_gpu.data(), weight_gpu.data(), bias_gpu.data(),
                      output.data(), pixels, channels, epsilon, nullptr);
  const auto actual = Readback<Bf16>(output, input.size());
  const float factor = 1.F / float(channels);
  for (std::size_t p = 0; p < pixels; ++p) {
    const Bf16* x = input.data() + p * channels;
    float sum = 0.F;
    for (std::size_t c = 0; c < channels; ++c)
      sum += Read(x[c]);
    const float mean = Rounded(sum * factor);
    float squares = 0.F;
    for (std::size_t c = 0; c < channels; ++c) {
      const float centered = Rounded(Read(x[c]) - mean);
      squares += centered * centered;
    }
    volatile float variance = squares * factor;
    const float deviation = std::sqrt(variance + epsilon);
    for (std::size_t c = 0; c < channels; ++c) {
      const float centered = Rounded(Read(x[c]) - mean);
      volatile float scaled = Read(weight[c]) * (centered / deviation);
      const auto expected = Round(scaled + Read(bias[c]));
      Require(actual[p * channels + c] == expected,
              "LayerNorm2d mismatch at pixel " + std::to_string(p) +
                  " channel " + std::to_string(c) + ": device word " +
                  std::to_string(actual[p * channels + c]) + ", host word " +
                  std::to_string(expected));
    }
  }
}

// Double-precision LayerNorm of one row.
std::vector<double> HostLayerNorm(const std::vector<float>& row,
                                  const std::vector<Bf16>& weight,
                                  const std::vector<Bf16>& bias,
                                  double epsilon) {
  double mean = 0.;
  for (const auto value : row)
    mean += value;
  mean /= double(row.size());
  double variance = 0.;
  for (const auto value : row)
    variance += (value - mean) * (value - mean);
  variance /= double(row.size());
  std::vector<double> result(row.size());
  for (std::size_t i = 0; i < row.size(); ++i)
    result[i] =
        Read(weight[i]) * ((row[i] - mean) / std::sqrt(variance + epsilon)) +
        Read(bias[i]);
  return result;
}

void FloatLayerNorms() {
  constexpr std::size_t rows = 3, width = 1024;
  constexpr float epsilon = 1e-5F;
  Lcg random{17};
  std::vector<Bf16> weight(width), bias(width), input_bits(rows * width);
  std::vector<float> input(rows * width);
  for (auto& value : weight)
    value = random.Bits(3.F);
  for (auto& value : bias)
    value = random.Bits(1.F);
  for (std::size_t i = 0; i < input.size(); ++i) {
    input[i] = (float(random.Next() >> 8) / 16777216.F - 0.3F) * 7.F;
    input_bits[i] = Round(input[i] * 0.5F + 1.5F);
  }
  const auto weight_gpu = Upload(weight), bias_gpu = Upload(bias);
  // FP32 rows in, BF16 out: within one BF16 step of the exact result.
  {
    const auto input_gpu = Upload(input);
    DeviceBuffer output(input.size() * sizeof(Bf16));
    native::LayerNormFloat(static_cast<const float*>(input_gpu.data()),
                           weight_gpu.data(), bias_gpu.data(), output.data(),
                           rows, width, epsilon, nullptr);
    const auto actual = Readback<Bf16>(output, input.size());
    for (std::size_t r = 0; r < rows; ++r) {
      const auto expected = HostLayerNorm(
          std::vector<float>(input.begin() + long(r * width),
                             input.begin() + long((r + 1) * width)),
          weight, bias, epsilon);
      for (std::size_t i = 0; i < width; ++i)
        Require(Steps(actual[r * width + i], Round(float(expected[i]))) <= 1,
                "LayerNormFloat differs by more than one BF16 step at row " +
                    std::to_string(r) + " column " + std::to_string(i));
    }
  }
  // BF16 rows in, FP32 out: close to the exact result.
  {
    const auto input_gpu = Upload(input_bits);
    DeviceBuffer output(input.size() * sizeof(float));
    native::LayerNormToFloat(
        input_gpu.data(), weight_gpu.data(), bias_gpu.data(),
        static_cast<float*>(output.data()), rows, width, epsilon, nullptr);
    const auto actual = Readback<float>(output, input.size());
    for (std::size_t r = 0; r < rows; ++r) {
      std::vector<float> row(width);
      for (std::size_t i = 0; i < width; ++i)
        row[i] = Read(input_bits[r * width + i]);
      const auto expected = HostLayerNorm(row, weight, bias, epsilon);
      for (std::size_t i = 0; i < width; ++i)
        Require(std::fabs(actual[r * width + i] - expected[i]) <=
                    1e-4 * std::max(1., std::fabs(expected[i])),
                "LayerNormToFloat differs from the exact result at row " +
                    std::to_string(r) + " column " + std::to_string(i));
    }
  }
}

// Every finite BF16 pattern, against bf16(h * sigmoid(1.702 h)) computed in
// FP32. The host and device exp may differ by an FP32 ulp or two; where that
// moves the final BF16 rounding, the neighbouring result is accepted and
// counted.
void QuickGelu() {
  std::vector<Bf16> inputs;
  for (std::uint32_t bits = 0; bits <= 0xffffU; ++bits)
    if (std::isfinite(Read(Bf16(bits))))
      inputs.push_back(Bf16(bits));
  const auto input_gpu = Upload(inputs);
  DeviceBuffer output(inputs.size() * sizeof(Bf16));
  native::QuickGelu(input_gpu.data(), output.data(), inputs.size(), nullptr);
  const auto actual = Readback<Bf16>(output, inputs.size());
  const auto evaluate = [](float h, float sigmoid) {
    volatile float product = h * sigmoid;
    return Round(product);
  };
  std::size_t boundary = 0;
  for (std::size_t i = 0; i < inputs.size(); ++i) {
    const float h = Read(inputs[i]);
    volatile float product = 1.702F * h;
    const float a = product;
    const float sigmoid = 1.F / (1.F + std::exp(-a));
    const auto expected = evaluate(h, sigmoid);
    if (actual[i] == expected)
      continue;
    // Accept the results of sigmoids up to two FP32 ulps away.
    bool near = false;
    float below = sigmoid, above = sigmoid;
    for (int step = 0; step < 2 && !near; ++step) {
      below = std::nextafter(below, -1.F);
      above = std::nextafter(above, 2.F);
      near = actual[i] == evaluate(h, below) || actual[i] == evaluate(h, above);
    }
    Require(near, "QuickGelu mismatch for input word " +
                      std::to_string(inputs[i]) + ": device word " +
                      std::to_string(actual[i]) + ", host word " +
                      std::to_string(expected));
    ++boundary;
  }
  Require(boundary <= 64, "QuickGelu: too many exp rounding-boundary cases (" +
                              std::to_string(boundary) + ")");
  std::cout << "QuickGelu: " << inputs.size() << " finite inputs, " << boundary
            << " at an exp rounding boundary\n";
}

void AddAndConcat() {
  constexpr std::size_t rows = 3, width = 5;
  Lcg random{19};
  std::vector<float> accumulator(rows * width), clip(rows * width);
  std::vector<Bf16> values(rows * width), sam(rows * width);
  for (std::size_t i = 0; i < accumulator.size(); ++i) {
    accumulator[i] = (float(random.Next() >> 8) / 16777216.F - 0.5F) * 9.F;
    clip[i] = (float(random.Next() >> 8) / 16777216.F - 0.5F) * 5.F;
    values[i] = random.Bits(4.F);
    sam[i] = random.Bits(4.F);
  }
  {
    auto accumulator_gpu = Upload(accumulator);
    const auto values_gpu = Upload(values);
    native::AddToFloat(static_cast<float*>(accumulator_gpu.data()),
                       values_gpu.data(), accumulator.size(), nullptr);
    const auto actual = Readback<float>(accumulator_gpu, accumulator.size());
    for (std::size_t i = 0; i < accumulator.size(); ++i)
      Require(actual[i] == accumulator[i] + Read(values[i]),
              "AddToFloat mismatch at " + std::to_string(i));
  }
  {
    const auto clip_gpu = Upload(clip);
    const auto sam_gpu = Upload(sam);
    DeviceBuffer features(rows * 2 * width * sizeof(Bf16));
    native::ConcatFeatures(static_cast<const float*>(clip_gpu.data()),
                           sam_gpu.data(), features.data(), rows, width,
                           nullptr);
    const auto actual = Readback<Bf16>(features, rows * 2 * width);
    for (std::size_t r = 0; r < rows; ++r)
      for (std::size_t c = 0; c < 2 * width; ++c) {
        const Bf16 expected =
            c < width ? Round(clip[r * width + c]) : sam[r * width + c - width];
        Require(actual[r * 2 * width + c] == expected,
                "ConcatFeatures mismatch at row " + std::to_string(r) +
                    " column " + std::to_string(c));
      }
  }
}

// ---- fp32 vision mode (plan 10 N1) -----------------------------------------

// Relative error of `actual` against a double-precision host result.
double RelativeL2(const std::vector<float>& actual,
                  const std::vector<double>& expected) {
  Require(actual.size() == expected.size(), "relative L2 needs equal sizes");
  double error = 0, norm = 0;
  for (std::size_t i = 0; i < actual.size(); ++i) {
    const double d = double(actual[i]) - expected[i];
    error += d * d;
    norm += expected[i] * expected[i];
  }
  return norm > 0 ? std::sqrt(error / norm) : std::sqrt(error);
}
void RequireClose(const std::vector<float>& actual,
                  const std::vector<double>& expected, double bound,
                  const std::string& what) {
  const auto relative = RelativeL2(actual, expected);
  Require(std::isfinite(relative) && relative <= bound,
          what + ": relative L2 " + std::to_string(relative) + " > " +
              std::to_string(bound));
}
std::vector<float> Floats(Lcg& lcg, std::size_t count, float scale = 1.F) {
  std::vector<float> values(count);
  for (auto& value : values)
    value = (float(lcg.Next() >> 8) / 16777216.F - 0.5F) * scale;
  return values;
}

// FloatBlas: one Linear with a preloaded bias (beta 1), strided-batch scores
// over token-major rows and the apply into token-major output, against
// double sums. FP32 GEMMs differ from double by summation rounding only.
void FloatGemms() {
  Lcg lcg{17};
  native::FloatBlas blas;
  {
    constexpr std::size_t rows = 37, out = 29, in = 70;
    const auto input = Floats(lcg, rows * in), weight = Floats(lcg, out * in);
    std::vector<Bf16> bias(out);
    for (auto& b : bias)
      b = lcg.Bits(2.F);
    const auto input_gpu = Upload(input), weight_gpu = Upload(weight),
               bias_gpu = Upload(bias);
    DeviceBuffer output(rows * out * sizeof(float));
    native::BroadcastWiden(bias_gpu.data(), static_cast<float*>(output.data()),
                           rows, out, nullptr);
    blas.Linear(static_cast<const float*>(input_gpu.data()),
                static_cast<const float*>(weight_gpu.data()),
                static_cast<float*>(output.data()), rows, out, in, 1.F,
                nullptr);
    std::vector<double> expected(rows * out);
    for (std::size_t r = 0; r < rows; ++r)
      for (std::size_t o = 0; o < out; ++o) {
        double sum = Read(bias[o]);
        for (std::size_t i = 0; i < in; ++i)
          sum += double(input[r * in + i]) * weight[o * in + i];
        expected[r * out + o] = sum;
      }
    RequireClose(Readback<float>(output, rows * out), expected, 1e-6,
                 "FloatBlas::Linear with bias");
  }
  {
    // Two heads of dimension 8 in tokens of width 48 (q, k, v); batch over
    // heads with stride 8, rows 48 apart, as the CLIP and global SAM calls.
    constexpr std::size_t tokens = 21, heads = 2, dim = 8, width = 3 * heads * dim;
    const auto qkv = Floats(lcg, tokens * width, 2.F);
    const auto qkv_gpu = Upload(qkv);
    const auto* base = static_cast<const float*>(qkv_gpu.data());
    DeviceBuffer scores(heads * tokens * tokens * sizeof(float));
    blas.BatchedScores(base, dim, width, base + heads * dim, dim, width,
                       static_cast<float*>(scores.data()), heads, tokens,
                       tokens, dim, nullptr);
    std::vector<double> expected(heads * tokens * tokens);
    for (std::size_t h = 0; h < heads; ++h)
      for (std::size_t q = 0; q < tokens; ++q)
        for (std::size_t k = 0; k < tokens; ++k) {
          double sum = 0;
          for (std::size_t d = 0; d < dim; ++d)
            sum += double(qkv[q * width + h * dim + d]) *
                   qkv[k * width + heads * dim + h * dim + d];
          expected[(h * tokens + q) * tokens + k] = sum;
        }
    const auto actual_scores = Readback<float>(scores, expected.size());
    RequireClose(actual_scores, expected, 1e-6, "FloatBlas::BatchedScores");
    // Softmax in place with scale 0.125, then the apply.
    native::BiasSoftmaxFloat(static_cast<const float*>(scores.data()), nullptr,
                             nullptr, static_cast<float*>(scores.data()),
                             heads * tokens, tokens, 0, 0.125F, nullptr);
    const auto probabilities = Readback<float>(scores, expected.size());
    std::vector<double> softmax(expected.size());
    for (std::size_t row = 0; row < heads * tokens; ++row) {
      double maximum = -1e300, sum = 0;
      for (std::size_t k = 0; k < tokens; ++k)
        maximum = std::max(maximum, expected[row * tokens + k] * 0.125);
      for (std::size_t k = 0; k < tokens; ++k)
        sum += std::exp(expected[row * tokens + k] * 0.125 - maximum);
      for (std::size_t k = 0; k < tokens; ++k)
        softmax[row * tokens + k] =
            std::exp(expected[row * tokens + k] * 0.125 - maximum) / sum;
    }
    RequireClose(probabilities, softmax, 1e-6, "BiasSoftmaxFloat in place");
    DeviceBuffer output(tokens * heads * dim * sizeof(float));
    blas.BatchedApply(static_cast<const float*>(scores.data()),
                      base + 2 * heads * dim, dim, width,
                      static_cast<float*>(output.data()), dim, heads * dim,
                      heads, tokens, tokens, dim, nullptr);
    std::vector<double> applied(tokens * heads * dim);
    for (std::size_t h = 0; h < heads; ++h)
      for (std::size_t q = 0; q < tokens; ++q)
        for (std::size_t d = 0; d < dim; ++d) {
          double sum = 0;
          for (std::size_t k = 0; k < tokens; ++k)
            sum += double(probabilities[(h * tokens + q) * tokens + k]) *
                   qkv[k * width + 2 * heads * dim + h * dim + d];
          applied[q * heads * dim + h * dim + d] = sum;
        }
    RequireClose(Readback<float>(output, applied.size()), applied, 1e-6,
                 "FloatBlas::BatchedApply");
  }
}

// The relative-position terms and the biased softmax: side 3, 2 heads,
// head_dim 4, batch 2, FP32 throughout.
void FloatRelPosSoftmax() {
  Lcg lcg{29};
  constexpr std::size_t side = 3, heads = 2, dim = 4, batch = 2;
  constexpr std::size_t positions = side * side, width = 3 * heads * dim;
  const auto qkv = Floats(lcg, batch * positions * width, 2.F);
  const auto table_h = Floats(lcg, (2 * side - 1) * dim, 2.F);
  const auto table_w = Floats(lcg, (2 * side - 1) * dim, 2.F);
  const auto qkv_gpu = Upload(qkv), h_gpu = Upload(table_h),
             w_gpu = Upload(table_w);
  const auto terms = heads * batch * positions * side;
  DeviceBuffer rel_h(terms * sizeof(float)), rel_w(terms * sizeof(float));
  native::RelPosTermsFloat(static_cast<const float*>(qkv_gpu.data()), width,
                           static_cast<const float*>(h_gpu.data()),
                           static_cast<const float*>(w_gpu.data()),
                           static_cast<float*>(rel_h.data()),
                           static_cast<float*>(rel_w.data()), batch, heads,
                           side, dim, nullptr);
  std::vector<double> expected_h(terms), expected_w(terms);
  for (std::size_t h = 0; h < heads; ++h)
    for (std::size_t b = 0; b < batch; ++b)
      for (std::size_t q = 0; q < positions; ++q)
        for (std::size_t k = 0; k < side; ++k) {
          double sum_h = 0, sum_w = 0;
          for (std::size_t c = 0; c < dim; ++c) {
            const double value = qkv[(b * positions + q) * width + h * dim + c];
            sum_h += value * table_h[(q / side + side - 1 - k) * dim + c];
            sum_w += value * table_w[(q % side + side - 1 - k) * dim + c];
          }
          const auto i = ((h * batch + b) * positions + q) * side + k;
          expected_h[i] = sum_h;
          expected_w[i] = sum_w;
        }
  const auto actual_h = Readback<float>(rel_h, terms);
  const auto actual_w = Readback<float>(rel_w, terms);
  RequireClose(actual_h, expected_h, 1e-6, "RelPosTermsFloat rel_h");
  RequireClose(actual_w, expected_w, 1e-6, "RelPosTermsFloat rel_w");
  const auto rows = heads * batch * positions;
  const auto scores = Floats(lcg, rows * positions, 8.F);
  const auto scores_gpu = Upload(scores);
  DeviceBuffer probabilities(rows * positions * sizeof(float));
  native::BiasSoftmaxFloat(static_cast<const float*>(scores_gpu.data()),
                           static_cast<const float*>(rel_h.data()),
                           static_cast<const float*>(rel_w.data()),
                           static_cast<float*>(probabilities.data()), rows,
                           positions, side, 0.125F, nullptr);
  std::vector<double> expected(rows * positions);
  for (std::size_t r = 0; r < rows; ++r) {
    std::vector<double> s(positions);
    double maximum = -1e300, sum = 0;
    for (std::size_t k = 0; k < positions; ++k) {
      s[k] = double(scores[r * positions + k]) * 0.125 +
             (double(actual_h[r * side + k / side]) +
              actual_w[r * side + k % side]);
      maximum = std::max(maximum, s[k]);
    }
    for (std::size_t k = 0; k < positions; ++k)
      sum += std::exp(s[k] - maximum);
    for (std::size_t k = 0; k < positions; ++k)
      expected[r * positions + k] = std::exp(s[k] - maximum) / sum;
  }
  RequireClose(Readback<float>(probabilities, expected.size()), expected, 1e-6,
               "BiasSoftmaxFloat with relative positions");
}

// The pointwise and copy kernels of the fp32 mode.
void FloatPointwise() {
  Lcg lcg{41};
  // Window partition and im2col move FP32 values exactly as the bf16 copies
  // move BF16 values: compare with the bf16 kernels on BF16-valued input.
  {
    constexpr std::size_t grid = 5, window = 3, per_side = 2, width = 4;
    std::vector<Bf16> bits(grid * grid * width);
    std::vector<float> values(bits.size());
    for (std::size_t i = 0; i < bits.size(); ++i) {
      bits[i] = lcg.Bits(4.F);
      values[i] = Read(bits[i]);
    }
    const auto bits_gpu = Upload(bits), values_gpu = Upload(values);
    const auto count = per_side * per_side * window * window * width;
    DeviceBuffer windows16(count * sizeof(Bf16)), windows32(count * sizeof(float));
    native::Check(hipMemset(windows32.data(), 0x5a, windows32.size()),
                  "fill FP32 window output");
    native::WindowPartition(bits_gpu.data(), windows16.data(), grid, window,
                            per_side, width, nullptr);
    native::WindowPartitionFloat(static_cast<const float*>(values_gpu.data()),
                                 static_cast<float*>(windows32.data()), grid,
                                 window, per_side, width, nullptr);
    const auto w16 = Readback<Bf16>(windows16, count);
    const auto w32 = Readback<float>(windows32, count);
    for (std::size_t i = 0; i < count; ++i)
      Require(w32[i] == Read(w16[i]) && !std::signbit(w32[i] - Read(w16[i])),
              "WindowPartitionFloat differs from WindowPartition at " +
                  std::to_string(i));
    DeviceBuffer restored(values.size() * sizeof(float));
    native::WindowUnpartitionFloat(static_cast<const float*>(windows32.data()),
                                   static_cast<float*>(restored.data()), grid,
                                   window, per_side, width, nullptr);
    Require(Readback<float>(restored, values.size()) == values,
            "WindowUnpartitionFloat does not invert WindowPartitionFloat");
    for (const std::size_t stride : {std::size_t{1}, std::size_t{2}}) {
      const auto out = (grid - 1) / stride + 1;
      const auto columns = out * out * width * 9;
      DeviceBuffer c16(columns * sizeof(Bf16)), c32(columns * sizeof(float));
      native::Im2Col3x3(bits_gpu.data(), c16.data(), grid, grid, width, stride,
                        nullptr);
      native::Im2Col3x3Float(static_cast<const float*>(values_gpu.data()),
                             static_cast<float*>(c32.data()), grid, grid, width,
                             stride, nullptr);
      const auto a = Readback<Bf16>(c16, columns);
      const auto b = Readback<float>(c32, columns);
      for (std::size_t i = 0; i < columns; ++i)
        Require(b[i] == Read(a[i]), "Im2Col3x3Float differs from Im2Col3x3");
    }
  }
  // LayerNorm2d, the FP32 row LayerNorm, GELU, quick GELU, add, broadcast.
  {
    constexpr std::size_t pixels = 13, channels = 40;
    const auto x = Floats(lcg, pixels * channels, 6.F);
    std::vector<Bf16> weight(channels), bias(channels);
    for (std::size_t c = 0; c < channels; ++c) {
      weight[c] = lcg.Bits(3.F);
      bias[c] = lcg.Bits(1.F);
    }
    const auto x_gpu = Upload(x), w_gpu = Upload(weight), b_gpu = Upload(bias);
    DeviceBuffer y(x.size() * sizeof(float)), rows(x.size() * sizeof(float));
    native::LayerNorm2dFloat(static_cast<const float*>(x_gpu.data()),
                             w_gpu.data(), b_gpu.data(),
                             static_cast<float*>(y.data()), pixels, channels,
                             1e-6F, nullptr);
    native::LayerNormFloatToFloat(static_cast<const float*>(x_gpu.data()),
                                  w_gpu.data(), b_gpu.data(),
                                  static_cast<float*>(rows.data()), pixels,
                                  channels, 1e-6F, nullptr);
    std::vector<double> expected(x.size());
    for (std::size_t p = 0; p < pixels; ++p) {
      double mean = 0, variance = 0;
      for (std::size_t c = 0; c < channels; ++c)
        mean += x[p * channels + c];
      mean /= channels;
      for (std::size_t c = 0; c < channels; ++c)
        variance += (x[p * channels + c] - mean) * (x[p * channels + c] - mean);
      variance /= channels;
      for (std::size_t c = 0; c < channels; ++c)
        expected[p * channels + c] =
            Read(weight[c]) * ((x[p * channels + c] - mean) /
                               std::sqrt(variance + 1e-6)) +
            Read(bias[c]);
    }
    RequireClose(Readback<float>(y, x.size()), expected, 1e-6,
                 "LayerNorm2dFloat");
    RequireClose(Readback<float>(rows, x.size()), expected, 1e-6,
                 "LayerNormFloatToFloat");

    DeviceBuffer gelu(x.size() * sizeof(float)), quick(x.size() * sizeof(float)),
        sum(x.size() * sizeof(float));
    native::GeluFloat(static_cast<const float*>(x_gpu.data()),
                      static_cast<float*>(gelu.data()), x.size(), nullptr);
    native::QuickGeluFloat(static_cast<const float*>(x_gpu.data()),
                           static_cast<float*>(quick.data()), x.size(), nullptr);
    native::AddFloat(static_cast<const float*>(x_gpu.data()),
                     static_cast<const float*>(y.data()),
                     static_cast<float*>(sum.data()), x.size(), nullptr);
    const auto normed = Readback<float>(y, x.size());
    std::vector<double> e_gelu(x.size()), e_quick(x.size()), e_sum(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) {
      const double v = x[i];
      e_gelu[i] = 0.5 * v * (1 + std::erf(v / std::sqrt(2.0)));
      e_quick[i] = v / (1 + std::exp(-1.702 * v));
      e_sum[i] = v + normed[i];
    }
    RequireClose(Readback<float>(gelu, x.size()), e_gelu, 1e-6, "GeluFloat");
    RequireClose(Readback<float>(quick, x.size()), e_quick, 1e-6,
                 "QuickGeluFloat");
    const auto added = Readback<float>(sum, x.size());
    for (std::size_t i = 0; i < x.size(); ++i)
      Require(added[i] == x[i] + normed[i], "AddFloat is not one FP32 sum");
    DeviceBuffer broadcast(3 * channels * sizeof(float));
    native::BroadcastWiden(b_gpu.data(), static_cast<float*>(broadcast.data()),
                           3, channels, nullptr);
    const auto widened = Readback<float>(broadcast, 3 * channels);
    for (std::size_t i = 0; i < widened.size(); ++i)
      Require(widened[i] == Read(bias[i % channels]), "BroadcastWiden");
  }
  // PatchifyFloat equals the widened bf16 Patchify.
  {
    constexpr std::size_t side = unlimited_svg::kImageSide, patch = 16;
    constexpr std::size_t count = (side / patch) * (side / patch) * 3 * patch * patch;
    std::vector<std::uint8_t> pixels(side * side * 3);
    for (std::size_t i = 0; i < pixels.size(); ++i)
      pixels[i] = static_cast<std::uint8_t>((i * 2654435761U) >> 24);
    std::vector<Bf16> lut(256);
    for (std::size_t v = 0; v < lut.size(); ++v)
      lut[v] = Round((float(v) / 255.F - 0.5F) / 0.5F);
    const auto pixels_gpu = Upload(pixels), lut_gpu = Upload(lut);
    DeviceBuffer p16(count * sizeof(Bf16)), p32(count * sizeof(float));
    native::Patchify(static_cast<const std::uint8_t*>(pixels_gpu.data()),
                     lut_gpu.data(), p16.data(), nullptr);
    native::PatchifyFloat(static_cast<const std::uint8_t*>(pixels_gpu.data()),
                          lut_gpu.data(), static_cast<float*>(p32.data()),
                          nullptr);
    const auto a = Readback<Bf16>(p16, count);
    const auto b = Readback<float>(p32, count);
    for (std::size_t i = 0; i < count; ++i)
      Require(b[i] == Read(a[i]), "PatchifyFloat differs from Patchify");
  }
}

}  // namespace

int main() {
  try {
    Patchify();
    Windows();
    RelPosTerms();
    BiasSoftmax();
    Im2Col();
    LayerNorm2d();
    FloatLayerNorms();
    QuickGelu();
    AddAndConcat();
    FloatGemms();
    FloatRelPosSoftmax();
    FloatPointwise();
    std::cout << "vision kernels match their host formulas (bf16 and fp32)\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
