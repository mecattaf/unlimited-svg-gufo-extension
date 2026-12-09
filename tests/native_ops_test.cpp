// Adapted from mecattaf/hy-memory-gufo-extension by its author; MIT in this
// repository.
#include "unlimited_svg/native_ops.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "unlimited_svg/rope_table.hpp"

namespace {
using unlimited_svg::native::DeviceBuffer;
using Bf16 = std::uint16_t;
float Read(Bf16 value) {
  return std::bit_cast<float>(std::uint32_t(value) << 16);
}
Bf16 Round(float value) {
  const auto bits = std::bit_cast<std::uint32_t>(value);
  return static_cast<Bf16>((bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16);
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
  unlimited_svg::native::Check(
      hipMemcpy(result.data(), buffer.data(), count * sizeof(T),
                hipMemcpyDeviceToHost),
      "read numerical test output");
  return result;
}
void Require(bool condition, const char* message) {
  if (!condition)
    throw std::runtime_error(message);
}
// A float spelled exactly (hexadecimal significand), for failure messages.
std::string Exact(float value) {
  char text[48];
  std::snprintf(text, sizeof(text), "%a", static_cast<double>(value));
  return text;
}

// LinearBias must add the bias inside the FP32 accumulation and round once.
// Every input, weight and bias value is a short dyadic BF16 value, so the
// host FP32 sums below are exact and independent of summation order. Output
// (0, 0) accumulates 1 + 2^-8, a BF16 tie: rounding it before adding the
// bias 2^-10 gives 1.0, rounding once gives 1 + 2^-7.
// hipBLASLt's BF16 GEMM on gfx1151 leaves a residual of about one FP32 ulp of
// the largest term when terms cancel exactly (measured 2026-12-09: with beta 0,
// 0.75 - 0.75 gave -2^-24; with beta 1 and with HIPBLASLT_EPILOGUE_BIAS,
// 1/16 - 1/16 gave 2^-27, for every heuristic algorithm). The biases of
// outputs 1.. are therefore (o % 5 + 5) / 16: no output's terms cancel to
// zero and no output with terms of both signs is a BF16 tie, so every
// expected value stays exact.
void LinearBias() {
  constexpr std::size_t rows = 5, out = 7, in = 3;
  std::vector<float> input(rows * in), weight(out * in), bias(out);
  for (std::size_t r = 0; r < rows; ++r)
    for (std::size_t i = 0; i < in; ++i)
      input[r * in + i] =
          r == 0 ? std::vector<float>{1.F, 0.00390625F, 0.F}[i]
                 : float(int((r * 3 + i) % 7) - 3) / 4.F;
  for (std::size_t o = 0; o < out; ++o) {
    for (std::size_t i = 0; i < in; ++i)
      weight[o * in + i] = o == 0 ? std::vector<float>{1.F, 1.F, 0.F}[i]
                                  : float(int((o * 5 + i) % 9) - 4) / 8.F;
    bias[o] = o == 0 ? 0.0009765625F : float(int(o % 5) + 5) / 16.F;
  }
  std::vector<Bf16> input_bits(input.size()), weight_bits(weight.size()),
      bias_bits(bias.size());
  std::transform(input.begin(), input.end(), input_bits.begin(), Round);
  std::transform(weight.begin(), weight.end(), weight_bits.begin(), Round);
  std::transform(bias.begin(), bias.end(), bias_bits.begin(), Round);
  for (std::size_t i = 0; i < input.size(); ++i)
    Require(Read(input_bits[i]) == input[i], "LinearBias input is not BF16");
  for (std::size_t i = 0; i < weight.size(); ++i)
    Require(Read(weight_bits[i]) == weight[i], "LinearBias weight is not BF16");
  for (std::size_t i = 0; i < bias.size(); ++i)
    Require(Read(bias_bits[i]) == bias[i], "LinearBias bias is not BF16");
  const auto input_gpu = Upload(input_bits), weight_gpu = Upload(weight_bits),
             bias_gpu = Upload(bias_bits);
  // Stale contents must not leak into the result: fill with a sentinel.
  DeviceBuffer output(rows * out * sizeof(Bf16));
  unlimited_svg::native::Check(
      hipMemset(output.data(), 0x5a, output.size()), "fill LinearBias output");
  unlimited_svg::native::Blas blas;
  blas.LinearBias(input_gpu.data(), weight_gpu.data(), bias_gpu.data(),
                  output.data(), rows, out, in, nullptr);
  unlimited_svg::native::Check(hipDeviceSynchronize(), "LinearBias");
  const auto actual = Readback<Bf16>(output, rows * out);
  bool tie_checked = false;
  std::string mismatches;
  for (std::size_t r = 0; r < rows; ++r)
    for (std::size_t o = 0; o < out; ++o) {
      float sum = bias[o];
      for (std::size_t i = 0; i < in; ++i)
        sum += input[r * in + i] * weight[o * in + i];
      const auto expected = Round(sum);
      if (Read(actual[r * out + o]) != Read(expected))
        mismatches += " row=" + std::to_string(r) +
                      " output=" + std::to_string(o) + " actual=" +
                      Exact(Read(actual[r * out + o])) +
                      " (bf16 word " + std::to_string(actual[r * out + o]) +
                      ") expected=" + Exact(Read(expected)) +
                      " (bf16 word " + std::to_string(expected) + ");";
      if (r == 0 && o == 0) {
        float unbiased = 0.F;
        for (std::size_t i = 0; i < in; ++i)
          unbiased += input[i] * weight[i];
        Require(Round(Read(Round(unbiased)) + bias[0]) != expected,
                "LinearBias tie case does not separate one and two roundings");
        tie_checked = true;
      }
    }
  Require(tie_checked, "LinearBias tie case was not checked");
  if (!mismatches.empty())
    throw std::runtime_error("LinearBias mismatches:" + mismatches);
}

// Strided-batch products on token-major data: token width 48 holds, for each
// of 3 batches, an 8-wide query slice (columns 0..23) and an 8-wide key slice
// (columns 24..47). All values are short dyadic numbers, so the host sums are
// exact. hipBLASLt's BF16-in, FP32-out product on gfx1151 is not: measured
// 2026-12-09, 10 of the 60 scores differ from the exact sums by 1 to 8 FP32
// ulps (for example -0x1.5ffffep-3 for -0x1.6p-3). A layout, stride or batch
// error moves a score by at least 1/64, so each score must lie within
// 2^-20 times the sum of its terms' magnitudes of the exact sum.
// BatchedApply rounds to BF16, which hides those few ulps unless the terms
// cancel exactly (measured: -2^-27 where the exact sum is 0) or the sum is a
// BF16 tie. The values (2 * ((b + 3k + 2d) % 5) - 3) / 8 avoid both for every
// output, so BatchedApply is compared exactly.
void BatchedProducts() {
  constexpr std::size_t batch = 3, queries = 4, keys = 5, dim = 8;
  constexpr std::size_t width = 2 * batch * dim, key_offset = batch * dim;
  std::vector<Bf16> tokens(keys * width, 0), values(keys * width, 0);
  auto query_at = [&](std::size_t b, std::size_t q, std::size_t d) {
    return float(int((b * 7 + q * 3 + d) % 7) - 3) / 8.F;
  };
  auto key_at = [&](std::size_t b, std::size_t k, std::size_t d) {
    return float(int((b * 5 + k * 2 + d) % 9) - 4) / 8.F;
  };
  auto value_at = [&](std::size_t b, std::size_t k, std::size_t d) {
    return float(int((b + k * 3 + d * 2) % 5) * 2 - 3) / 8.F;
  };
  for (std::size_t b = 0; b < batch; ++b)
    for (std::size_t d = 0; d < dim; ++d) {
      for (std::size_t q = 0; q < queries; ++q)
        tokens[q * width + b * dim + d] = Round(query_at(b, q, d));
      for (std::size_t k = 0; k < keys; ++k) {
        tokens[k * width + key_offset + b * dim + d] = Round(key_at(b, k, d));
        values[k * width + key_offset + b * dim + d] = Round(value_at(b, k, d));
      }
    }
  const auto token_gpu = Upload(tokens), value_gpu = Upload(values);
  DeviceBuffer scores(batch * queries * keys * sizeof(float));
  unlimited_svg::native::Blas blas;
  const auto* token_base = static_cast<const Bf16*>(token_gpu.data());
  blas.BatchedScores(token_base, dim, width, token_base + key_offset, dim,
                     width, static_cast<float*>(scores.data()), batch, queries,
                     keys, dim, nullptr);
  unlimited_svg::native::Check(hipDeviceSynchronize(), "BatchedScores");
  const auto actual_scores = Readback<float>(scores, batch * queries * keys);
  std::string score_mismatches;
  std::size_t inexact_scores = 0;
  for (std::size_t b = 0; b < batch; ++b)
    for (std::size_t q = 0; q < queries; ++q)
      for (std::size_t k = 0; k < keys; ++k) {
        float expected = 0.F, magnitude = 0.F;
        for (std::size_t d = 0; d < dim; ++d) {
          expected += query_at(b, q, d) * key_at(b, k, d);
          magnitude += std::fabs(query_at(b, q, d) * key_at(b, k, d));
        }
        const auto got = actual_scores[(b * queries + q) * keys + k];
        if (got != expected)
          ++inexact_scores;
        if (!(std::fabs(got - expected) <= std::ldexp(magnitude, -20)))
          score_mismatches += " batch=" + std::to_string(b) +
                              " query=" + std::to_string(q) +
                              " key=" + std::to_string(k) + " actual=" +
                              Exact(got) + " expected=" + Exact(expected) +
                              ";";
      }
  std::cout << "BatchedScores: " << inexact_scores << " of "
            << batch * queries * keys
            << " scores differ from the exact sums (bound 2^-20 x the sum of"
               " the term magnitudes)\n";

  std::vector<Bf16> probabilities(batch * queries * keys);
  auto probability_at = [&](std::size_t b, std::size_t q, std::size_t k) {
    return float(1 + (b + q * 2 + k) % 6) / 16.F;
  };
  for (std::size_t b = 0; b < batch; ++b)
    for (std::size_t q = 0; q < queries; ++q)
      for (std::size_t k = 0; k < keys; ++k)
        probabilities[(b * queries + q) * keys + k] =
            Round(probability_at(b, q, k));
  const auto probability_gpu = Upload(probabilities);
  constexpr Bf16 sentinel = 0xc29a;  // -77.0
  const std::vector<Bf16> filled(queries * width, sentinel);
  auto output = Upload(filled);
  blas.BatchedApply(probability_gpu.data(),
                    static_cast<const Bf16*>(value_gpu.data()) + key_offset,
                    dim, width, output.data(), dim, width, batch, queries,
                    keys, dim, nullptr);
  unlimited_svg::native::Check(hipDeviceSynchronize(), "BatchedApply");
  const auto actual = Readback<Bf16>(output, queries * width);
  std::string apply_mismatches;
  for (std::size_t q = 0; q < queries; ++q) {
    for (std::size_t b = 0; b < batch; ++b)
      for (std::size_t d = 0; d < dim; ++d) {
        float expected = 0.F;
        for (std::size_t k = 0; k < keys; ++k)
          expected += probability_at(b, q, k) * value_at(b, k, d);
        // Compare values: an exact zero may carry either sign.
        if (Read(actual[q * width + b * dim + d]) != Read(Round(expected)))
          apply_mismatches +=
              " batch=" + std::to_string(b) + " query=" + std::to_string(q) +
              " dimension=" + std::to_string(d) + " actual=" +
              Exact(Read(actual[q * width + b * dim + d])) +
              " expected=" + Exact(expected) + ";";
      }
    for (std::size_t c = key_offset; c < width; ++c)
      Require(actual[q * width + c] == sentinel,
              "BatchedApply wrote outside its output slices");
  }
  if (!score_mismatches.empty() || !apply_mismatches.empty())
    throw std::runtime_error(
        "BatchedScores outside the bound:" + score_mismatches +
        " BatchedApply mismatches:" + apply_mismatches);
}

void RopeTable() {
  const auto buffer = unlimited_svg::native::RopeFrequencies(128, 10000.F);
  Require(buffer.size() == 64 * sizeof(float), "RoPE table size");
  const auto actual = Readback<float>(buffer, 64);
  for (std::size_t i = 0; i < 64; ++i) {
    const auto bits = std::bit_cast<std::uint32_t>(actual[i]);
    Require(bits == unlimited_svg::native::detail::kRopeInverseFrequencyBits[i],
            "RoPE table upload differs from rope_table.hpp");
    const float scalar =
        1.0F / std::pow(10000.0F, float(2 * i) / 128.0F);
    if (std::bit_cast<std::uint32_t>(scalar) != bits)
      throw std::runtime_error("RoPE table differs from powf at index " +
                               std::to_string(i));
  }
  for (const auto& [dimension, theta] :
       {std::pair<std::size_t, float>{64, 10000.F},
        std::pair<std::size_t, float>{128, 1000000.F},
        std::pair<std::size_t, float>{0, 10000.F}}) {
    bool refused = false;
    try {
      (void)unlimited_svg::native::RopeFrequencies(dimension, theta);
    } catch (const std::invalid_argument&) {
      refused = true;
    }
    Require(refused, "RoPE accepted a profile other than 128/10000");
  }
}
void EagerAttention(std::span<const Bf16> golden = {}) {
  constexpr std::size_t rows = 3, heads = 4, kv_heads = 2, dim = 128;
  std::vector<Bf16> q(rows * heads * dim), k(rows * kv_heads * dim),
      v(k.size());
  for (std::size_t i = 0; i < q.size(); ++i)
    q[i] = Round(float(int(i % 23) - 11) / 16.F);
  for (std::size_t i = 0; i < k.size(); ++i) {
    k[i] =
        Round(float(int((golden.empty() ? i % (kv_heads * dim) : i) % 19) - 9) /
              16.F);
    // The analytic case avoids exact cancellation in vendor BMM; the frozen
    // original Torch case below includes signed values and cancellation.
    v[i] = golden.empty() ? Round(float(1 + (i / (kv_heads * dim)) * 4 +
                                        (i / dim) % kv_heads + (i % dim) % 3))
                          : Round(float(int(i % 17) - 8) / 16.F);
  }
  const auto qgpu = Upload(q), kgpu = Upload(k), vgpu = Upload(v);
  DeviceBuffer output(q.size() * sizeof(Bf16));
  unlimited_svg::native::Blas blas;
  const float scale = 1.F / std::sqrt(float(dim));
  blas.Attention(qgpu.data(), kgpu.data(), vgpu.data(), output.data(), rows,
                 rows, heads, kv_heads, dim, scale, true, 0, nullptr);
  const auto actual = Readback<Bf16>(output, q.size());
  if (!golden.empty()) {
    Require(golden.size() == actual.size(),
            "incorrect frozen attention dimensions");
    Require(std::equal(actual.begin(), actual.end(), golden.begin()),
            "native attention differs from the frozen original Torch bytes");
    return;
  }
  for (std::size_t row = 0; row < rows; ++row)
    for (std::size_t head = 0; head < heads; ++head) {
      std::vector<float> scores(row + 1);
      for (std::size_t key = 0; key <= row; ++key) {
        float dot = 0.F;
        for (std::size_t d = 0; d < dim; ++d)
          dot +=
              Read(q[(row * heads + head) * dim + d]) *
              Read(k[(key * kv_heads + head / (heads / kv_heads)) * dim + d]);
        scores[key] = Read(Round(Read(Round(dot)) * scale));
      }
      const auto maximum = *std::max_element(scores.begin(), scores.end());
      float denominator = 0.F;
      for (auto score : scores)
        denominator += std::exp(score - maximum);
      for (auto& score : scores)
        score = Read(Round(std::exp(score - maximum) / denominator));
      for (std::size_t d = 0; d < dim; ++d) {
        float expected = 0.F;
        for (std::size_t key = 0; key <= row; ++key)
          expected +=
              scores[key] *
              Read(v[(key * kv_heads + head / (heads / kv_heads)) * dim + d]);
        // The analytic oracle checks numerical values exactly; vendor BLAS
        // may choose a different sign for an exactly cancelled zero. Frozen
        // Transformers captures separately check the complete output bytes.
        if (Read(actual[(row * heads + head) * dim + d]) !=
            Read(Round(expected)))
          throw std::runtime_error(
              "eager BF16 causal GQA attention mismatch at row=" +
              std::to_string(row) + " head=" + std::to_string(head) +
              " dimension=" + std::to_string(d) + " actual=" +
              std::to_string(Read(actual[(row * heads + head) * dim + d])) +
              " expected=" + std::to_string(Read(Round(expected))) +
              " actual_bf16_word=" +
              std::to_string(actual[(row * heads + head) * dim + d]) +
              " expected_bf16_word=" + std::to_string(Round(expected)));
      }
    }
}
}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 2)
      throw std::invalid_argument(
          "expected pinned Torch attention fixture path");
    std::ifstream file(argv[1], std::ios::binary | std::ios::ate);
    if (!file || file.tellg() != 3 * 4 * 128 * 2)
      throw std::runtime_error("invalid pinned Torch attention fixture");
    file.seekg(0);
    std::vector<Bf16> golden(3 * 4 * 128);
    file.read(reinterpret_cast<char*>(golden.data()),
              static_cast<std::streamsize>(golden.size() * sizeof(Bf16)));
    if (!file)
      throw std::runtime_error("cannot read pinned Torch attention fixture");
    EagerAttention(golden);
    std::cout << "frozen original Torch attention matches exactly\n";
    EagerAttention();
    LinearBias();
    BatchedProducts();
    RopeTable();
    std::cout << "frozen Torch attention, analytic causal GQA, single-rounding "
                 "LinearBias, strided batched products and the RoPE table "
                 "passed\n";
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
