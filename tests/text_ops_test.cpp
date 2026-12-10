// GPU tests for the decoder (plan section 6, P4):
//  - the router and weighted-sum kernels of text.hip against host twins;
//  - TextDecoder on a two-layer toy model built in memory (a dense layer,
//    then a MoE layer) against a host implementation of plan 3.6.
// The host computes each observed stage from the device's previous stage, so
// one rounding difference does not spread. Residual additions, RMSNorms, the
// embedding rows, the router ids (up to near-ties) and the BF16 grid of the
// logits are checked exactly; outputs that pass through GEMMs, whose FP32
// summation order the host does not know, within a few BF16 units.
// The host twins round every product on its own: each is a separate
// statement, and the test is built for baseline x86-64, which has no fused
// multiply-add for the compiler to contract them into.
// Returns 0 on success and 1 on failure.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <iostream>
#include <map>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "unlimited_svg/bf16.hpp"
#include "unlimited_svg/model_config.hpp"
#include "unlimited_svg/native_ops.hpp"
#include "unlimited_svg/rope_table.hpp"
#include "unlimited_svg/tensor.hpp"
#include "unlimited_svg/text.hpp"
#include "unlimited_svg/text_internal.hpp"

namespace {
namespace native = unlimited_svg::native;
namespace detail = unlimited_svg::detail;
using native::DeviceBuffer;
using unlimited_svg::DecoderConfig;
using unlimited_svg::StageDtype;
using Bf16 = std::uint16_t;

float Read(Bf16 bits) {
  return unlimited_svg::Bf16ToFloat(bits);
}
Bf16 Round(float value) {
  return unlimited_svg::RoundToBf16(value);
}
float Rounded(float value) {
  return Read(Round(value));
}
void Require(bool condition, const std::string& message) {
  if (!condition)
    throw std::runtime_error(message);
}
template<typename T>
DeviceBuffer Upload(const std::vector<T>& values) {
  DeviceBuffer result;
  result.Upload(std::as_bytes(std::span(values)));
  return result;
}
template<typename T>
std::vector<T> Readback(const void* device, std::size_t count) {
  std::vector<T> result(count);
  native::Check(hipMemcpy(result.data(), device, count * sizeof(T),
                          hipMemcpyDeviceToHost),
                "read test output");
  return result;
}
void Synchronize(const char* operation) {
  native::Check(hipDeviceSynchronize(), operation);
}
std::uint32_t UlpDistance(float a, float b) {
  if (a == b)
    return 0;
  const auto x = std::bit_cast<std::int32_t>(a);
  const auto y = std::bit_cast<std::int32_t>(b);
  if ((x < 0) != (y < 0))
    return UINT32_MAX;
  return static_cast<std::uint32_t>(x > y ? x - y : y - x);
}
// Spacing of BF16 values (8 significant bits) at magnitude `m`.
float Bf16Spacing(float m) {
  if (!(m > 0.F))
    return 0.F;
  int exponent = 0;
  (void)std::frexp(m, &exponent);
  return std::ldexp(1.F, exponent - 8);
}
std::string Text(float value) {
  return std::to_string(value) + " (0x" + [&] {
    char buffer[16];
    std::snprintf(buffer, sizeof(buffer), "%08x",
                  std::bit_cast<std::uint32_t>(value));
    return std::string(buffer);
  }() + ")";
}

// ---------------------------------------------------------------------------
// Router: RouteSoftmaxTopK against its host twin.

struct HostRoutes {
  std::vector<std::uint32_t> experts;  // [rows][top_k]
  std::vector<float> weights;          // [rows][top_k]
  std::vector<float> probabilities;    // [rows][count]
};

// Host twin of detail::RouteSoftmaxTopK, with the host expf.
HostRoutes HostRoute(std::span<const float> logits, std::size_t rows,
                     std::size_t count, std::size_t top_k,
                     detail::RouterSumOrder order) {
  HostRoutes result{std::vector<std::uint32_t>(rows * top_k),
                    std::vector<float>(rows * top_k),
                    std::vector<float>(rows * count)};
  const std::size_t columns = std::bit_ceil(count);
  const std::size_t lanes = std::min<std::size_t>(columns, 32);
  const std::size_t iterations = columns / lanes;
  for (std::size_t row = 0; row < rows; ++row) {
    std::vector<float> values(columns, -INFINITY);
    for (std::size_t j = 0; j < count; ++j)
      values[j] = logits[row * count + j];
    float maximum = -INFINITY;
    for (const float value : values)
      maximum = maximum > value ? maximum : value;
    std::vector<float> exponentials(columns);
    for (std::size_t j = 0; j < columns; ++j)
      exponentials[j] = std::exp(values[j] - maximum);
    float sum = 0.F;
    if (order == detail::RouterSumOrder::kTorchWarp) {
      std::vector<float> lane(lanes, 0.F);
      for (std::size_t l = 0; l < lanes; ++l)
        for (std::size_t i = 0; i < iterations; ++i)
          lane[l] += exponentials[l + i * lanes];
      for (std::size_t offset = lanes / 2; offset; offset /= 2) {
        std::vector<float> next(lanes);
        for (std::size_t l = 0; l < lanes; ++l)
          next[l] = lane[l] + lane[l ^ offset];
        lane = std::move(next);
      }
      sum = lane[0];
    } else {
      for (std::size_t j = 0; j < count; ++j)
        sum += exponentials[j];
    }
    float* probabilities = result.probabilities.data() + row * count;
    for (std::size_t j = 0; j < count; ++j)
      probabilities[j] = exponentials[j] / sum;
    std::vector<bool> taken(count, false);
    for (std::size_t k = 0; k < top_k; ++k) {
      std::size_t best = count;
      float best_value = 0.F;
      for (std::size_t j = 0; j < count; ++j) {
        if (taken[j])
          continue;
        if (best == count || probabilities[j] > best_value) {
          best = j;
          best_value = probabilities[j];
        }
      }
      taken[best] = true;
      result.experts[row * top_k + k] = static_cast<std::uint32_t>(best);
      result.weights[row * top_k + k] = best_value;
    }
  }
  return result;
}

struct RouterStats {
  std::size_t weights = 0, exact = 0;
};

// Runs one router launch in `order` and checks it. `expected` lists the
// ids per row; rows in `exact_rows` must also match the host weights bit for
// bit (only where every exponential is exactly 0 or 1). Elsewhere device
// expf (ROCm device library) and host expf (libm) may differ by an FP32
// unit, so the weights are held to 2 units and the exact count is reported.
RouterStats RouterCase(const std::string& name,
                       const std::vector<float>& logits, std::size_t rows,
                       std::size_t count, std::size_t top_k,
                       const std::vector<std::uint32_t>& expected,
                       const std::set<std::size_t>& exact_rows,
                       detail::RouterSumOrder order) {
  std::vector<Bf16> bits(logits.size());
  for (std::size_t i = 0; i < logits.size(); ++i) {
    bits[i] = Round(logits[i]);
    Require(Read(bits[i]) == logits[i], name + ": logit is not BF16");
  }
  const auto input = Upload(bits);
  DeviceBuffer experts(rows * top_k * sizeof(std::uint32_t));
  DeviceBuffer weights(rows * top_k * sizeof(float));
  detail::RouteSoftmaxTopK(
      input.data(), static_cast<std::uint32_t*>(experts.data()),
      static_cast<float*>(weights.data()), rows, count, top_k, order, nullptr);
  Synchronize("router");
  const auto ids = Readback<std::uint32_t>(experts.data(), rows * top_k);
  const auto values = Readback<float>(weights.data(), rows * top_k);
  const auto host = HostRoute(logits, rows, count, top_k, order);
  Require(host.experts == expected,
          name + ": the host twin disagrees with the expected ids");
  RouterStats stats;
  for (std::size_t row = 0; row < rows; ++row)
    for (std::size_t k = 0; k < top_k; ++k) {
      const auto i = row * top_k + k;
      const auto where =
          name + " row " + std::to_string(row) + " slot " + std::to_string(k);
      Require(ids[i] == expected[i],
              where + ": expert " + std::to_string(ids[i]) + ", expected " +
                  std::to_string(expected[i]));
      Require(std::isfinite(values[i]) && values[i] > 0.F,
              where + ": weight " + Text(values[i]));
      if (k)
        Require(values[i] <= values[i - 1], where + ": weights not descending");
      if (k && logits[row * count + ids[i]] == logits[row * count + ids[i - 1]])
        Require(std::bit_cast<std::uint32_t>(values[i]) ==
                    std::bit_cast<std::uint32_t>(values[i - 1]),
                where + ": equal logits gave unequal weights");
      const auto distance = UlpDistance(values[i], host.weights[i]);
      if (exact_rows.count(row))
        Require(distance == 0, where + ": weight " + Text(values[i]) +
                                   ", host " + Text(host.weights[i]));
      Require(distance <= 2, where + ": weight " + Text(values[i]) +
                                 " is more than 2 FP32 units from host " +
                                 Text(host.weights[i]));
      ++stats.weights;
      stats.exact += distance == 0;
    }
  return stats;
}

void Router() {
  constexpr std::size_t experts = 64, top_k = 6, rows = 4;
  std::vector<float> logits(rows * experts);
  float* a = logits.data();
  float* b = a + experts;
  float* c = b + experts;
  float* d = c + experts;
  for (std::size_t j = 0; j < experts; ++j) {
    // (a) distinct multiples of 1/8 in [-4, 3.875].
    a[j] = float(int((j * 37) % 64) - 32) / 8.F;
    b[j] = a[j];
    // (c) distinct below the selected range.
    c[j] = -1.F - float(j) / 64.F;
    // (d) all equal.
    d[j] = 0.75F;
  }
  // (b) a tie inside the top six: experts 10 and 50 share the maximum.
  b[10] = 5.F;
  b[50] = 5.F;
  // (c) a tie across the sixth/seventh boundary: 9 and 45 share sixth
  // place; the lower id must win.
  for (const auto& [expert, value] : {std::pair<std::size_t, float>{40, 4.F},
                                      {7, 3.5F},
                                      {33, 3.F},
                                      {12, 2.5F},
                                      {58, 2.F},
                                      {45, 1.5F},
                                      {9, 1.5F}})
    c[expert] = value;
  const std::vector<std::uint32_t> expected{19, 38, 57, 12, 31, 50,  // (a)
                                            10, 50, 19, 38, 57, 12,  // (b)
                                            40, 7,  33, 12, 58, 9,   // (c)
                                            0,  1,  2,  3,  4,  5};  // (d)
  // (d): every exponential is exp(0) = 1 and every weight exactly 1/64.
  const std::vector<float> small8{0.5F, 1.F, 0.25F, 1.F,
                                  -1.F, 0.F, 0.5F,  0.75F};
  const std::vector<float> small6{0.F, 2.F, 1.F, 2.F, -1.F, 1.5F};
  for (const auto order :
       {detail::RouterSumOrder::kTorchWarp, detail::RouterSumOrder::kSerial}) {
    const std::string label = order == detail::RouterSumOrder::kTorchWarp
                                  ? "router (torch warp order)"
                                  : "router (serial order)";
    auto stats =
        RouterCase(label, logits, rows, experts, top_k, expected, {3}, order);
    // Eight experts, two per token (the toy decoder's router): 8 lanes.
    const auto toy =
        RouterCase(label + " E=8", small8, 1, 8, 2, {1, 3}, {}, order);
    // Six experts: 8 lanes with two padded columns.
    const auto padded =
        RouterCase(label + " E=6", small6, 1, 6, 3, {1, 3, 5}, {}, order);
    stats.weights += toy.weights + padded.weights;
    stats.exact += toy.exact + padded.exact;
    std::cout << label << ": ids exact; " << stats.exact << " of "
              << stats.weights << " weights bit-identical to the host twin\n";
  }
  bool refused = false;
  try {
    detail::RouteSoftmaxTopK(nullptr, nullptr, nullptr, 1, 129, 6,
                             detail::RouterSumOrder::kTorchWarp, nullptr);
  } catch (const std::invalid_argument&) {
    refused = true;
  }
  Require(refused, "router accepted 129 experts");
}

// ---------------------------------------------------------------------------
// Weighted expert sum.

float HostWeightedSum(std::vector<float> terms, detail::ExpertSumOrder order) {
  const auto top_k = terms.size();
  float sum = terms[0];
  if (order == detail::ExpertSumOrder::kSerial) {
    for (std::size_t s = 1; s < top_k; ++s)
      sum = sum + terms[s];
  } else if (order == detail::ExpertSumOrder::kPairwise) {
    std::size_t n = top_k;
    while (n > 1) {
      std::size_t m = 0;
      for (std::size_t j = 0; j + 1 < n; j += 2) {
        const float pair = terms[j] + terms[j + 1];
        terms[m++] = pair;
      }
      if (n % 2)
        terms[m++] = terms[n - 1];
      n = m;
    }
    sum = terms[0];
  } else if (order == detail::ExpertSumOrder::kThreadVt4) {
    float partial[4] = {0.F, 0.F, 0.F, 0.F};
    for (std::size_t s = 0; s < top_k; ++s)
      partial[s % 4] = partial[s % 4] + terms[s];
    sum = partial[0];
    for (std::size_t j = 1; j < 4; ++j)
      sum = sum + partial[j];
  } else {
    float partial[4] = {};
    const std::size_t used = std::min<std::size_t>(top_k, 4);
    for (std::size_t j = 0; j < used; ++j) {
      partial[j] = terms[j];
      for (std::size_t s = j + 4; s < top_k; s += 4)
        partial[j] = partial[j] + terms[s];
    }
    float left = partial[0];
    if (used > 2)
      left = left + partial[2];
    sum = left;
    if (used > 1) {
      float right = partial[1];
      if (used > 3)
        right = right + partial[3];
      sum = left + right;
    }
  }
  return sum;
}

std::vector<Bf16> RunWeightedSum(const std::vector<Bf16>& values,
                                 const std::vector<std::uint32_t>& positions,
                                 const std::vector<float>& weights,
                                 std::size_t rows, std::size_t top_k,
                                 std::size_t width,
                                 detail::ExpertSumOrder order) {
  const auto value_gpu = Upload(values);
  const auto weight_gpu = Upload(weights);
  DeviceBuffer position_gpu;
  if (!positions.empty())
    position_gpu = Upload(positions);
  const std::vector<Bf16> filled(rows * width, 0xc29a);  // -77.0
  auto output = Upload(filled);
  detail::WeightedSum(value_gpu.data(),
                      positions.empty() ? nullptr
                                        : static_cast<const std::uint32_t*>(
                                              position_gpu.data()),
                      static_cast<const float*>(weight_gpu.data()),
                      output.data(), rows, top_k, width, order, nullptr);
  Synchronize("weighted sum");
  return Readback<Bf16>(output.data(), rows * width);
}

void WeightedSum() {
  using Order = detail::ExpertSumOrder;
  constexpr Order orders[] = {Order::kBlockY4, Order::kSerial, Order::kPairwise,
                              Order::kThreadVt4};
  // Six terms whose four associations give four different BF16 results
  // (B = 2^24; above it the FP32 spacing is 2, ties go to even):
  // kBlockY4 ((-B+1)+B)+((-3+1)+1) = 0; kSerial -B-3 = -B-4, then +B+1+1+1
  // = -1; kPairwise ((-B-3)+(B+1))+(1+1) = (-B-4+B)+2 = -2; kThreadVt4
  // ((-B+1)+(-3+1)) = -B, +B = 0, +1 = 1.
  const float big = 16777216.F;
  const std::vector<float> terms{-big, -3.F, big, 1.F, 1.F, 1.F};
  const std::vector<float> ones(6, 1.F);
  std::vector<Bf16> values(6);
  for (std::size_t s = 0; s < 6; ++s)
    values[s] = Round(terms[s]);
  const std::map<Order, float> distinct{{Order::kBlockY4, 0.F},
                                        {Order::kSerial, -1.F},
                                        {Order::kPairwise, -2.F},
                                        {Order::kThreadVt4, 1.F}};
  for (const auto order : orders) {
    Require(HostWeightedSum(terms, order) == distinct.at(order),
            "host weighted-sum twin: wrong association");
    const auto actual = RunWeightedSum(values, {}, ones, 1, 6, 1, order);
    Require(Read(actual[0]) == distinct.at(order),
            "weighted sum order " + std::to_string(int(order)) + " gave " +
                std::to_string(Read(actual[0])) + ", expected " +
                std::to_string(distinct.at(order)));
  }
  // Mixed values and weights through a sorted-position map, and the
  // two-term toy shape, each against the host twin bit for bit.
  for (const auto& [rows, top_k, width] :
       {std::tuple<std::size_t, std::size_t, std::size_t>{3, 6, 40},
        {2, 2, 8},
        {2, 8, 5}}) {
    const auto routes = rows * top_k;
    std::vector<Bf16> sorted(routes * width);
    std::vector<float> weights(routes);
    std::vector<std::uint32_t> positions(routes);
    std::uint64_t state = 0x1234567 + rows * 31 + top_k;
    const auto next = [&] {
      state = state * 6364136223846793005ULL + 1442695040888963407ULL;
      return float(state >> 40) / 16777216.F;
    };
    for (auto& value : sorted)
      value = Round(4.F * next() - 2.F);
    for (auto& weight : weights)
      weight = 0.01F + 0.3F * next();
    // A permutation: 7 is coprime with 12, 4 and 16.
    for (std::size_t i = 0; i < routes; ++i)
      positions[i] = static_cast<std::uint32_t>((i * 7 + 5) % routes);
    for (const auto order : orders)
      for (const bool mapped : {true, false}) {
        const auto actual = RunWeightedSum(
            sorted, mapped ? positions : std::vector<std::uint32_t>{}, weights,
            rows, top_k, width, order);
        for (std::size_t r = 0; r < rows; ++r)
          for (std::size_t column = 0; column < width; ++column) {
            std::vector<float> products(top_k);
            for (std::size_t s = 0; s < top_k; ++s) {
              const auto flat = r * top_k + s;
              const auto source = mapped ? positions[flat] : flat;
              const float product =
                  Read(sorted[source * width + column]) * weights[flat];
              products[s] = product;
            }
            const auto expected = Round(HostWeightedSum(products, order));
            Require(actual[r * width + column] == expected,
                    "weighted sum mismatch: order " +
                        std::to_string(int(order)) + " top_k " +
                        std::to_string(top_k) + " row " + std::to_string(r) +
                        " column " + std::to_string(column));
          }
      }
  }
  std::cout << "weighted sum: the four associations differ as specified and "
               "match the host twin\n";
}

// ---------------------------------------------------------------------------
// Toy decoder.

struct ToyTensor {
  std::vector<std::uint64_t> shape;
  std::vector<Bf16> values;
};
using ToyModel = std::map<std::string, ToyTensor, std::less<>>;

DecoderConfig ToyConfig() {
  DecoderConfig c;
  // hidden >= 128 and head_dim == 128: the decoder's own limits (the
  // torch-ordered RMSNorm launch and the RoPE table).
  c.hidden = 128;
  c.intermediate = 96;
  c.expert_intermediate = 32;
  c.shared_intermediate = 64;
  c.layers = 2;
  c.heads = 2;
  c.head_dim = 128;
  c.vocabulary = 16;
  c.experts = 8;
  c.experts_per_token = 2;
  c.first_dense_layers = 1;
  c.epsilon = 1e-6F;
  c.tensor_prefix = "model";
  return c;
}

// The checkpoint's names and shapes (plan 6 P4), at toy sizes.
ToyModel MakeToyModel(const DecoderConfig& c) {
  ToyModel model;
  std::uint64_t state = 0x5eed;
  const auto next = [&] {
    state = state * 6364136223846793005ULL + 1442695040888963407ULL;
    return float(state >> 40) / 16777216.F;
  };
  const auto add = [&](const std::string& name,
                       std::vector<std::uint64_t> shape, float center,
                       float spread) {
    std::size_t count = 1;
    for (const auto dimension : shape)
      count *= dimension;
    ToyTensor tensor{std::move(shape), std::vector<Bf16>(count)};
    for (auto& value : tensor.values)
      value = Round(center + (2.F * next() - 1.F) * spread);
    Require(model.emplace(name, std::move(tensor)).second,
            "duplicate toy tensor " + name);
  };
  const std::uint64_t hidden = c.hidden, attention = c.heads * c.head_dim;
  add("model.embed_tokens.weight", {c.vocabulary, hidden}, 0.F, 1.F);
  for (std::size_t layer = 0; layer < c.layers; ++layer) {
    const auto p = "model.layers." + std::to_string(layer);
    add(p + ".input_layernorm.weight", {hidden}, 1.F, 0.25F);
    add(p + ".post_attention_layernorm.weight", {hidden}, 1.F, 0.25F);
    add(p + ".self_attn.q_proj.weight", {attention, hidden}, 0.F, 0.15F);
    add(p + ".self_attn.k_proj.weight", {attention, hidden}, 0.F, 0.15F);
    add(p + ".self_attn.v_proj.weight", {attention, hidden}, 0.F, 0.15F);
    add(p + ".self_attn.o_proj.weight", {hidden, attention}, 0.F, 0.1F);
    if (layer < c.first_dense_layers) {
      add(p + ".mlp.gate_proj.weight", {c.intermediate, hidden}, 0.F, 0.15F);
      add(p + ".mlp.up_proj.weight", {c.intermediate, hidden}, 0.F, 0.15F);
      add(p + ".mlp.down_proj.weight", {hidden, c.intermediate}, 0.F, 0.15F);
      continue;
    }
    add(p + ".mlp.gate.weight", {c.experts, hidden}, 0.F, 0.2F);
    for (std::size_t e = 0; e < c.experts; ++e) {
      const auto q = p + ".mlp.experts." + std::to_string(e);
      add(q + ".gate_proj.weight", {c.expert_intermediate, hidden}, 0.F, 0.15F);
      add(q + ".up_proj.weight", {c.expert_intermediate, hidden}, 0.F, 0.15F);
      add(q + ".down_proj.weight", {hidden, c.expert_intermediate}, 0.F, 0.2F);
    }
    const auto shared = p + ".mlp.shared_experts";
    add(shared + ".gate_proj.weight", {c.shared_intermediate, hidden}, 0.F,
        0.15F);
    add(shared + ".up_proj.weight", {c.shared_intermediate, hidden}, 0.F,
        0.15F);
    add(shared + ".down_proj.weight", {hidden, c.shared_intermediate}, 0.F,
        0.15F);
  }
  add("model.norm.weight", {hidden}, 1.F, 0.25F);
  add("lm_head.weight", {c.vocabulary, hidden}, 0.F, 0.15F);
  return model;
}

// `requested` records every name the decoder looks up; `float_name`, when
// set, is served with dtype F32 (a deliberately wrong tensor).
unlimited_svg::TensorLookup Lookup(const ToyModel& model,
                                   std::set<std::string>* requested = nullptr,
                                   std::string float_name = {}) {
  return [&model, requested, float_name](std::string_view name) {
    const auto found = model.find(name);
    if (found == model.end())
      throw std::runtime_error("toy model has no tensor " + std::string(name));
    if (requested)
      requested->insert(std::string(name));
    return unlimited_svg::TensorView{
        name == float_name ? gufo::safetensors::Dtype::kF32
                           : gufo::safetensors::Dtype::kBF16,
        found->second.shape, std::as_bytes(std::span(found->second.values))};
  };
}

const ToyTensor& Tensor(const ToyModel& model, const std::string& name) {
  const auto found = model.find(name);
  Require(found != model.end(), "toy model has no tensor " + name);
  return found->second;
}

// ---- Host implementation of plan 3.6, operation by operation.

// output[r][o] = bf16(sum over i of input[r][i] * weight[o][i]), FP32 in
// index order. The device GEMM's order is its own: compare with tolerance.
std::vector<Bf16> HostLinear(const Bf16* input, std::size_t rows,
                             std::size_t in, const ToyTensor& weight) {
  Require(weight.shape.size() == 2 && weight.shape[1] == in,
          "host linear: weight shape");
  const auto out = static_cast<std::size_t>(weight.shape[0]);
  std::vector<Bf16> result(rows * out);
  for (std::size_t r = 0; r < rows; ++r)
    for (std::size_t o = 0; o < out; ++o) {
      float sum = 0.F;
      for (std::size_t i = 0; i < in; ++i) {
        const float product =
            Read(input[r * in + i]) * Read(weight.values[o * in + i]);
        sum += product;
      }
      result[r * out + o] = Round(sum);
    }
  return result;
}

// Twin of native_ops.hip's TorchRmsKernel and its launch geometry for rows
// that span whole 32-lane waves: per lane four FP32 accumulators of squares,
// then shared-memory halving down to 32 lanes, then a shuffle-down tree;
// ::rsqrt in FP64. Exact, so the decoder's norms are compared bit for bit.
std::vector<Bf16> HostRmsNorm(const Bf16* input, std::size_t rows,
                              std::size_t width, const ToyTensor& weight,
                              float epsilon) {
  const std::size_t dim0 =
      std::min<std::size_t>(std::bit_floor(width / 4), 512);
  const std::size_t dim1 = std::min<std::size_t>(std::bit_floor(rows), 512);
  const std::size_t initial = std::min<std::size_t>(dim0, 32);
  const std::size_t height = std::min<std::size_t>(dim1, 512 / initial);
  const std::size_t lanes = std::min<std::size_t>(dim0, 512 / height);
  Require(width % 4 == 0 && lanes >= 32,
          "host RMSNorm twin covers whole-wave rows only");
  const float factor = float(rows) / float(rows * width);
  std::vector<Bf16> result(rows * width);
  for (std::size_t row = 0; row < rows; ++row) {
    const Bf16* x = input + row * width;
    std::vector<float> partial(lanes);
    for (std::size_t lane = 0; lane < lanes; ++lane) {
      float values[4] = {0.F, 0.F, 0.F, 0.F};
      for (std::size_t vector = lane; vector < width / 4; vector += lanes)
        for (std::size_t j = 0; j < 4; ++j) {
          const float value = Read(x[vector * 4 + j]);
          const float square = value * value;
          values[j] += square;
        }
      float sum = values[0];
      for (std::size_t j = 1; j < 4; ++j)
        sum += values[j];
      partial[lane] = sum;
    }
    for (std::size_t offset = lanes / 2; offset >= 32; offset /= 2)
      for (std::size_t lane = 0; lane < offset; ++lane)
        partial[lane] = partial[lane] + partial[lane + offset];
    std::vector<float> wave(partial.begin(), partial.begin() + 32);
    for (std::size_t offset = 1; offset < 32; offset *= 2) {
      auto next = wave;
      for (std::size_t lane = 0; lane + offset < 32; ++lane)
        next[lane] = wave[lane] + wave[lane + offset];
      wave = std::move(next);
    }
    const float variance = wave[0] * factor;
    const float stabilized = variance + epsilon;
    const auto inverse =
        static_cast<float>(1.0 / std::sqrt(static_cast<double>(stabilized)));
    for (std::size_t i = 0; i < width; ++i)
      result[row * width + i] =
          Round(Rounded(Read(x[i]) * inverse) * Read(weight.values[i]));
  }
  return result;
}

// Twin of native_ops.hip's RopeKernel with the table of rope_table.hpp.
void HostRope(std::vector<Bf16>& values, std::size_t rows, std::size_t heads,
              std::size_t dimension, std::size_t start) {
  const auto& table = native::detail::kRopeInverseFrequencyBits;
  Require(dimension == 2 * table.size(), "host RoPE: head width");
  for (std::size_t row = 0; row < rows; ++row)
    for (std::size_t head = 0; head < heads; ++head) {
      Bf16* v = values.data() + (row * heads + head) * dimension;
      for (std::size_t i = 0; i < dimension / 2; ++i) {
        const float angle = float(start + row) * std::bit_cast<float>(table[i]);
        const float cosine = Rounded(std::cos(angle));
        const float sine = Rounded(std::sin(angle));
        const float x = Read(v[i]);
        const float y = Read(v[i + dimension / 2]);
        v[i] = Round(Rounded(x * cosine) + Rounded(-y * sine));
        v[i + dimension / 2] = Round(Rounded(y * cosine) + Rounded(x * sine));
      }
    }
}

// Twin of EagerWarpSoftmaxKernel (keys <= 2048): BF16 probabilities.
std::vector<float> HostSoftmax(const std::vector<float>& scores) {
  const std::size_t keys = scores.size();
  const std::size_t power = std::size_t{1} << std::bit_width(keys - 1);
  const std::size_t warp = std::min<std::size_t>(power, 32);
  const std::size_t iterations = power / warp;
  std::vector<float> values(power, -INFINITY);
  std::copy(scores.begin(), scores.end(), values.begin());
  float maximum = -INFINITY;
  for (const float value : values)
    maximum = maximum > value ? maximum : value;
  std::vector<float> exponentials(power);
  for (std::size_t i = 0; i < power; ++i)
    exponentials[i] = std::exp(values[i] - maximum);
  std::vector<float> lane(warp, 0.F);
  for (std::size_t l = 0; l < warp; ++l)
    for (std::size_t i = 0; i < iterations; ++i)
      lane[l] += exponentials[l + i * warp];
  for (std::size_t offset = warp / 2; offset; offset /= 2) {
    std::vector<float> next(warp);
    for (std::size_t l = 0; l < warp; ++l)
      next[l] = lane[l] + lane[l ^ offset];
    lane = std::move(next);
  }
  std::vector<float> probabilities(keys);
  for (std::size_t k = 0; k < keys; ++k)
    probabilities[k] = Rounded(exponentials[k] / lane[0]);
  return probabilities;
}

// Eager causal attention over the device's own K and V cache rows
// 0..start+rows-1 (token-major [position][heads * dimension]).
std::vector<Bf16> HostAttention(const std::vector<Bf16>& query,
                                const std::vector<Bf16>& keys,
                                const std::vector<Bf16>& values,
                                std::size_t rows, std::size_t start,
                                std::size_t heads, std::size_t dimension) {
  const auto width = heads * dimension;
  const auto count = start + rows;
  const float scale = 1.F / std::sqrt(float(dimension));
  const float masked = Read(0xff7f);
  std::vector<Bf16> result(rows * width);
  for (std::size_t r = 0; r < rows; ++r)
    for (std::size_t h = 0; h < heads; ++h) {
      std::vector<float> scores(count);
      for (std::size_t k = 0; k < count; ++k) {
        if (k > start + r) {
          scores[k] = masked;
          continue;
        }
        float dot = 0.F;
        for (std::size_t d = 0; d < dimension; ++d) {
          const float product = Read(query[r * width + h * dimension + d]) *
                                Read(keys[k * width + h * dimension + d]);
          dot += product;
        }
        scores[k] = Rounded(Rounded(dot) * scale);
      }
      const auto probabilities = HostSoftmax(scores);
      for (std::size_t d = 0; d < dimension; ++d) {
        float sum = 0.F;
        for (std::size_t k = 0; k < count; ++k) {
          const float product =
              probabilities[k] * Read(values[k * width + h * dimension + d]);
          sum += product;
        }
        result[r * width + h * dimension + d] = Round(sum);
      }
    }
  return result;
}

std::vector<Bf16> HostAdd(std::span<const Bf16> left,
                          std::span<const Bf16> right) {
  std::vector<Bf16> result(left.size());
  for (std::size_t i = 0; i < left.size(); ++i)
    result[i] = Round(Read(left[i]) + Read(right[i]));
  return result;
}

// down(bf16(bf16(silu(gate(x))) * up(x))).
std::vector<Bf16> HostMlp(const Bf16* input, std::size_t rows,
                          std::size_t hidden, const ToyModel& model,
                          const std::string& prefix) {
  const std::string gate_name = prefix + ".gate_proj.weight";
  const auto& gate = Tensor(model, gate_name);
  const auto gate_out = HostLinear(input, rows, hidden, gate);
  const auto up_out = HostLinear(input, rows, hidden,
                                 Tensor(model, prefix + ".up_proj.weight"));
  std::vector<Bf16> activation(gate_out.size());
  for (std::size_t i = 0; i < activation.size(); ++i) {
    const float x = Read(gate_out[i]);
    activation[i] = Round(Rounded(x / (1.F + std::exp(-x))) * Read(up_out[i]));
  }
  return HostLinear(activation.data(), rows,
                    static_cast<std::size_t>(gate.shape[0]),
                    Tensor(model, prefix + ".down_proj.weight"));
}

// ---- Observed stages and their comparison.

struct Stage {
  std::vector<std::byte> bytes;
  std::size_t rows = 0, width = 0;
  StageDtype dtype{};
  template<typename T>
  std::vector<T> As() const {
    Require(bytes.size() == rows * width * sizeof(T), "stage element size");
    std::vector<T> result(rows * width);
    std::memcpy(result.data(), bytes.data(), bytes.size());
    return result;
  }
};
using Stages = std::map<std::string, Stage, std::less<>>;

unlimited_svg::StageObserver Recorder(Stages& stages) {
  return [&stages](std::string_view name, const void* values, std::size_t rows,
                   std::size_t width, StageDtype dtype) {
    const std::size_t element = dtype == StageDtype::kBf16    ? 2
                                : dtype == StageDtype::kUint8 ? 1
                                                              : 4;
    Stage stage{std::vector<std::byte>(rows * width * element), rows, width,
                dtype};
    native::Check(hipMemcpy(stage.bytes.data(), values, stage.bytes.size(),
                            hipMemcpyDeviceToHost),
                  "read observed stage");
    Require(stages.emplace(std::string(name), std::move(stage)).second,
            "stage observed twice: " + std::string(name));
  };
}

const Stage& Get(const Stages& stages, const std::string& name,
                 std::size_t rows, std::size_t width, StageDtype dtype) {
  const auto found = stages.find(name);
  Require(found != stages.end(), "stage not observed: " + name);
  Require(found->second.rows == rows && found->second.width == width &&
              found->second.dtype == dtype,
          "stage " + name + " has the wrong shape or dtype");
  return found->second;
}

// `ulps` BF16 units at the larger magnitude, or `floor_fraction` of the
// stage's largest host magnitude near cancellation.
void Compare(const std::string& name, std::span<const Bf16> device,
             std::span<const Bf16> host, float ulps, float floor_fraction) {
  Require(device.size() == host.size(), name + ": size");
  float scale = 0.F;
  for (const auto value : host)
    scale = std::max(scale, std::fabs(Read(value)));
  const float floor = floor_fraction * scale;
  std::size_t exact = 0;
  float worst = 0.F;
  for (std::size_t i = 0; i < host.size(); ++i) {
    const float d = Read(device[i]), h = Read(host[i]);
    if (d == h) {
      ++exact;
      continue;
    }
    const float difference = std::fabs(d - h);
    const float allowed = std::max(
        ulps * Bf16Spacing(std::max(std::fabs(d), std::fabs(h))), floor);
    Require(std::isfinite(d) && difference <= allowed,
            name + " element " + std::to_string(i) + ": device " + Text(d) +
                ", host " + Text(h));
    worst = std::max(worst, difference);
  }
  std::cout << "  " << name << ": " << exact << " of " << host.size()
            << " equal, largest difference " << worst << '\n';
}
void Identical(const std::string& name, std::span<const Bf16> device,
               std::span<const Bf16> host) {
  Require(device.size() == host.size(), name + ": size");
  for (std::size_t i = 0; i < host.size(); ++i)
    Require(device[i] == host[i], name + " element " + std::to_string(i) +
                                      ": device " + Text(Read(device[i])) +
                                      ", host " + Text(Read(host[i])));
}

struct KvSnapshot {
  std::vector<std::vector<Bf16>> keys, values;  // per layer [capacity][width]
};
constexpr Bf16 kSentinel = 0xc29a;  // -77.0, never written by the decoder

KvSnapshot ReadKv(const std::vector<DeviceBuffer>& keys,
                  const std::vector<DeviceBuffer>& values, std::size_t count) {
  KvSnapshot result;
  for (std::size_t layer = 0; layer < keys.size(); ++layer) {
    result.keys.push_back(Readback<Bf16>(keys[layer].data(), count));
    result.values.push_back(Readback<Bf16>(values[layer].data(), count));
  }
  return result;
}

// Checks one Forward of `rows` rows at `start` from its observed stages and
// the KV cache after it.
void VerifyForward(const std::string& label, const ToyModel& model,
                   const DecoderConfig& c, const Stages& stages,
                   const KvSnapshot& kv, std::size_t start, std::size_t rows,
                   std::size_t capacity,
                   const std::vector<std::uint32_t>& tokens) {
  std::cout << label << ":\n";
  const auto hidden = c.hidden;
  const auto width = c.heads * c.head_dim;
  const auto top_k = c.experts_per_token;
  std::set<std::string> expected{"input_embeds", "final_norm", "logits"};
  for (std::size_t layer = 0; layer < c.layers; ++layer) {
    const auto p = "layer." + std::to_string(layer);
    expected.insert({p + ".attn_out", p + ".mlp_out", p + ".out"});
    if (layer >= c.first_dense_layers)
      expected.insert({p + ".router.experts", p + ".router.weights"});
  }
  std::set<std::string> observed;
  for (const auto& [name, stage] : stages)
    observed.insert(name);
  Require(observed == expected, label + ": unexpected set of stages");

  auto x =
      Get(stages, "input_embeds", rows, hidden, StageDtype::kBf16).As<Bf16>();
  const auto& table = Tensor(model, "model.embed_tokens.weight").values;
  for (std::size_t r = 0; r < rows; ++r)
    Identical(label + " input_embeds row " + std::to_string(r),
              std::span(x).subspan(r * hidden, hidden),
              std::span(table).subspan(tokens[r] * hidden, hidden));
  for (std::size_t layer = 0; layer < c.layers; ++layer) {
    const auto stage = "layer." + std::to_string(layer);
    const auto p = "model.layers." + std::to_string(layer);
    const auto n =
        HostRmsNorm(x.data(), rows, hidden,
                    Tensor(model, p + ".input_layernorm.weight"), c.epsilon);
    auto q = HostLinear(n.data(), rows, hidden,
                        Tensor(model, p + ".self_attn.q_proj.weight"));
    auto k = HostLinear(n.data(), rows, hidden,
                        Tensor(model, p + ".self_attn.k_proj.weight"));
    const auto v = HostLinear(n.data(), rows, hidden,
                              Tensor(model, p + ".self_attn.v_proj.weight"));
    HostRope(q, rows, c.heads, c.head_dim, start);
    HostRope(k, rows, c.heads, c.head_dim, start);
    const auto written =
        std::span(kv.keys[layer]).subspan(start * width, rows * width);
    Compare(label + " " + stage + " K cache", written, k, 3.F, 1.F / 256.F);
    Compare(label + " " + stage + " V cache",
            std::span(kv.values[layer]).subspan(start * width, rows * width), v,
            1.F, 1.F / 4096.F);
    for (std::size_t i = (start + rows) * width; i < capacity * width; ++i)
      Require(
          kv.keys[layer][i] == kSentinel && kv.values[layer][i] == kSentinel,
          label + ": KV written past the new rows");
    const auto attention = HostAttention(q, kv.keys[layer], kv.values[layer],
                                         rows, start, c.heads, c.head_dim);
    const auto attn_out =
        HostLinear(attention.data(), rows, width,
                   Tensor(model, p + ".self_attn.o_proj.weight"));
    const auto device_attn =
        Get(stages, stage + ".attn_out", rows, hidden, StageDtype::kBf16)
            .As<Bf16>();
    Compare(label + " " + stage + ".attn_out", device_attn, attn_out, 8.F,
            1.F / 64.F);
    const auto h = HostAdd(x, device_attn);
    const auto n2 = HostRmsNorm(
        h.data(), rows, hidden,
        Tensor(model, p + ".post_attention_layernorm.weight"), c.epsilon);
    std::vector<Bf16> mlp;
    if (layer < c.first_dense_layers) {
      mlp = HostMlp(n2.data(), rows, hidden, model, p + ".mlp");
    } else {
      const auto ids = Get(stages, stage + ".router.experts", rows, top_k,
                           StageDtype::kUint32)
                           .As<std::uint32_t>();
      const auto weights = Get(stages, stage + ".router.weights", rows, top_k,
                               StageDtype::kFloat32)
                               .As<float>();
      const auto logits = HostLinear(n2.data(), rows, hidden,
                                     Tensor(model, p + ".mlp.gate.weight"));
      std::vector<float> widened(logits.size());
      for (std::size_t i = 0; i < logits.size(); ++i)
        widened[i] = Read(logits[i]);
      const auto routes = HostRoute(widened, rows, c.experts, top_k,
                                    detail::RouterSumOrder::kTorchWarp);
      std::size_t same = 0;
      for (std::size_t r = 0; r < rows; ++r) {
        const float* probabilities =
            routes.probabilities.data() + r * c.experts;
        for (std::size_t s = 0; s < top_k; ++s) {
          const auto i = r * top_k + s;
          const auto where = label + " " + stage + " row " + std::to_string(r) +
                             " slot " + std::to_string(s);
          Require(ids[i] < c.experts, where + ": expert out of range");
          for (std::size_t t = 0; t < s; ++t)
            Require(ids[r * top_k + t] != ids[i], where + ": repeated expert");
          Require(std::isfinite(weights[i]) && weights[i] > 0.F &&
                      (!s || weights[i] <= weights[i - 1]),
                  where + ": weights must be positive and descending");
          const float chosen = probabilities[ids[i]];
          const float host_best = probabilities[routes.experts[i]];
          // The host's logits may differ by a BF16 unit: accept another
          // expert only where the host itself sees a near-tie.
          Require(ids[i] == routes.experts[i] ||
                      std::fabs(chosen - host_best) <= host_best / 32.F,
                  where + ": expert " + std::to_string(ids[i]) +
                      ", host expert " + std::to_string(routes.experts[i]));
          same += ids[i] == routes.experts[i];
          Require(std::fabs(weights[i] - chosen) <= chosen / 32.F + 1e-6F,
                  where + ": weight " + Text(weights[i]) + ", host " +
                      Text(chosen));
        }
      }
      std::cout << "  " << label << " " << stage << " router: " << same
                << " of " << rows * top_k << " ids equal to the host's\n";
      // The routed sum with the device's own ids and weights. Two terms:
      // every association is e0 + e1.
      std::vector<Bf16> weighted(rows * hidden);
      for (std::size_t r = 0; r < rows; ++r) {
        std::vector<std::vector<Bf16>> outputs;
        for (std::size_t s = 0; s < top_k; ++s)
          outputs.push_back(HostMlp(
              n2.data() + r * hidden, 1, hidden, model,
              p + ".mlp.experts." + std::to_string(ids[r * top_k + s])));
        for (std::size_t column = 0; column < hidden; ++column) {
          std::vector<float> products(top_k);
          for (std::size_t s = 0; s < top_k; ++s) {
            const float product =
                Read(outputs[s][column]) * weights[r * top_k + s];
            products[s] = product;
          }
          weighted[r * hidden + column] =
              Round(HostWeightedSum(products, detail::ExpertSumOrder::kSerial));
        }
      }
      const auto shared =
          HostMlp(n2.data(), rows, hidden, model, p + ".mlp.shared_experts");
      mlp = HostAdd(weighted, shared);
    }
    const auto device_mlp =
        Get(stages, stage + ".mlp_out", rows, hidden, StageDtype::kBf16)
            .As<Bf16>();
    Compare(label + " " + stage + ".mlp_out", device_mlp, mlp, 8.F, 1.F / 64.F);
    const auto out = HostAdd(h, device_mlp);
    x = Get(stages, stage + ".out", rows, hidden, StageDtype::kBf16).As<Bf16>();
    Identical(label + " " + stage + ".out", x, out);
  }
  const auto final_norm =
      Get(stages, "final_norm", rows, hidden, StageDtype::kBf16).As<Bf16>();
  Identical(label + " final_norm", final_norm,
            HostRmsNorm(x.data(), rows, hidden,
                        Tensor(model, "model.norm.weight"), c.epsilon));
  const auto logits =
      Get(stages, "logits", 1, c.vocabulary, StageDtype::kFloat32).As<float>();
  std::vector<Bf16> logit_bits(logits.size());
  for (std::size_t i = 0; i < logits.size(); ++i) {
    const auto bits = std::bit_cast<std::uint32_t>(logits[i]);
    Require((bits & 0xffffU) == 0, label + ": a logit is not a BF16 value");
    logit_bits[i] = static_cast<Bf16>(bits >> 16);
  }
  Compare(label + " logits", logit_bits,
          HostLinear(final_norm.data() + (rows - 1) * hidden, 1, hidden,
                     Tensor(model, "lm_head.weight")),
          1.F, 1.F / 4096.F);
}

template<typename Exception, typename Function>
std::string Throws(Function&& function, const std::string& what) {
  try {
    function();
  } catch (const Exception& error) {
    return error.what();
  }
  throw std::runtime_error(what + " did not throw");
}

void ToyDecoder() {
  const auto c = ToyConfig();
  const auto model = MakeToyModel(c);
  constexpr std::size_t capacity = 8, prompt = 5;
  const auto width = c.heads * c.head_dim;
  native::Blas blas;
  std::set<std::string> requested;
  unlimited_svg::TextDecoder decoder(Lookup(model, &requested), blas, c);

  // The loader asks for exactly the checkpoint's names (here 46 at toy
  // size) and holds exactly their bytes plus the 64 RoPE frequencies.
  std::set<std::string> names;
  std::size_t tensor_bytes = 0;
  for (const auto& [name, tensor] : model) {
    names.insert(name);
    tensor_bytes += tensor.values.size() * sizeof(Bf16);
  }
  Require(requested == names,
          "the decoder did not load exactly the toy "
          "checkpoint's tensors");
  Require(names.size() == 46, "toy tensor count");
  Require(decoder.ResidentBytes() == tensor_bytes + 64 * sizeof(float),
          "ResidentBytes is not the uploaded tensor bytes");

  // Scratch: the claim formula and what Reserve allocates.
  Require(decoder.ScratchBytesForRows(capacity, capacity) ==
              detail::DecoderScratchBytes(c, capacity, capacity),
          "ScratchBytesForRows formula");
  decoder.Reserve(capacity, capacity);
  // Own scratch, bf16 logits of every reserved row (the prefill head) and
  // FP32 logits of one row.
  Require(decoder.ScratchBytes() ==
              detail::ScratchSizesForRows(capacity, c).Total() +
                  capacity * c.vocabulary * 2 + c.vocabulary * 4,
          "Reserve did not allocate the scratch of ScratchSizesForRows");
  (void)Throws<std::invalid_argument>([&] { decoder.Reserve(5, 4); },
                                      "Reserve with fewer keys than rows");

  std::vector<DeviceBuffer> keys, values;
  std::vector<unlimited_svg::LayerKv> layers;
  const std::vector<Bf16> sentinel(capacity * width, kSentinel);
  for (std::size_t layer = 0; layer < c.layers; ++layer) {
    keys.push_back(Upload(sentinel));
    values.push_back(Upload(sentinel));
    layers.push_back({keys.back().data(), values.back().data()});
  }
  const unlimited_svg::KvView view{
      std::span<const unlimited_svg::LayerKv>(layers), capacity};

  // Prefill: five rows at position 0 (grouped experts, gather, positions).
  const std::vector<std::uint32_t> prompt_tokens{3, 0, 15, 7, 7};
  const auto token_gpu = Upload(prompt_tokens);
  auto* embedded = decoder.Embed(
      static_cast<const std::uint32_t*>(token_gpu.data()), prompt, nullptr);
  Stages prefill;
  const auto output = decoder.Forward(embedded, prompt, 0, view, false, nullptr,
                                      {}, Recorder(prefill));
  Synchronize("prefill");
  Require(output.rows == prompt && output.logit_rows == 1 && output.logits &&
              output.unnormalized_hidden && output.normalized_hidden,
          "prefill output fields");
  Require(Readback<Bf16>(output.unnormalized_hidden, prompt * c.hidden) ==
              prefill.at("layer.1.out").As<Bf16>(),
          "unnormalized_hidden is not the last layer's output");
  Require(Readback<Bf16>(output.normalized_hidden, prompt * c.hidden) ==
              prefill.at("final_norm").As<Bf16>(),
          "normalized_hidden is not the final norm");
  Require(Readback<float>(output.logits, c.vocabulary) ==
              prefill.at("logits").As<float>(),
          "logits differ from the observed stage");
  VerifyForward("prefill", model, c, prefill,
                ReadKv(keys, values, capacity * width), 0, prompt, capacity,
                prompt_tokens);

  // Two decode steps (one row: no gather, one-query attention).
  std::size_t position = prompt;
  for (const std::uint32_t token : {9U, 2U}) {
    const std::vector<std::uint32_t> one{token};
    const auto one_gpu = Upload(one);
    auto* row = decoder.Embed(static_cast<const std::uint32_t*>(one_gpu.data()),
                              1, nullptr);
    Stages step;
    const auto result = decoder.Forward(row, 1, position, view, false, nullptr,
                                        {}, Recorder(step));
    Synchronize("decode");
    Require(result.rows == 1 && result.logit_rows == 1, "decode output rows");
    VerifyForward("decode at " + std::to_string(position), model, c, step,
                  ReadKv(keys, values, capacity * width), position, 1, capacity,
                  one);
    ++position;
  }
  // Everything the decoder and its attention hold stays within the claim.
  Require(
      decoder.ScratchBytes() <= decoder.ScratchBytesForRows(capacity, capacity),
      "scratch in use exceeds ScratchBytesForRows");

  // Project of several rows: each row is lm_head of its normalized row.
  const auto normalized = prefill.at("final_norm").As<Bf16>();
  const auto normalized_gpu = Upload(normalized);
  const auto* all = decoder.Project(normalized_gpu.data(), prompt, nullptr);
  Synchronize("project");
  const auto projected = Readback<float>(all, prompt * c.vocabulary);
  std::vector<Bf16> projected_bits(projected.size());
  for (std::size_t i = 0; i < projected.size(); ++i) {
    const auto bits = std::bit_cast<std::uint32_t>(projected[i]);
    Require((bits & 0xffffU) == 0, "Project: a logit is not a BF16 value");
    projected_bits[i] = static_cast<Bf16>(bits >> 16);
  }
  Compare("Project of five rows", projected_bits,
          HostLinear(normalized.data(), prompt, c.hidden,
                     Tensor(model, "lm_head.weight")),
          1.F, 1.F / 4096.F);

  // Cancellation is polled before each layer and leaves the later layers
  // untouched.
  {
    std::vector<DeviceBuffer> fresh_keys, fresh_values;
    std::vector<unlimited_svg::LayerKv> fresh;
    for (std::size_t layer = 0; layer < c.layers; ++layer) {
      fresh_keys.push_back(Upload(sentinel));
      fresh_values.push_back(Upload(sentinel));
      fresh.push_back({fresh_keys.back().data(), fresh_values.back().data()});
    }
    const unlimited_svg::KvView fresh_view{
        std::span<const unlimited_svg::LayerKv>(fresh), capacity};
    const std::vector<std::uint32_t> one{4};
    const auto one_gpu = Upload(one);
    auto* row = decoder.Embed(static_cast<const std::uint32_t*>(one_gpu.data()),
                              1, nullptr);
    std::size_t polls = 0;
    const auto message = Throws<std::runtime_error>(
        [&] {
          (void)decoder.Forward(row, 1, 0, fresh_view, false, nullptr,
                                [&] { return ++polls == 2; });
        },
        "a cancelled Forward");
    Require(message == "generation cancelled" && polls == 2,
            "cancellation: message '" + message + "' after " +
                std::to_string(polls) + " polls");
    const auto snapshot = ReadKv(fresh_keys, fresh_values, capacity * width);
    Require(snapshot.keys[0][0] != kSentinel,
            "cancellation: layer 0 did not run");
    Require(
        snapshot.keys[1][0] == kSentinel && snapshot.values[1][0] == kSentinel,
        "cancellation: layer 1 ran after cancellation");
  }

  // Arguments outside the KV view.
  (void)Throws<std::invalid_argument>(
      [&] {
        (void)decoder.Forward(embedded, 2, capacity - 1, view, false, nullptr);
      },
      "Forward past the KV capacity");
  const unlimited_svg::KvView short_view{
      std::span<const unlimited_svg::LayerKv>(layers).first(1), capacity};
  (void)Throws<std::invalid_argument>(
      [&] {
        (void)decoder.Forward(embedded, 1, 0, short_view, false, nullptr);
      },
      "Forward with one layer's KV");
  std::cout << "toy decoder: prefill, two decode steps, Project, "
               "cancellation and argument checks passed\n";
}

// --svg-precision fp32 on the toy checkpoint: FP32 stages, FP32 KV rows,
// the scratch claim, and the cached path against a whole prefill. Prefill of
// five rows then two decode steps must give the same FP32 KV rows and last
// logits as one prefill of all seven rows, up to FP32 summation order (a
// bf16 rounding anywhere would differ by about 2^-9).
void ToyDecoderF32() {
  auto c = ToyConfig();
  c.precision = unlimited_svg::Precision::kFp32;
  const auto model = MakeToyModel(c);
  constexpr std::size_t capacity = 8;
  const auto width = c.heads * c.head_dim;
  native::Blas blas;
  unlimited_svg::TextDecoder decoder(Lookup(model), blas, c);
  Require(decoder.ScratchBytesForRows(capacity, capacity) ==
              detail::DecoderScratchBytes(c, capacity, capacity),
          "fp32 ScratchBytesForRows formula");
  decoder.Reserve(capacity, capacity);
  Require(
      decoder.ScratchBytes() <= decoder.ScratchBytesForRows(capacity, capacity),
      "fp32 Reserve exceeds ScratchBytesForRows");

  struct Kv {
    std::vector<DeviceBuffer> keys, values;
    std::vector<unlimited_svg::LayerKv> layers;
  };
  const auto make_kv = [&] {
    Kv kv;
    const std::vector<float> empty(capacity * width, -77.F);
    for (std::size_t layer = 0; layer < c.layers; ++layer) {
      kv.keys.push_back(Upload(empty));
      kv.values.push_back(Upload(empty));
      kv.layers.push_back({kv.keys.back().data(), kv.values.back().data()});
    }
    return kv;
  };
  const std::vector<std::uint32_t> tokens{3, 0, 15, 7, 7, 9, 2};
  const auto run = [&](Kv& kv, std::size_t first_rows) {
    const unlimited_svg::KvView view{
        std::span<const unlimited_svg::LayerKv>(kv.layers), capacity};
    std::vector<float> logits;
    std::size_t position = 0;
    while (position < tokens.size()) {
      const auto rows = position ? std::size_t{1} : first_rows;
      const std::vector<std::uint32_t> chunk(tokens.begin() + position,
                                             tokens.begin() + position + rows);
      const auto chunk_gpu = Upload(chunk);
      auto* embedded = decoder.Embed(
          static_cast<const std::uint32_t*>(chunk_gpu.data()), rows, nullptr);
      Stages stages;
      const auto output = decoder.Forward(embedded, rows, position, view, false,
                                          nullptr, {}, Recorder(stages));
      Synchronize("fp32 forward");
      for (const auto* name : {"input_embeds", "layer.0.out", "layer.1.out",
                               "final_norm", "logits"})
        Require(stages.at(name).dtype == StageDtype::kFloat32,
                std::string("fp32 stage ") + name + " is not FP32");
      logits = Readback<float>(output.logits, c.vocabulary);
      position += rows;
    }
    return logits;
  };
  auto cached = make_kv();
  const auto stepped = run(cached, 5);
  auto whole_kv = make_kv();
  const auto whole = run(whole_kv, tokens.size());
  const auto close = [](float a, float b, float scale) {
    return std::fabs(a - b) <= 1e-5F * std::max(scale, 1.F);
  };
  float logit_scale = 0;
  for (const auto value : whole)
    logit_scale = std::max(logit_scale, std::fabs(value));
  for (std::size_t i = 0; i < whole.size(); ++i)
    Require(close(stepped[i], whole[i], logit_scale),
            "fp32 cached decode logit " + std::to_string(i) + ": " +
                Text(stepped[i]) + " vs whole prefill " + Text(whole[i]));
  for (std::size_t layer = 0; layer < c.layers; ++layer) {
    const auto a = Readback<float>(cached.keys[layer].data(), capacity * width);
    const auto b =
        Readback<float>(whole_kv.keys[layer].data(), capacity * width);
    const auto va =
        Readback<float>(cached.values[layer].data(), capacity * width);
    const auto vb =
        Readback<float>(whole_kv.values[layer].data(), capacity * width);
    for (std::size_t i = 0; i < tokens.size() * width; ++i) {
      Require(close(a[i], b[i], std::fabs(b[i])) &&
                  close(va[i], vb[i], std::fabs(vb[i])),
              "fp32 KV row " + std::to_string(i / width) + " of layer " +
                  std::to_string(layer) + " differs between the paths");
    }
    Require(a[tokens.size() * width] == -77.F,
            "fp32 KV: a row past the tokens was written");
  }
  Require(
      decoder.ScratchBytes() <= decoder.ScratchBytesForRows(capacity, capacity),
      "fp32 scratch in use exceeds ScratchBytesForRows");
  std::cout << "toy decoder fp32: FP32 stages and KV, cached decode equals "
               "the whole prefill within FP32 order, scratch within the "
               "claim\n";
}

// Wrong tensors and configurations are refused with the tensor's name.
void Refusals() {
  const auto c = ToyConfig();
  native::Blas blas;
  auto model = MakeToyModel(c);
  {
    auto broken = model;
    const std::string name = "model.layers.1.mlp.experts.5.down_proj.weight";
    auto& tensor = broken.at(name);
    tensor.shape = {c.hidden, c.expert_intermediate - 1};
    tensor.values.resize(c.hidden * (c.expert_intermediate - 1));
    const auto message = Throws<std::runtime_error>(
        [&] { unlimited_svg::TextDecoder decoder(Lookup(broken), blas, c); },
        "a wrong expert shape");
    Require(message.find(name) != std::string::npos,
            "the shape error does not name the tensor: " + message);
  }
  {
    const std::string name = "model.norm.weight";
    const auto message = Throws<std::runtime_error>(
        [&] {
          unlimited_svg::TextDecoder decoder(Lookup(model, nullptr, name), blas,
                                             c);
        },
        "an F32 tensor");
    Require(message.find(name) != std::string::npos,
            "the dtype error does not name the tensor: " + message);
  }
  for (const auto& mutate : std::vector<std::function<void(DecoderConfig&)>>{
           [](DecoderConfig& d) { d.head_dim = 64; },
           [](DecoderConfig& d) { d.hidden = 64; },
           [](DecoderConfig& d) { d.experts_per_token = 9; },
           [](DecoderConfig& d) { d.experts = 129; },
           [](DecoderConfig& d) { d.first_dense_layers = 3; }}) {
    auto config = c;
    mutate(config);
    (void)Throws<std::invalid_argument>(
        [&] {
          unlimited_svg::TextDecoder decoder(Lookup(model), blas, config);
        },
        "an invalid decoder configuration");
  }
  std::cout << "refusals: wrong shape, wrong dtype and invalid "
               "configurations\n";
}

// The resource claim of the checkpoint's decoder at its native context,
// evaluated by hand (P4 report, amended by I1 for the prefill head):
// 1060 * 97,632 own bytes per row, 1060 * 129,280 * 2 bf16 logit bytes (the
// head projects every prefill row) and 129,280 * 4 FP32 logit bytes,
// 1060 * 1060 * 10 * 2 score bytes and 32768 * 10 * 128 * 2 bytes of
// one-query value copy.
void ClaimFormula() {
  const unlimited_svg::DecoderConfig checkpoint;
  Require(detail::ScratchSizesForRows(1, checkpoint).Total() == 97632,
          "per-row decoder scratch of the checkpoint");
  const auto bytes = detail::DecoderScratchBytes(
      checkpoint, unlimited_svg::kPromptTokens, unlimited_svg::kNativeContext);
  Require(bytes == 484438720,
          "ScratchBytesForRows(1060, 32768) is " + std::to_string(bytes));
  std::cout << "decoder scratch claim at 1060 rows and 32768 keys: " << bytes
            << " bytes\n";
}
}  // namespace

int main() {
  try {
    int devices = 0;
    if (hipGetDeviceCount(&devices) != hipSuccess || devices < 1)
      throw std::runtime_error("no HIP device: this is a GPU test");
    ClaimFormula();
    Router();
    WeightedSum();
    ToyDecoder();
    ToyDecoderF32();
    Refusals();
    std::cout << "text_ops: router, weighted sum and toy decoder passed\n";
  } catch (const std::exception& error) {
    std::cerr << "text_ops: " << error.what() << '\n';
    return 1;
  }
  return 0;
}
