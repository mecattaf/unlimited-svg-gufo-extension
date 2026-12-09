// The DeepSeek-V2 MoE decoder of plan section 3.6. Adapted from
// mecattaf/hy-memory-gufo-extension by its author (MIT in this repository),
// src/hymemory/text.hip:
// hymemory's Forward and kernel call sequence, with this model's layer
// structure (query heads equal to key/value heads, a dense layer 0,
// softmax-routed MoE layers with shared experts and no expert-correction
// bias) and two kernels of its own: the router and the FP32 weighted expert
// sum. The router follows the reduction order of PyTorch's
// PersistentSoftmax.cuh at a8ec1f47c5b233927bf23f5cd8f68db3475af226
// (BSD-3-Clause, notice in third_party/pytorch-LICENSE), as
// native_ops.hip's EagerWarpSoftmaxKernel does.

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "launch_geometry.hpp"
#include "native_ops.hpp"
#include "text.hpp"
#include "text_internal.hpp"

// The reference multiplies expert outputs by their weights and sums them in
// separate kernels, so every product is rounded to FP32 on its own: nothing
// below may be contracted into a fused multiply-add (HIP's default is
// -ffp-contract=fast-honor-pragmas).
#pragma STDC FP_CONTRACT OFF
#pragma clang fp contract(off)

namespace unlimited_svg::detail {
namespace {
using Bf16 = std::uint16_t;
constexpr unsigned kThreads = 256;
constexpr unsigned kWave = 32;

__device__ float Read(Bf16 value) {
  return __uint_as_float(static_cast<unsigned>(value) << 16);
}
// Round to nearest even; the same bits as native_ops.hip's Round.
__device__ Bf16 Round(float value) {
  const unsigned bits = __float_as_uint(value);
  if ((bits & 0x7fffffffU) > 0x7f800000U)
    return static_cast<Bf16>((bits >> 16) | 0x40U);
  return static_cast<Bf16>((bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16);
}

unsigned GridRows(std::size_t rows) {
  if (rows > std::size_t(std::numeric_limits<int>::max()))
    throw std::overflow_error("unlimited-svg: decoder grid exceeds int");
  return static_cast<unsigned>(rows);
}

// Plan 3.6 step 8b. One block of `lanes` = min(next_pow2(E), 32) threads per
// token row; lane l holds columns l, l + lanes, ... (Iterations of them),
// exactly as PyTorch's softmax_warp_forward lays out a row that fits a warp:
// maximum, then expf(x - maximum) summed per lane from 0, then XOR
// butterflies for the maximum and the sum, then x / sum. The router logits
// are BF16 (autocast runs the gate's F.linear in BF16); softmax(dtype=f32)
// widens them exactly, so the FP32 kernel sees the same values.
template<unsigned Iterations>
__global__ void RouteSoftmaxTopKKernel(const Bf16* logits,
                                       std::uint32_t* experts, float* weights,
                                       std::size_t expert_count,
                                       std::size_t top_k, bool serial) {
  __shared__ float probabilities[kMaxRouterExperts];
  __shared__ float serial_sum;
  const auto row = std::size_t(blockIdx.x);
  const unsigned lane = threadIdx.x;
  const unsigned lanes = blockDim.x;
  const Bf16* input = logits + row * expert_count;
  float values[Iterations];
  float maximum = -INFINITY;
#pragma unroll
  for (unsigned i = 0; i < Iterations; ++i) {
    const std::size_t column = lane + i * lanes;
    values[i] = column < expert_count ? Read(input[column]) : -INFINITY;
    maximum = maximum > values[i] ? maximum : values[i];
  }
  for (unsigned offset = lanes / 2; offset; offset /= 2) {
    const float other = __shfl_xor(maximum, offset, lanes);
    maximum = maximum > other ? maximum : other;
  }
  float sum = 0.F;
#pragma unroll
  for (unsigned i = 0; i < Iterations; ++i) {
    values[i] = expf(values[i] - maximum);
    sum += values[i];
  }
  for (unsigned offset = lanes / 2; offset; offset /= 2)
    sum += __shfl_xor(sum, offset, lanes);
  if (serial) {
    // The alternative order: one sum over the experts in index order.
#pragma unroll
    for (unsigned i = 0; i < Iterations; ++i) {
      const std::size_t column = lane + i * lanes;
      if (column < expert_count)
        probabilities[column] = values[i];
    }
    __syncthreads();
    if (lane == 0) {
      float total = 0.F;
      for (std::size_t j = 0; j < expert_count; ++j)
        total += probabilities[j];
      serial_sum = total;
    }
    __syncthreads();
    sum = serial_sum;
  }
#pragma unroll
  for (unsigned i = 0; i < Iterations; ++i) {
    const std::size_t column = lane + i * lanes;
    if (column < expert_count)
      probabilities[column] = values[i] / sum;
  }
  __syncthreads();
  if (lane != 0)
    return;
  // topk(sorted=False) on this GPU returns descending weights with the lower
  // id first among equal weights (plan section 2): repeated maximum with a
  // strict `>` in ascending id order gives exactly that, also at the
  // boundary between the last selected and the first rejected expert.
  std::uint64_t taken[kMaxRouterExperts / 64] = {};
  for (std::size_t k = 0; k < top_k; ++k) {
    std::size_t best = expert_count;
    float best_value = 0.F;
    for (std::size_t j = 0; j < expert_count; ++j) {
      if ((taken[j / 64] >> (j % 64)) & 1U)
        continue;
      const float value = probabilities[j];
      if (best == expert_count || value > best_value) {
        best = j;
        best_value = value;
      }
    }
    taken[best / 64] |= std::uint64_t{1} << (best % 64);
    experts[row * top_k + k] = static_cast<std::uint32_t>(best);
    weights[row * top_k + k] = best_value;
  }
}

// Plan 3.6 step 8d. One thread per (token, column): products in FP32, each
// its own statement (contraction is off for this file), summed in `order`,
// rounded once, as moe_infer's .type(f32).mul_(w).sum(dim=1).type(bf16).
__global__ void WeightedSumKernel(const Bf16* values,
                                  const std::uint32_t* positions,
                                  const float* weights, Bf16* output,
                                  std::size_t count, std::size_t top_k,
                                  std::size_t width, ExpertSumOrder order) {
  const auto block = std::size_t(blockIdx.y) * gridDim.x + blockIdx.x;
  const auto i = block * blockDim.x + threadIdx.x;
  if (i >= count)
    return;
  const auto row = i / width;
  const auto column = i % width;
  float terms[kMaxExpertsPerToken];
  for (std::size_t s = 0; s < top_k; ++s) {
    const auto flat = row * top_k + s;
    const auto source = positions ? std::size_t(positions[flat]) : flat;
    const float value = Read(values[source * width + column]);
    const float weight = weights[flat];
    const float product = value * weight;
    terms[s] = product;
  }
  float sum = terms[0];
  if (order == ExpertSumOrder::kSerial) {
    for (std::size_t s = 1; s < top_k; ++s)
      sum = sum + terms[s];
  } else if (order == ExpertSumOrder::kPairwise) {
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
  } else if (order == ExpertSumOrder::kThreadVt4) {
    // Reduce.cuh thread_reduce, vt0 = 4: accumulators start at the identity
    // +0 (so a -0 term becomes +0, as in Torch), accumulator j adds terms j,
    // j + 4, ... in turn; then the four are combined in index order.
    float partial[4] = {0.F, 0.F, 0.F, 0.F};
    for (std::size_t s = 0; s < top_k; ++s)
      partial[s % 4] = partial[s % 4] + terms[s];
    sum = partial[0];
    for (std::size_t j = 1; j < 4; ++j)
      sum = sum + partial[j];
  } else {
    // kBlockY4: partial j takes terms j, j + 4, j + 8, ... in turn; then
    // (p0 + p2) + (p1 + p3).
    float partial[4];
    const std::size_t used = top_k < 4 ? top_k : 4;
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
  output[i] = Round(sum);
}
}  // namespace

void RouteSoftmaxTopK(const void* logits, std::uint32_t* experts,
                      float* weights, std::size_t rows,
                      std::size_t expert_count, std::size_t top_k,
                      RouterSumOrder order, hipStream_t stream) {
  if (!expert_count || expert_count > kMaxRouterExperts || !top_k ||
      top_k > expert_count || top_k > kMaxExpertsPerToken)
    throw std::invalid_argument(
        "unlimited-svg: the router takes 1 to 128 experts and selects 1 to 8 "
        "of them");
  if (order != RouterSumOrder::kTorchWarp && order != RouterSumOrder::kSerial)
    throw std::invalid_argument("unlimited-svg: unknown router sum order");
  if (!rows)
    return;
  const auto columns = std::bit_ceil(expert_count);
  const auto lanes = static_cast<unsigned>(std::min<std::size_t>(columns, kWave));
  const auto iterations = columns / lanes;
  const bool serial = order == RouterSumOrder::kSerial;
  const auto* input = static_cast<const Bf16*>(logits);
  const dim3 grid(GridRows(rows));
  switch (iterations) {
    case 1:
      RouteSoftmaxTopKKernel<1><<<grid, lanes, 0, stream>>>(
          input, experts, weights, expert_count, top_k, serial);
      break;
    case 2:
      RouteSoftmaxTopKKernel<2><<<grid, lanes, 0, stream>>>(
          input, experts, weights, expert_count, top_k, serial);
      break;
    case 4:
      RouteSoftmaxTopKKernel<4><<<grid, lanes, 0, stream>>>(
          input, experts, weights, expert_count, top_k, serial);
      break;
    default:
      throw std::logic_error("unlimited-svg: router lane layout");
  }
  native::Check(hipGetLastError(), "unlimited-svg: launch router");
}

void WeightedSum(const void* values, const std::uint32_t* positions,
                 const float* weights, void* output, std::size_t rows,
                 std::size_t top_k, std::size_t width, ExpertSumOrder order,
                 hipStream_t stream) {
  if (!top_k || top_k > kMaxExpertsPerToken)
    throw std::invalid_argument(
        "unlimited-svg: the weighted expert sum takes 1 to 8 experts");
  if (order != ExpertSumOrder::kBlockY4 && order != ExpertSumOrder::kSerial &&
      order != ExpertSumOrder::kPairwise &&
      order != ExpertSumOrder::kThreadVt4)
    throw std::invalid_argument("unlimited-svg: unknown expert sum order");
  if (!rows || !width)
    return;
  const auto count = CheckedMul(rows, width);
  const auto grid = native::PointwiseLaunchGrid(count, kThreads);
  WeightedSumKernel<<<dim3(grid.x, grid.y), kThreads, 0, stream>>>(
      static_cast<const Bf16*>(values), positions, weights,
      static_cast<Bf16*>(output), count, top_k, width, order);
  native::Check(hipGetLastError(), "unlimited-svg: launch weighted expert sum");
}

}  // namespace unlimited_svg::detail

namespace unlimited_svg {
namespace {
using Bf16 = std::uint16_t;

// Plan 3.9 item 2: the association of the routed six-term sum, settled by
// measurement (I1, 2026-12-09). None of the plan's three candidates was
// bit-identical. moe_infer's own products and results, captured from the
// reference for layers 1 to 3 (1,356,800 sums each), were tested against
// every one of the 945 distinct six-term trees: only kThreadVt4 matches, in
// all of them (docs/MODEL-CONTRACTS.md).
inline constexpr detail::ExpertSumOrder kExpertSumOrder =
    detail::ExpertSumOrder::kThreadVt4;
// The router softmax's denominator order (text_internal.hpp). kTorchWarp is
// the order of the kernel a dim-64 FP32 softmax dispatches to; kSerial is
// the alternative to try if the router weights differ from a capture.
inline constexpr detail::RouterSumOrder kRouterSumOrder =
    detail::RouterSumOrder::kTorchWarp;
// Plan 3.6 step 8: gate_proj and up_proj as one packed GEMM, then
// PackedSwiGlu. false runs them as two GEMMs and SwiGlu, the reference's own
// call shapes: the switch plan 3.9 item 3 asks for when packed GEMMs are
// suspected. Both give bf16(bf16(silu(gate)) * up).
// Settled 2026-12-09 (plan 3.9 item 3, I1): the reference issues separate
// gate and up GEMMs (M = 6848, 1792, 896); the packed M differs and selects
// other hipBLASLt kernels.
inline constexpr bool kPackedGateUp = false;

void ValidateDecoderConfig(const DecoderConfig& c) {
  const auto fail = [](const char* rule) {
    throw std::invalid_argument(
        std::string("unlimited-svg: invalid decoder configuration: ") + rule);
  };
  if (!c.layers || !c.hidden || !c.heads || !c.vocabulary)
    fail("layers, hidden, heads and vocabulary must be positive");
  // native::RopeFrequencies holds the reference's table for this width only.
  if (c.head_dim != 128)
    fail("head_dim must be 128");
  // native::RmsNorm reduces a row with whole 32-lane waves only from 128
  // columns up (its torch-ordered launch for widths divisible by 4).
  if (c.hidden % 4 || c.hidden < 128)
    fail("hidden must be a multiple of 4 and at least 128");
  if (c.vocabulary > std::numeric_limits<std::uint32_t>::max())
    fail("vocabulary must fit 32-bit token ids");
  if (c.first_dense_layers > c.layers)
    fail("first_dense_layers exceeds layers");
  if (c.first_dense_layers && !c.intermediate)
    fail("intermediate must be positive");
  if (c.first_dense_layers < c.layers &&
      (!c.experts || c.experts > detail::kMaxRouterExperts ||
       !c.experts_per_token || c.experts_per_token > c.experts ||
       c.experts_per_token > detail::kMaxExpertsPerToken ||
       !c.expert_intermediate || !c.shared_intermediate))
    fail("MoE layers need 1..128 experts, 1..8 per token and positive "
         "expert and shared widths");
  if (!(c.epsilon > 0.F) || !std::isfinite(c.epsilon))
    fail("epsilon must be positive and finite");
}

// The observer's values must be complete when it runs; it costs nothing when
// unset because every call site tests it first.
void Observe(const StageObserver& observer, hipStream_t stream,
             std::string_view stage, const void* values, std::size_t rows,
             std::size_t width, StageDtype dtype) {
  native::Check(hipStreamSynchronize(stream),
                "unlimited-svg: finish a decoder stage");
  observer(stage, values, rows, width, dtype);
}
}  // namespace

struct TextDecoder::Impl {
  DecoderConfig config;
  native::Blas& blas;
  native::DeviceBuffer embedding, head, final_norm, frequencies;
  std::vector<detail::LayerWeights> layers;
  detail::Scratch scratch;
  native::DeviceBuffer embedded, logits_bf16, logits_float;
  std::size_t embedded_rows = 0, logit_rows = 0, widened_rows = 0;

  Impl(const TensorLookup& tensors, native::Blas& library,
       DecoderConfig settings)
      : config(std::move(settings)), blas(library) {
    ValidateDecoderConfig(config);
    const auto& c = config;
    // 1 + 9 + 11 * 202 + 1 + 1 = 2234 tensors for the checkpoint.
    embedding = detail::Load(tensors, c.tensor_prefix + ".embed_tokens.weight",
                             {c.vocabulary, c.hidden});
    layers.reserve(c.layers);
    for (std::size_t i = 0; i < c.layers; ++i)
      layers.push_back(detail::LoadLayer(
          tensors, c.tensor_prefix + ".layers." + std::to_string(i), c,
          i >= c.first_dense_layers));
    final_norm =
        detail::Load(tensors, c.tensor_prefix + ".norm.weight", {c.hidden});
    head = detail::Load(tensors, "lm_head.weight", {c.vocabulary, c.hidden});
    frequencies = native::RopeFrequencies(c.head_dim, 10000.F);
  }

  std::size_t ResidentBytes() const noexcept {
    auto total = embedding.size() + head.size() + final_norm.size() +
                 frequencies.size();
    for (const auto& layer : layers)
      total += layer.Bytes();
    return total;
  }
  std::size_t ScratchBytes() const noexcept {
    // The Blas allocates its workspace up front (claimed by the runner) and
    // its attention scores and one-query value copy on first use.
    const auto held = blas.ScratchBytes();
    const auto attention = held > native::Blas::kWorkspaceBytes
                               ? held - native::Blas::kWorkspaceBytes
                               : 0;
    return scratch.Bytes() + embedded.size() + logits_bf16.size() +
           logits_float.size() + attention;
  }

  // Growth waits for the device: a replaced buffer may still be read by
  // queued work, possibly on another session's stream. After Reserve, the
  // runner's prefill and decode never grow anything here.
  void GrowRows(std::size_t rows) {
    if (rows <= scratch.rows)
      return;
    native::Check(hipDeviceSynchronize(),
                  "unlimited-svg: wait before growing decoder scratch");
    scratch.Reserve(rows, config);
  }
  void GrowEmbedded(std::size_t rows) {
    if (rows <= embedded_rows)
      return;
    const auto bytes =
        detail::CheckedMul(detail::CheckedMul(rows, config.hidden), 2);
    native::Check(hipDeviceSynchronize(),
                  "unlimited-svg: wait before growing the embedding buffer");
    embedded_rows = 0;  // a failed Resize leaves the buffer empty
    embedded.Resize(bytes);
    embedded_rows = rows;
  }
  // bf16 logits of `rows` rows (the GEMM output) and FP32 logits of
  // `widened` rows (what the caller reads).
  void GrowLogits(std::size_t rows, std::size_t widened) {
    if (rows <= logit_rows && widened <= widened_rows)
      return;
    const auto vocabulary = config.vocabulary;
    native::Check(hipDeviceSynchronize(),
                  "unlimited-svg: wait before growing the logit buffers");
    if (rows > logit_rows) {
      logit_rows = 0;  // a failed Resize leaves the buffer empty
      logits_bf16.Resize(
          detail::CheckedMul(detail::CheckedMul(rows, vocabulary), 2));
      logit_rows = rows;
    }
    if (widened > widened_rows) {
      widened_rows = 0;
      logits_float.Resize(
          detail::CheckedMul(detail::CheckedMul(widened, vocabulary), 4));
      widened_rows = widened;
    }
  }
  void Reserve(std::size_t max_rows, std::size_t max_keys) {
    // Validates the dimensions and that every byte count fits.
    (void)detail::DecoderScratchBytes(config, max_rows, max_keys);
    GrowRows(max_rows);
    GrowEmbedded(max_rows);
    GrowLogits(max_rows, 1);
  }

  void* Embed(const std::uint32_t* tokens, std::size_t rows,
              hipStream_t stream) {
    if (!tokens || !rows)
      throw std::invalid_argument("unlimited-svg: Embed needs token ids");
    GrowEmbedded(rows);
    // bf16(table[id] * 1) is the table row itself.
    native::Embedding(embedding.data(), tokens, embedded.data(), rows,
                      config.hidden, 1.F, stream);
    return embedded.data();
  }

  // Plan 3.6 step 9 (second half): logits = lm_head(final) in BF16 for all
  // `rows` rows in one GEMM, then rows first..rows-1 widened to FP32.
  const float* Project(const void* input, std::size_t rows, std::size_t first,
                       hipStream_t stream) {
    if (!input || !rows || first >= rows)
      throw std::invalid_argument("unlimited-svg: Project needs hidden rows");
    const auto vocabulary = config.vocabulary;
    GrowLogits(rows, rows - first);
    blas.Linear(input, head.data(), logits_bf16.data(), rows, vocabulary,
                config.hidden, stream);
    native::Bf16ToFloat(
        static_cast<const Bf16*>(logits_bf16.data()) + first * vocabulary,
        static_cast<float*>(logits_float.data()), (rows - first) * vocabulary,
        stream);
    return static_cast<const float*>(logits_float.data());
  }

  // Plan 3.6 step 8, one SwiGLU MLP on `rows` rows: activation =
  // bf16(bf16(silu(gate)) * up) of width `width`, then output = down(.).
  // Uses scratch.gate_up and scratch.activation.
  void Mlp(const void* input, const void* gate_up, const void* down,
           void* output, std::size_t rows, std::size_t width,
           hipStream_t stream) {
    auto& s = scratch;
    const auto hidden = config.hidden;
    if constexpr (kPackedGateUp) {
      blas.Linear(input, gate_up, s.gate_up.data(), rows, 2 * width, hidden,
                  stream);
      native::PackedSwiGlu(s.gate_up.data(), s.activation.data(), rows, width,
                           stream);
    } else {
      auto* gate = static_cast<Bf16*>(s.gate_up.data());
      auto* up = gate + rows * width;
      blas.Linear(input, gate_up, gate, rows, width, hidden, stream);
      blas.Linear(input, static_cast<const Bf16*>(gate_up) + width * hidden,
                  up, rows, width, hidden, stream);
      native::SwiGlu(gate, up, s.activation.data(), rows * width, stream);
    }
    blas.Linear(s.activation.data(), down, output, rows, hidden, width,
                stream);
  }

  // Plan 3.6 step 8, layers 1..11: router, grouped experts, weighted sum,
  // shared experts. Reads scratch.norm; leaves the result in scratch.branch.
  void Moe(const detail::LayerWeights& w, std::size_t rows, hipStream_t stream,
           const StageObserver& observer, const std::string& prefix) {
    auto& s = scratch;
    const auto& c = config;
    const auto top_k = c.experts_per_token;
    const auto routes = rows * top_k;
    // (a) logits = Linear(n2, mlp.gate.weight) in BF16 with BF16 output.
    blas.Linear(s.norm.data(), w.router.data(), s.router_logits.data(), rows,
                c.experts, c.hidden, stream);
    // (b) FP32 softmax and top-k: experts[rows][k], weights[rows][k].
    auto* selected = static_cast<std::uint32_t*>(s.selected.data());
    auto* route_weights = static_cast<float*>(s.route_weights.data());
    detail::RouteSoftmaxTopK(s.router_logits.data(), selected, route_weights,
                             rows, c.experts, top_k, kRouterSumOrder, stream);
    if (observer) {
      Observe(observer, stream, prefix + ".router.experts", selected, rows,
              top_k, StageDtype::kUint32);
      Observe(observer, stream, prefix + ".router.weights", route_weights,
              rows, top_k, StageDtype::kFloat32);
    }
    // (c) Read the ids back and group (token, slot) pairs by ascending
    // expert id, as moe_infer's argsort does; within an expert, ascending
    // flattened index (any order only permutes independent GEMM rows).
    native::Check(hipMemcpyAsync(s.host_selected.data(), selected,
                                 routes * sizeof(std::uint32_t),
                                 hipMemcpyDeviceToHost, stream),
                  "unlimited-svg: read routed experts");
    native::Check(hipStreamSynchronize(stream),
                  "unlimited-svg: group routed experts");
    std::fill(s.counts.begin(), s.counts.end(), std::size_t{0});
    for (std::size_t i = 0; i < routes; ++i) {
      const auto expert = s.host_selected[i];
      if (expert >= c.experts)
        throw std::runtime_error("unlimited-svg: router selected expert " +
                                 std::to_string(expert) + " of " +
                                 std::to_string(c.experts));
      ++s.counts[expert];
    }
    s.offsets[0] = 0;
    for (std::size_t e = 0; e < c.experts; ++e)
      s.offsets[e + 1] = s.offsets[e] + s.counts[e];
    const auto gate_up_stride = 2 * c.expert_intermediate * c.hidden;
    const auto down_stride = c.hidden * c.expert_intermediate;
    const auto* expert_gate_up = static_cast<const Bf16*>(w.expert_gate_up.data());
    const auto* expert_down = static_cast<const Bf16*>(w.expert_down.data());
    auto* sorted_output = static_cast<Bf16*>(s.sorted_output.data());
    const std::uint32_t* positions = nullptr;
    if (rows == 1) {
      // One token: its experts are distinct, each runs on the normalised row
      // itself (no index upload, no gather) and writes its output at its
      // slot, which is the layout WeightedSum reads without positions.
      std::array<std::size_t, detail::kMaxExpertsPerToken> slots{};
      std::iota(slots.begin(), slots.begin() + top_k, std::size_t{0});
      std::sort(slots.begin(), slots.begin() + top_k,
                [&](std::size_t a, std::size_t b) {
                  return std::pair(s.host_selected[a], a) <
                         std::pair(s.host_selected[b], b);
                });
      for (std::size_t i = 0; i < top_k; ++i) {
        const auto slot = slots[i];
        const auto expert = s.host_selected[slot];
        Mlp(s.norm.data(), expert_gate_up + expert * gate_up_stride,
            expert_down + expert * down_stride,
            sorted_output + slot * c.hidden, 1, c.expert_intermediate,
            stream);
      }
    } else {
      // routing = [source row of each sorted position | sorted position of
      // each (token, slot)], uploaded once per layer.
      auto* source_rows = s.host_routing.data();
      auto* sorted_positions = source_rows + routes;
      std::copy(s.offsets.begin(), s.offsets.end() - 1, s.next.begin());
      for (std::size_t i = 0; i < routes; ++i) {
        const auto position = s.next[s.host_selected[i]]++;
        source_rows[position] = static_cast<std::uint32_t>(i / top_k);
        sorted_positions[i] = static_cast<std::uint32_t>(position);
      }
      native::Check(hipMemcpyAsync(s.routing.data(), source_rows,
                                   2 * routes * sizeof(std::uint32_t),
                                   hipMemcpyHostToDevice, stream),
                    "unlimited-svg: upload expert grouping");
      const auto* device_routing =
          static_cast<const std::uint32_t*>(s.routing.data());
      native::Gather(s.norm.data(), device_routing, s.sorted_input.data(),
                     routes, c.hidden, stream);
      const auto* sorted_input = static_cast<const Bf16*>(s.sorted_input.data());
      for (std::size_t expert = 0; expert < c.experts; ++expert) {
        const auto count = s.counts[expert];
        if (!count)
          continue;
        const auto offset = s.offsets[expert] * c.hidden;
        Mlp(sorted_input + offset, expert_gate_up + expert * gate_up_stride,
            expert_down + expert * down_stride, sorted_output + offset, count,
            c.expert_intermediate, stream);
      }
      positions = device_routing + routes;
    }
    // (d) bf16(sum over slots of float(expert_out) * weight), routed order.
    detail::WeightedSum(s.sorted_output.data(), positions, route_weights,
                        s.branch.data(), rows, top_k, c.hidden,
                        kExpertSumOrder, stream);
    // (e) The two shared experts as one MLP of width shared_intermediate.
    Mlp(s.norm.data(), w.gate_up.data(), w.down.data(), s.shared.data(), rows,
        w.width, stream);
    // (f) ffn = bf16(weighted + shared).
    native::Add(s.branch.data(), s.shared.data(), s.branch.data(),
                rows * c.hidden, 1.F, stream);
  }

  TextOutput Forward(const void* input, std::size_t rows, std::size_t start,
                     KvView cache, bool all_logits, hipStream_t stream,
                     const std::function<bool()>& cancelled,
                     const StageObserver& observer) {
    auto& s = scratch;
    const auto& c = config;
    const auto attention_width = c.heads * c.head_dim;
    const auto values = rows * c.hidden;
    const float scale = 1.F / std::sqrt(float(c.head_dim));
    const auto* inverse_frequencies =
        static_cast<const float*>(frequencies.data());
    if (input != s.state.data())
      native::Check(hipMemcpyAsync(s.state.data(), input, values * 2,
                                   hipMemcpyDeviceToDevice, stream),
                    "unlimited-svg: load decoder input");
    if (observer)
      Observe(observer, stream, "input_embeds", s.state.data(), rows,
              c.hidden, StageDtype::kBf16);
    for (std::size_t i = 0; i < c.layers; ++i) {
      if (cancelled && cancelled())
        throw std::runtime_error("generation cancelled");
      const auto& w = layers[i];
      const auto& kv = cache.layers[i];
      const std::string prefix =
          observer ? "layer." + std::to_string(i) : std::string();
      // Step 1: n = RmsNorm(x, input_layernorm), torch-ordered.
      native::RmsNorm(s.state.data(), w.input_norm.data(), s.norm.data(),
                      rows, c.hidden, c.epsilon, stream);
      // Step 2: q, k, v, three BF16 GEMMs without bias.
      blas.Linear(s.norm.data(), w.query.data(), s.query.data(), rows,
                  attention_width, c.hidden, stream);
      blas.Linear(s.norm.data(), w.key.data(), s.key.data(), rows,
                  attention_width, c.hidden, stream);
      blas.Linear(s.norm.data(), w.value.data(), s.value.data(), rows,
                  attention_width, c.hidden, stream);
      // Step 3: NeoX RoPE over all 128 dimensions, positions start...
      native::Rope(s.query.data(), s.key.data(), rows, c.heads, c.heads,
                   c.head_dim, start, inverse_frequencies, stream);
      // Step 4: append K and V rows (token-major, heads * head_dim).
      native::WriteKv(s.key.data(), s.value.data(), kv.key, kv.value, rows,
                      attention_width, start, stream);
      // Step 5: eager causal attention over positions 0..start+rows-1.
      blas.Attention(s.query.data(), kv.key, kv.value, s.attention.data(),
                     rows, start + rows, c.heads, c.heads, c.head_dim, scale,
                     true, start, stream, {}, cache.capacity);
      // Step 6: x = x + o_proj(attention).
      blas.Linear(s.attention.data(), w.output.data(), s.branch.data(), rows,
                  c.hidden, attention_width, stream);
      if (observer)
        Observe(observer, stream, prefix + ".attn_out", s.branch.data(), rows,
                c.hidden, StageDtype::kBf16);
      native::Add(s.state.data(), s.branch.data(), s.state.data(), values,
                  1.F, stream);
      // Step 7: n2 = RmsNorm(x, post_attention_layernorm).
      native::RmsNorm(s.state.data(), w.post_norm.data(), s.norm.data(), rows,
                      c.hidden, c.epsilon, stream);
      // Step 8: dense MLP (layer 0) or MoE; x = x + ffn.
      if (w.sparse)
        Moe(w, rows, stream, observer, prefix);
      else
        Mlp(s.norm.data(), w.gate_up.data(), w.down.data(), s.branch.data(),
            rows, w.width, stream);
      if (observer)
        Observe(observer, stream, prefix + ".mlp_out", s.branch.data(), rows,
                c.hidden, StageDtype::kBf16);
      native::Add(s.state.data(), s.branch.data(), s.state.data(), values,
                  1.F, stream);
      if (observer)
        Observe(observer, stream, prefix + ".out", s.state.data(), rows,
                c.hidden, StageDtype::kBf16);
    }
    // Step 9: final RmsNorm of every row; logits of the last row (or all).
    native::RmsNorm(s.state.data(), final_norm.data(), s.normalized.data(),
                    rows, c.hidden, c.epsilon, stream);
    if (observer)
      Observe(observer, stream, "final_norm", s.normalized.data(), rows,
              c.hidden, StageDtype::kBf16);
    // Every row is projected, as Torch's head does at prefill (one GEMM,
    // m = vocabulary, n = rows): hipBLASLt picks its kernel by problem, and
    // the last row of an n = 1 product differs from the last row of the
    // n = 1060 product in 59 of 129,280 logits (I1 capture, 2026-12-09).
    const auto logit_rows = all_logits ? rows : std::size_t{1};
    const auto* logits =
        Project(s.normalized.data(), rows, rows - logit_rows, stream);
    if (observer)
      Observe(observer, stream, "logits", logits, logit_rows, c.vocabulary,
              StageDtype::kFloat32);
    native::Check(hipGetLastError(), "unlimited-svg: launch decoder");
    return {s.state.data(), s.normalized.data(), logits, rows, logit_rows};
  }
};

TextDecoder::TextDecoder(const TensorLookup& tensors, native::Blas& blas,
                         DecoderConfig config)
    : impl_(std::make_unique<Impl>(tensors, blas, std::move(config))) {}
TextDecoder::~TextDecoder() = default;
const DecoderConfig& TextDecoder::config() const noexcept {
  return impl_->config;
}
std::size_t TextDecoder::ResidentBytes() const noexcept {
  return impl_->ResidentBytes();
}
std::size_t TextDecoder::ScratchBytes() const noexcept {
  return impl_->ScratchBytes();
}
std::size_t TextDecoder::ScratchBytesForRows(std::size_t max_rows,
                                             std::size_t max_keys) const {
  return detail::DecoderScratchBytes(impl_->config, max_rows, max_keys);
}
void TextDecoder::Reserve(std::size_t max_rows, std::size_t max_keys) {
  impl_->Reserve(max_rows, max_keys);
}
void* TextDecoder::Embed(const std::uint32_t* device_tokens, std::size_t rows,
                         hipStream_t stream) {
  return impl_->Embed(device_tokens, rows, stream);
}
TextOutput TextDecoder::Forward(const void* input_embeddings, std::size_t rows,
                                std::size_t start_position, KvView cache,
                                bool all_logits, hipStream_t stream,
                                const std::function<bool()>& cancelled,
                                const StageObserver& observer) {
  const auto& c = impl_->config;
  if (!input_embeddings || !rows || cache.layers.size() != c.layers ||
      rows > cache.capacity || start_position > cache.capacity - rows)
    throw std::invalid_argument(
        "unlimited-svg: decoder rows must fit the KV view of every layer");
  for (const auto& layer : cache.layers)
    if (!layer.key || !layer.value)
      throw std::invalid_argument(
          "unlimited-svg: decoder needs the K and V buffers of every layer");
  impl_->GrowRows(rows);
  try {
    return impl_->Forward(input_embeddings, rows, start_position, cache,
                          all_logits, stream, cancelled, observer);
  } catch (...) {
    // Leave nothing queued on the shared scratch: the next call may come on
    // another session's stream. The original error is the one reported.
    (void)hipStreamSynchronize(stream);
    throw;
  }
}
const float* TextDecoder::Project(const void* normalized_hidden,
                                  std::size_t rows, hipStream_t stream) {
  return impl_->Project(normalized_hidden, rows, 0, stream);
}

}  // namespace unlimited_svg
