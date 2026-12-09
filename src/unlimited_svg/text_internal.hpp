// Adapted from mecattaf/hy-memory-gufo-extension by its author (MIT in this
// repository),
// src/hymemory/text_internal.hpp: tensor checks, weight upload, per-layer
// buffers and the decoder's scratch layout. Without hymemory's asynchronous
// weight uploader: weights are copied synchronously from the mapped file.
//
// Also declares the two decoder kernels that live in text.hip (the router and
// the weighted expert sum), so tests/text_ops_test.cpp can drive them
// directly. Host-only declarations: this header compiles as plain C++.
#pragma once

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "model_config.hpp"
#include "native_ops.hpp"
#include "tensor.hpp"

namespace unlimited_svg::detail {

// Kernel limits. The router keeps one token's scores in shared memory and
// each softmax lane holds at most four of them; the weighted sum keeps one
// token's products in registers.
inline constexpr std::size_t kMaxRouterExperts = 128;
inline constexpr std::size_t kMaxExpertsPerToken = 8;

// Association of the routed-expert sum (plan 3.9 item 2), for terms e0..eK-1
// in routed (descending weight) order:
//   kBlockY4:  four partial sums take e(j), e(j+4), e(j+8)... in turn, then
//              (p0 + p2) + (p1 + p3); for six terms ((e0+e4)+e2)+((e1+e5)+e3)
//   kSerial:   ((((e0+e1)+e2)+e3)+e4)+e5
//   kPairwise: adjacent pairs, repeatedly, an odd last term carried:
//              ((e0+e1)+(e2+e3))+(e4+e5)
//   kThreadVt4: PyTorch's Reduce.cuh thread_reduce with vt0 = 4
//              accumulators, which an FP32 sum over a short non-innermost
//              dimension runs in one thread: accumulator j starts at +0 and
//              adds e(j), e(j+4), ... in turn; then ((a0+a1)+a2)+a3; for six
//              terms (((e0+e4)+(e1+e5))+e2)+e3
// With two terms all four are e0+e1. text.hip selects one (kExpertSumOrder).
enum class ExpertSumOrder { kBlockY4, kSerial, kPairwise, kThreadVt4 };

// Summation order of the router's FP32 softmax denominator:
//   kTorchWarp: PyTorch's persistent warp softmax (PersistentSoftmax.cuh),
//               which a dim-64 FP32 softmax dispatches to: lane l of
//               min(next_pow2(E), 32) lanes sums its columns l, l+lanes, ...
//               from 0, then an XOR butterfly over the lanes (the order of
//               native_ops.hip's EagerWarpSoftmaxKernel);
//   kSerial:    one sum over the experts in index order, from 0.
// text.hip selects one (kRouterSumOrder).
enum class RouterSumOrder { kTorchWarp, kSerial };

// Per token row: FP32 softmax over `expert_count` bf16 logits (maximum,
// expf(x - maximum), sum in `order`, divide), then `top_k` passes that each
// take the largest not yet selected probability, scanning ascending expert
// ids with a strict `>` (descending weight order, lower id first among equal
// weights). Writes experts[rows][top_k] and FP32 weights[rows][top_k]; no
// renormalisation. Throws std::invalid_argument outside the kernel limits.
void RouteSoftmaxTopK(const void* logits, std::uint32_t* experts,
                      float* weights, std::size_t rows,
                      std::size_t expert_count, std::size_t top_k,
                      RouterSumOrder order, hipStream_t stream);

// output[r][c] = bf16(sum over s of float(values[row(r, s)][c]) *
// weights[r][s]), each product a separate FP32 rounding (no fused
// multiply-add), the sum in `order`, rounded once. row(r, s) is
// positions[r * top_k + s], or r * top_k + s when positions is null.
void WeightedSum(const void* values, const std::uint32_t* positions,
                 const float* weights, void* output, std::size_t rows,
                 std::size_t top_k, std::size_t width, ExpertSumOrder order,
                 hipStream_t stream);

// --svg-precision fp32: the same two kernels on FP32 activations. The router
// reads FP32 logits (the FP32 model's F.linear output); the weighted sum
// reads FP32 expert outputs and writes the FP32 sum unrounded (moe_infer's
// .type(f32).mul_(w).sum(dim=1) with nothing to cast back).
void RouteSoftmaxTopKF32(const float* logits, std::uint32_t* experts,
                         float* weights, std::size_t rows,
                         std::size_t expert_count, std::size_t top_k,
                         RouterSumOrder order, hipStream_t stream);
void WeightedSumF32(const float* values, const std::uint32_t* positions,
                    const float* weights, float* output, std::size_t rows,
                    std::size_t top_k, std::size_t width, ExpertSumOrder order,
                    hipStream_t stream);

inline std::size_t CheckedAdd(std::size_t a, std::size_t b) {
  if (a > std::numeric_limits<std::size_t>::max() - b)
    throw std::overflow_error("unlimited-svg: decoder byte count overflows");
  return a + b;
}
inline std::size_t CheckedMul(std::size_t a, std::size_t b) {
  if (b && a > std::numeric_limits<std::size_t>::max() / b)
    throw std::overflow_error("unlimited-svg: decoder byte count overflows");
  return a * b;
}

inline std::string ShapeText(const std::vector<std::uint64_t>& shape) {
  std::string text = "[";
  for (std::size_t i = 0; i < shape.size(); ++i)
    text += (i ? ", " : "") + std::to_string(shape[i]);
  return text + "]";
}
inline std::string DtypeText(gufo::safetensors::Dtype dtype) {
  switch (dtype) {
    case gufo::safetensors::Dtype::kBF16:
      return "BF16";
    case gufo::safetensors::Dtype::kF16:
      return "F16";
    case gufo::safetensors::Dtype::kF32:
      return "F32";
    default:
      return "dtype code " + std::to_string(static_cast<int>(dtype));
  }
}

// Looks `name` up and checks dtype BF16, the exact shape and the exact byte
// size before anything is copied. The lookup itself throws for a missing
// name.
inline TensorView Require(const TensorLookup& tensors, const std::string& name,
                          std::initializer_list<std::size_t> shape) {
  auto tensor = tensors(name);
  std::vector<std::uint64_t> expected;
  std::size_t elements = 1;
  for (const auto dimension : shape) {
    expected.push_back(dimension);
    elements = CheckedMul(elements, dimension);
  }
  const auto bytes = CheckedMul(elements, 2);
  if (tensor.dtype != gufo::safetensors::Dtype::kBF16 ||
      tensor.shape != expected || tensor.bytes.size() != bytes)
    throw std::runtime_error(
        "unlimited-svg: tensor " + name + " must be BF16 " +
        ShapeText(expected) + " (" + std::to_string(bytes) + " bytes), not " +
        DtypeText(tensor.dtype) + " " + ShapeText(tensor.shape) + " (" +
        std::to_string(tensor.bytes.size()) + " bytes)");
  return tensor;
}

// Synchronous copy of a checked tensor into `destination` at byte `offset`.
inline void CopyInto(native::DeviceBuffer& destination, std::size_t offset,
                     const TensorView& tensor, const std::string& name) {
  if (offset > destination.size() ||
      tensor.bytes.size() > destination.size() - offset)
    throw std::logic_error("unlimited-svg: tensor " + name +
                           " does not fit its device buffer");
  native::Check(hipMemcpy(static_cast<std::byte*>(destination.data()) + offset,
                          tensor.bytes.data(), tensor.bytes.size(),
                          hipMemcpyHostToDevice),
                "unlimited-svg: upload decoder tensor");
}

inline native::DeviceBuffer Load(const TensorLookup& tensors,
                                 const std::string& name,
                                 std::initializer_list<std::size_t> shape) {
  const auto tensor = Require(tensors, name, shape);
  native::DeviceBuffer result(tensor.bytes.size());
  CopyInto(result, 0, tensor, name);
  return result;
}

// gate_proj [width][hidden] then up_proj [width][hidden] in one buffer: the
// packed [2*width][hidden] matrix whose product rows are [gate | up], the
// input layout of native::PackedSwiGlu. A lossless layout choice.
inline native::DeviceBuffer LoadGateUp(const TensorLookup& tensors,
                                       const std::string& prefix,
                                       std::size_t width, std::size_t hidden) {
  const auto gate_name = prefix + ".gate_proj.weight";
  const auto up_name = prefix + ".up_proj.weight";
  const auto gate = Require(tensors, gate_name, {width, hidden});
  const auto up = Require(tensors, up_name, {width, hidden});
  native::DeviceBuffer result(CheckedMul(gate.bytes.size(), 2));
  CopyInto(result, 0, gate, gate_name);
  CopyInto(result, gate.bytes.size(), up, up_name);
  return result;
}

struct LayerWeights {
  native::DeviceBuffer input_norm, post_norm;  // [hidden]
  native::DeviceBuffer query, key, value;      // [heads*head_dim][hidden]
  native::DeviceBuffer output;                 // [hidden][heads*head_dim]
  // Layer 0: the dense MLP. MoE layers: the shared experts as one MLP.
  native::DeviceBuffer gate_up;  // [2*width][hidden]
  native::DeviceBuffer down;     // [hidden][width]
  native::DeviceBuffer router;   // [experts][hidden]
  // Expert e: gate_up at e*2*expert_width*hidden elements, down at
  // e*hidden*expert_width elements.
  native::DeviceBuffer expert_gate_up, expert_down;
  std::size_t width = 0;
  bool sparse = false;
  std::size_t Bytes() const noexcept {
    return input_norm.size() + post_norm.size() + query.size() + key.size() +
           value.size() + output.size() + gate_up.size() + down.size() +
           router.size() + expert_gate_up.size() + expert_down.size();
  }
};

// Uploads one decoder layer under `prefix` ("model.layers.N"): 9 tensors for
// the dense layer, 6 + 1 + 3 + 3 * experts for a MoE layer.
inline LayerWeights LoadLayer(const TensorLookup& tensors,
                              const std::string& prefix, const DecoderConfig& c,
                              bool sparse) {
  LayerWeights w;
  const auto attention = CheckedMul(c.heads, c.head_dim);
  w.sparse = sparse;
  w.input_norm = Load(tensors, prefix + ".input_layernorm.weight", {c.hidden});
  w.post_norm =
      Load(tensors, prefix + ".post_attention_layernorm.weight", {c.hidden});
  w.query =
      Load(tensors, prefix + ".self_attn.q_proj.weight", {attention, c.hidden});
  w.key =
      Load(tensors, prefix + ".self_attn.k_proj.weight", {attention, c.hidden});
  w.value =
      Load(tensors, prefix + ".self_attn.v_proj.weight", {attention, c.hidden});
  w.output =
      Load(tensors, prefix + ".self_attn.o_proj.weight", {c.hidden, attention});
  const auto mlp = prefix + ".mlp";
  if (!sparse) {
    w.width = c.intermediate;
    w.gate_up = LoadGateUp(tensors, mlp, w.width, c.hidden);
    w.down = Load(tensors, mlp + ".down_proj.weight", {c.hidden, w.width});
    return w;
  }
  w.width = c.shared_intermediate;
  w.router = Load(tensors, mlp + ".gate.weight", {c.experts, c.hidden});
  w.gate_up = LoadGateUp(tensors, mlp + ".shared_experts", w.width, c.hidden);
  w.down = Load(tensors, mlp + ".shared_experts.down_proj.weight",
                {c.hidden, w.width});
  const auto matrix_bytes =
      CheckedMul(CheckedMul(c.expert_intermediate, c.hidden), 2);
  w.expert_gate_up.Resize(CheckedMul(CheckedMul(c.experts, matrix_bytes), 2));
  w.expert_down.Resize(CheckedMul(c.experts, matrix_bytes));
  for (std::size_t expert = 0; expert < c.experts; ++expert) {
    const auto p = mlp + ".experts." + std::to_string(expert);
    const auto gate_name = p + ".gate_proj.weight";
    const auto up_name = p + ".up_proj.weight";
    const auto down_name = p + ".down_proj.weight";
    CopyInto(w.expert_gate_up, expert * 2 * matrix_bytes,
             Require(tensors, gate_name, {c.expert_intermediate, c.hidden}),
             gate_name);
    CopyInto(w.expert_gate_up, (expert * 2 + 1) * matrix_bytes,
             Require(tensors, up_name, {c.expert_intermediate, c.hidden}),
             up_name);
    CopyInto(w.expert_down, expert * matrix_bytes,
             Require(tensors, down_name, {c.hidden, c.expert_intermediate}),
             down_name);
  }
  return w;
}

// Byte sizes of the decoder-owned scratch for `rows` token rows. One
// function feeds both Scratch::Reserve and the resource claim, so the two
// cannot drift apart.
// Activation buffers hold bf16 values, or FP32 values in fp32 precision.
struct ScratchSizes {
  std::size_t hidden = 0;         // state, norm, branch, shared: [rows][hidden]
  std::size_t attention = 0;      // query, key, value, attention output
  std::size_t gate_up = 0;        // [rows][2 * widest MLP]
  std::size_t activation = 0;     // [rows][widest MLP]
  std::size_t router_logits = 0;  // activation [rows][experts]
  std::size_t routes = 0;         // uint32 or FP32 [rows][top_k]
  std::size_t routing = 0;        // uint32 [2][rows * top_k]
  std::size_t sorted = 0;         // activation [rows * top_k][hidden]
  std::size_t Total() const {
    // state, normalized, norm, branch, shared and the embedding output.
    auto total = CheckedMul(hidden, 6);
    total = CheckedAdd(total, CheckedMul(attention, 4));
    total = CheckedAdd(total, gate_up);
    total = CheckedAdd(total, activation);
    total = CheckedAdd(total, router_logits);
    total = CheckedAdd(total, CheckedMul(routes, 2));
    total = CheckedAdd(total, routing);
    return CheckedAdd(total, CheckedMul(sorted, 2));
  }
};
inline std::size_t WidestMlp(const DecoderConfig& c) {
  std::size_t width = c.expert_intermediate;
  if (c.first_dense_layers)
    width = std::max(width, c.intermediate);
  if (c.first_dense_layers < c.layers)
    width = std::max(width, c.shared_intermediate);
  return width;
}
inline ScratchSizes ScratchSizesForRows(std::size_t rows,
                                        const DecoderConfig& c) {
  ScratchSizes s;
  const auto routes = CheckedMul(rows, c.experts_per_token);
  const auto element = ActivationBytes(c.precision);
  s.hidden = CheckedMul(CheckedMul(rows, c.hidden), element);
  s.attention =
      CheckedMul(CheckedMul(rows, CheckedMul(c.heads, c.head_dim)), element);
  s.activation = CheckedMul(CheckedMul(rows, WidestMlp(c)), element);
  s.gate_up = CheckedMul(s.activation, 2);
  s.router_logits = CheckedMul(CheckedMul(rows, c.experts), element);
  s.routes = CheckedMul(routes, 4);
  s.routing = CheckedMul(s.routes, 2);
  s.sorted = CheckedMul(CheckedMul(routes, c.hidden), element);
  return s;
}

// Bytes the decoder reserves for prefill of `max_rows` rows at position 0 and
// decode of one row against `max_keys` KV positions, when the KV view passed
// to Forward has capacity `max_keys`:
//  - its own scratch for max_rows rows (ScratchSizesForRows), the bf16
//    logits of max_rows rows (prefill projects every row, as Torch's head
//    does) and the FP32 logits of one row;
//  - Blas::Attention's grow-only buffers: bf16 scores of
//    max(max_rows * max_rows, max_keys) per head, and the one-query value
//    copy of max_keys * heads * head_dim bf16 values.
// Excludes Blas::kWorkspaceBytes: the Blas owns that workspace and the runner
// claims it once for the vision tower and the decoder together.
// The widest GEMM input of the decoder (LinearF32's split rows).
inline std::size_t WidestInput(const DecoderConfig& c) {
  return std::max({c.hidden, CheckedMul(c.heads, c.head_dim), WidestMlp(c)});
}
// The widest output of any FP32 affine: the head, the packed gate|up of the
// widest MLP, q/k/v, o and the router.
inline std::size_t WidestOutput(const DecoderConfig& c) {
  return std::max({c.vocabulary, CheckedMul(WidestMlp(c), 2), c.hidden,
                   CheckedMul(c.heads, c.head_dim), c.experts});
}
// FP32 attention scores [heads][queries][keys] for prefill of max_rows rows
// and decode against max_keys keys.
inline std::size_t ScoreElements(const DecoderConfig& c, std::size_t max_rows,
                                 std::size_t max_keys) {
  return CheckedMul(c.heads,
                    std::max(CheckedMul(max_rows, max_rows), max_keys));
}
// In fp32 precision: its own scratch for max_rows rows, the FP32 logits of
// one row, and the Blas FP32 scratch (Blas::ScratchBytesForF32: the bf16
// split of the widest input, the stacked partials of the widest output, the
// FP32 attention scores). No bf16 logits, bf16 scores or value copy.
inline std::size_t DecoderScratchBytes(const DecoderConfig& c,
                                       std::size_t max_rows,
                                       std::size_t max_keys) {
  if (!max_rows || max_keys < max_rows)
    throw std::invalid_argument(
        "unlimited-svg: decoder scratch needs 0 < rows <= keys");
  if (c.precision == Precision::kFp32)
    return CheckedAdd(
        CheckedAdd(ScratchSizesForRows(max_rows, c).Total(),
                   CheckedMul(c.vocabulary, 4)),
        native::Blas::ScratchBytesForF32(max_rows, WidestInput(c),
                                         WidestOutput(c),
                                         ScoreElements(c, max_rows, max_keys)));
  auto bytes = ScratchSizesForRows(max_rows, c).Total();
  bytes = CheckedAdd(bytes, CheckedMul(CheckedMul(max_rows, c.vocabulary), 2));
  bytes = CheckedAdd(bytes, CheckedMul(c.vocabulary, 4));
  const auto score_columns = std::max(CheckedMul(max_rows, max_rows), max_keys);
  bytes = CheckedAdd(bytes, CheckedMul(CheckedMul(score_columns, c.heads), 2));
  return CheckedAdd(
      bytes,
      CheckedMul(CheckedMul(CheckedMul(max_keys, c.heads), c.head_dim), 2));
}

// Page-locked routed expert ids (plan 10 N5 step 2): a device-to-host copy
// into page-locked memory is asynchronous, so the host waits on an event
// recorded after the copy while the stream runs the shared experts.
class PinnedIds {
public:
  PinnedIds() = default;
  ~PinnedIds() { Release(); }
  PinnedIds(const PinnedIds&) = delete;
  PinnedIds& operator=(const PinnedIds&) = delete;
  // Grows only; callers wait for the device first (Scratch::Reserve runs
  // after GrowRows' hipDeviceSynchronize).
  void resize(std::size_t count) {
    if (count <= count_)
      return;
    Release();
    void* memory = nullptr;
    native::Check(hipHostMalloc(&memory, count * sizeof(std::uint32_t),
                                hipHostMallocDefault),
                  "unlimited-svg: allocate page-locked routed ids");
    data_ = static_cast<std::uint32_t*>(memory);
    count_ = count;
  }
  std::uint32_t* data() noexcept { return data_; }
  std::uint32_t& operator[](std::size_t i) noexcept { return data_[i]; }

private:
  void Release() noexcept {
    if (data_)
      (void)hipHostFree(data_);
    data_ = nullptr;
    count_ = 0;
  }
  std::uint32_t* data_ = nullptr;
  std::size_t count_ = 0;
};

// The event the host waits on for the routed ids (timing disabled).
class RoutedEvent {
public:
  RoutedEvent() = default;
  ~RoutedEvent() {
    if (event_)
      (void)hipEventDestroy(event_);
  }
  RoutedEvent(const RoutedEvent&) = delete;
  RoutedEvent& operator=(const RoutedEvent&) = delete;
  hipEvent_t get() {
    if (!event_)
      native::Check(hipEventCreateWithFlags(&event_, hipEventDisableTiming),
                    "unlimited-svg: create the routed-ids event");
    return event_;
  }

private:
  hipEvent_t event_ = nullptr;
};

// Decoder-owned scratch except the embedding output and the logits, which
// TextDecoder keeps beside it. Reserve grows only (DeviceBuffer::Resize).
struct Scratch {
  native::DeviceBuffer state, normalized, norm, branch, shared;
  native::DeviceBuffer query, key, value, attention;
  native::DeviceBuffer gate_up, activation;
  native::DeviceBuffer router_logits, selected, route_weights, routing;
  native::DeviceBuffer sorted_input, sorted_output;
  PinnedIds host_selected;
  RoutedEvent routed;
  std::vector<std::uint32_t> host_routing;
  std::vector<std::size_t> counts, offsets, next;
  std::size_t rows = 0;

  void Reserve(std::size_t capacity, const DecoderConfig& c) {
    if (capacity <= rows)
      return;
    const auto s = ScratchSizesForRows(capacity, c);
    for (auto* buffer : {&state, &normalized, &norm, &branch, &shared})
      buffer->Resize(s.hidden);
    for (auto* buffer : {&query, &key, &value, &attention})
      buffer->Resize(s.attention);
    gate_up.Resize(s.gate_up);
    activation.Resize(s.activation);
    router_logits.Resize(s.router_logits);
    selected.Resize(s.routes);
    route_weights.Resize(s.routes);
    routing.Resize(s.routing);
    sorted_input.Resize(s.sorted);
    sorted_output.Resize(s.sorted);
    const auto routes = capacity * c.experts_per_token;
    host_selected.resize(routes);
    host_routing.resize(2 * routes);
    counts.resize(c.experts);
    offsets.resize(c.experts + 1);
    next.resize(c.experts);
    rows = capacity;
  }
  std::size_t Bytes() const noexcept {
    return state.size() + normalized.size() + norm.size() + branch.size() +
           shared.size() + query.size() + key.size() + value.size() +
           attention.size() + gate_up.size() + activation.size() +
           router_logits.size() + selected.size() + route_weights.size() +
           routing.size() + sorted_input.size() + sorted_output.size();
  }
};

}  // namespace unlimited_svg::detail
