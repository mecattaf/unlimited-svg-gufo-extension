// Adapted from mecattaf/hy-memory-gufo-extension by its author; MIT in this
// repository.
#include "unlimited_svg/session.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <gufo/ext/transfer_pool.hpp>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <vector>

#include "unlimited_svg/native_ops.hpp"

namespace {
namespace c = gufo::cache;
void Check(bool condition, const char* message) {
  if (!condition)
    throw std::runtime_error(message);
}
struct Guard final : c::MutationGuard {
  void BeforeOverwrite(c::ComponentId, c::Rows, c::Rows) override { ++writes; }
  void BeforeRelease(c::ComponentId, c::Rows, c::Rows) noexcept override {
    ++releases;
  }
  void AfterReset() noexcept override { ++resets; }
  std::size_t writes{}, releases{}, resets{};
};
void Settled(c::Completion completion) {
  Check(completion.Wait() == c::TransferResult::kSucceeded,
        "cache transfer failed");
}
std::vector<std::vector<std::byte>> Capture(unlimited_svg::Adapter& adapter,
                                            unlimited_svg::Slot& slot,
                                            c::Stream& stream) {
  const auto positions = adapter.Positions(slot);
  std::vector<std::vector<std::byte>> payloads;
  for (std::size_t i = 0; i < adapter.Components().size(); ++i) {
    const auto& d = adapter.Components()[i];
    const auto size = c::HasRows(d.kind) ? positions[i].valid_rows * d.row_bytes
                                         : d.state_bytes;
    auto& bytes = payloads.emplace_back(size);
    if (c::HasRows(d.kind))
      Settled(adapter.CopyRowsOut(slot, d.id, 0, positions[i].valid_rows, bytes,
                                  stream));
    else
      Settled(adapter.CapturePrivate(slot, d.id, bytes, stream));
  }
  return payloads;
}
void Restore(unlimited_svg::Adapter& adapter, unlimited_svg::Slot& slot,
             std::span<const c::ComponentPosition> positions,
             const std::vector<std::vector<std::byte>>& payloads,
             c::Stream& stream, bool omit_metadata_tail = false) {
  adapter.BeginRestore(slot, positions);
  // Reverse component and piece order exercises the adapter's independent
  // coverage accounting, rather than replaying its own capture order.
  for (std::size_t i = positions.size(); i-- > 0;) {
    const auto& d = adapter.Components()[i];
    const auto bytes = std::span(payloads[i]);
    if (c::HasRows(d.kind)) {
      const auto mid = positions[i].valid_rows / 2;
      Settled(adapter.CopyRowsIn(slot, d.id, mid, positions[i].valid_rows,
                                 bytes.subspan(mid * d.row_bytes), stream));
      Settled(adapter.CopyRowsIn(slot, d.id, 0, mid,
                                 bytes.first(mid * d.row_bytes), stream));
    } else {
      const auto mid = bytes.size() / 2;
      const auto end = bytes.size() - (omit_metadata_tail && i == 0 ? 1 : 0);
      Settled(adapter.LoadPrivatePiece(slot, d.id, mid,
                                       bytes.subspan(mid, end - mid), stream));
      Settled(
          adapter.LoadPrivatePiece(slot, d.id, 0, bytes.first(mid), stream));
    }
  }
}
}  // namespace

int main() {
  try {
    unlimited_svg::DecoderConfig config;
    config.hidden = 64;
    config.vocabulary = 32;
    config.layers = 2;
    config.heads = 4;
    config.head_dim = 16;
    auto layout = std::make_shared<unlimited_svg::SessionLayout>(config, 64);
    unlimited_svg::Adapter adapter(layout, {1, 2, 3, 4});
    Guard guard;
    auto owned = adapter.CreateSlot(guard);
    auto& slot = dynamic_cast<unlimited_svg::Slot&>(*owned);
    gufo::hip::TransferPool pool(1);
    auto stream = pool.TryAcquire();
    Check(stream != nullptr, "no transfer stream");
    slot.GuardExecution(0, 8);
    slot.position = 5;
    slot.prompt_tokens = 4;
    slot.logits_ready = true;
    for (std::size_t i = 0; i < layout->key_buffers.size(); ++i) {
      unlimited_svg::native::Check(
          hipMemset(slot.memory->data(layout->key_buffers[i]),
                    static_cast<int>(17 + i), 8 * layout->RowBytes()),
          "initialize keys");
      unlimited_svg::native::Check(
          hipMemset(slot.memory->data(layout->value_buffers[i]),
                    static_cast<int>(81 + i), 8 * layout->RowBytes()),
          "initialize values");
    }
    std::vector<std::byte> frontier(layout->frontier_bytes);
    for (std::size_t i = 0; i < frontier.size(); ++i)
      frontier[i] = std::byte((i * 13 + 19) & 255U);
    unlimited_svg::native::Check(hipMemcpy(slot.Hidden(), frontier.data(),
                                      frontier.size(), hipMemcpyHostToDevice),
                            "initialize private state");
    const auto positions = adapter.Positions(slot);
    const auto metadata = slot.Metadata();
    const auto expected = Capture(adapter, slot, *stream);

    Check(adapter.Invalidate(slot), "invalidate failed");
    slot.GuardExecution(0, 8);
    for (const auto id : layout->key_buffers)
      unlimited_svg::native::Check(
          hipMemset(slot.memory->data(id), 0, 8 * layout->RowBytes()),
          "clear keys");
    for (const auto id : layout->value_buffers)
      unlimited_svg::native::Check(
          hipMemset(slot.memory->data(id), 0, 8 * layout->RowBytes()),
          "clear values");
    unlimited_svg::native::Check(hipMemset(slot.Hidden(), 0, layout->frontier_bytes),
                            "clear private state");
    // Test corruption uses HIP's default stream, whereas production execution
    // and cache transfers use distinct nonblocking streams. Finish these
    // deliberately external writes before beginning the restore transaction.
    unlimited_svg::native::Check(hipDeviceSynchronize(),
                            "finish test corruption writes");
    Restore(adapter, slot, positions, expected, *stream);
    Check(adapter.Validate(slot, positions), "complete restore refused");
    Check(slot.Metadata() == metadata, "frontier metadata changed on restore");
    const auto restored = Capture(adapter, slot, *stream);
    for (std::size_t component = 0; component < expected.size(); ++component) {
      if (restored[component] != expected[component]) {
        const auto difference = std::mismatch(
            expected[component].begin(), expected[component].end(),
            restored[component].begin(), restored[component].end());
        std::cerr << "component " << component + 1 << ", first changed byte "
                  << (difference.first - expected[component].begin()) << '\n';
        throw std::runtime_error("checkpoint bytes changed on restore");
      }
    }

    Check(adapter.Invalidate(slot), "reset before negative control failed");
    Restore(adapter, slot, positions, expected, *stream, true);
    Check(!adapter.Validate(slot, positions),
          "partial metadata restore was accepted");
    Check(!slot.IsValid(), "failed restore remains executable");
    Check(!adapter.Validate(slot, positions), "failed restore latch was lost");
    Check(adapter.Invalidate(slot), "failed restore could not reset");
    Restore(adapter, slot, positions, expected, *stream);
    Check(adapter.Validate(slot, positions), "restore after reset failed");
    Check(Capture(adapter, slot, *stream) == expected,
          "repeated restore differs");
    auto second_owned = adapter.CreateSlot(guard);
    auto& second = dynamic_cast<unlimited_svg::Slot&>(*second_owned);
    Check(second.position == 0 && !second.logits_ready,
          "new session inherited request state");
    Restore(adapter, second, positions, expected, *stream);
    Check(adapter.Validate(second, positions), "second session restore failed");
    Check(Capture(adapter, second, *stream) == expected,
          "second session snapshot differs");
    Check(adapter.Invalidate(slot), "first session reset failed");
    Check(second.position == 5 && second.logits_ready,
          "reset leaked between request slots");
    slot.GuardExecution(0, 8);
    for (const auto id : layout->key_buffers)
      unlimited_svg::native::Check(
          hipMemsetAsync(slot.memory->data(id), 0, 8 * layout->RowBytes(),
                         slot.stream),
          "overwrite first session keys");
    for (const auto id : layout->value_buffers)
      unlimited_svg::native::Check(
          hipMemsetAsync(slot.memory->data(id), 0, 8 * layout->RowBytes(),
                         slot.stream),
          "overwrite first session values");
    unlimited_svg::native::Check(
        hipMemsetAsync(slot.Hidden(), 0, layout->frontier_bytes, slot.stream),
        "overwrite first session frontier");
    unlimited_svg::native::Check(hipStreamSynchronize(slot.stream),
                            "finish independent session overwrite");
    Check(Capture(adapter, second, *stream) == expected,
          "first session writes overwrote another request slot");

    auto bad_payloads = expected;
    bad_payloads[0][40] ^= std::byte{1};  // Layer count must match the layout.
    Restore(adapter, slot, positions, bad_payloads, *stream);
    Check(!adapter.Validate(slot, positions),
          "checkpoint with incompatible geometry was accepted");
    Check(!slot.IsValid(), "metadata mismatch did not latch failure");
    Check(adapter.Invalidate(slot), "metadata failure reset failed");

    auto bad_positions = positions;
    bad_positions.back().valid_rows -= 1;
    bool inconsistent_refused = false;
    try {
      adapter.BeginRestore(slot, bad_positions);
    } catch (const std::invalid_argument&) {
      inconsistent_refused = true;
    }
    Check(inconsistent_refused, "inconsistent KV positions were accepted");

    Restore(adapter, slot, positions, expected, *stream);
    Check(adapter.Validate(slot, positions), "final restore failed");
    Check(guard.writes > 0 && guard.releases > 0 && guard.resets >= 2,
          "cache mutation guards were bypassed");
    std::cout << "{\"status\":\"pass\",\"checks\":[\"target_kv\","
                 "\"hidden_and_logits\",\"frontier_metadata\",\"piece_order\","
                 "\"incomplete_restore_negative_control\",\"failure_latch\","
                 "\"repeated_restore\",\"slot_isolation\","
                 "\"metadata_geometry_negative_control\","
                 "\"position_consistency_negative_control\","
                 "\"mutation_guards\"]}\n";
    return 0;
  } catch (const std::exception& failure) {
    std::cerr << failure.what() << '\n';
    return 1;
  }
}
