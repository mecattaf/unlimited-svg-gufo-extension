// Adapted from mecattaf/hy-memory-gufo-extension by its author; MIT in this
// repository. Renamed, with
// the geometry taken from DecoderConfig (query heads == key/value heads).
#pragma once

#include <array>
#include <atomic>
#include <functional>
#include <gufo/ext/adapter.hpp>
#include <gufo/ext/experimental/state_memory.hpp>
#include <gufo/ext/state.hpp>
#include <memory>
#include <mutex>
#include <span>
#include <utility>
#include <vector>

#include "text.hpp"

namespace unlimited_svg {

struct SessionLayout {
  static constexpr std::size_t kMetadataBytes = 128;
  DecoderConfig text;
  std::size_t context;
  gufo::mem::StateDeclaration declaration{8};
  std::vector<gufo::mem::StateBufferId> key_buffers;
  std::vector<gufo::mem::StateBufferId> value_buffers;
  gufo::mem::StateBufferId frontier_buffer;
  std::size_t logits_offset;
  std::size_t frontier_bytes;
  std::vector<gufo::cache::ComponentDescriptor> components;

  SessionLayout(DecoderConfig config, std::size_t max_context);
  // One K or V row: bf16, or FP32 in fp32 precision.
  std::size_t RowBytes() const {
    return text.heads * text.head_dim * ActivationBytes(text.precision);
  }
};

class Adapter;

class Slot final : public gufo::cache::Slot {
public:
  Slot(std::shared_ptr<const SessionLayout> layout,
       gufo::cache::MutationGuard& guard);
  ~Slot() override;
  bool IsValid() const noexcept override { return !restoring && !failed; }
  bool ExecutionComplete() const noexcept override;
  void Ensure(std::size_t end);
  void GuardExecution(std::size_t first, std::size_t end);
  KvView TargetKv() const;
  void* Hidden() const;
  float* Logits() const;
  std::shared_ptr<gufo::mem::StateAccount> Account() const;
  std::array<std::byte, SessionLayout::kMetadataBytes> Metadata() const;
  void RestoreMetadata(std::span<const std::byte> bytes);

  std::shared_ptr<const SessionLayout> layout;
  std::unique_ptr<gufo::mem::SessionState> memory;
  std::vector<LayerKv> target_kv;
  std::size_t position{};
  std::size_t prompt_tokens{};
  bool logits_ready{};
  hipStream_t stream{};

private:
  friend class Adapter;
  gufo::cache::MutationGuard& guard_;
  bool restoring{};
  std::atomic<bool> failed{false};
  std::mutex restore_mutex;
  std::vector<gufo::cache::ComponentPosition> expected;
  std::vector<std::vector<std::pair<std::size_t, std::size_t>>> coverage;
  std::array<std::byte, SessionLayout::kMetadataBytes> restored_metadata{};
};

class Adapter final : public gufo::cache::Adapter {
public:
  Adapter(std::shared_ptr<const SessionLayout> layout,
          gufo::cache::Identity identity);
  std::vector<gufo::cache::BackingClass> BackingPlan(
      std::size_t ram) const override;
  gufo::cache::Capabilities GetCapabilities() const override;
  std::span<const gufo::cache::ComponentDescriptor> Components() const override;
  gufo::cache::Identity CompatibilityIdentity() const override;
  std::unique_ptr<gufo::cache::Slot> CreateSlot(
      gufo::cache::MutationGuard&) override;
  std::vector<gufo::cache::ComponentPosition> Positions(
      const gufo::cache::Slot&) const override;
  std::vector<gufo::cache::Rows> PlanPrefill(
      const gufo::cache::Slot&, gufo::cache::Rows first,
      gufo::cache::Rows end) const override;
  void BeginRestore(gufo::cache::Slot&,
                    std::span<const gufo::cache::ComponentPosition>) override;
  gufo::cache::Completion CapturePrivate(const gufo::cache::Slot&,
                                         gufo::cache::ComponentId,
                                         std::span<std::byte>,
                                         gufo::cache::Stream&) override;
  gufo::cache::Completion CapturePrivatePiece(const gufo::cache::Slot&,
                                              gufo::cache::ComponentId,
                                              std::size_t, std::span<std::byte>,
                                              gufo::cache::Stream&) override;
  gufo::cache::Completion CopyRowsOut(const gufo::cache::Slot&,
                                      gufo::cache::ComponentId,
                                      gufo::cache::Rows, gufo::cache::Rows,
                                      std::span<std::byte>,
                                      gufo::cache::Stream&) override;
  gufo::cache::Completion CopyRowsIn(gufo::cache::Slot&,
                                     gufo::cache::ComponentId,
                                     gufo::cache::Rows, gufo::cache::Rows,
                                     std::span<const std::byte>,
                                     gufo::cache::Stream&) override;
  gufo::cache::Completion LoadPrivate(gufo::cache::Slot&,
                                      gufo::cache::ComponentId,
                                      std::span<const std::byte>,
                                      gufo::cache::Stream&) override;
  gufo::cache::Completion LoadPrivatePiece(gufo::cache::Slot&,
                                           gufo::cache::ComponentId,
                                           std::size_t,
                                           std::span<const std::byte>,
                                           gufo::cache::Stream&) override;
  bool Validate(gufo::cache::Slot&,
                std::span<const gufo::cache::ComponentPosition>) override;
  bool Invalidate(gufo::cache::Slot&) noexcept override;

private:
  std::shared_ptr<const SessionLayout> layout_;
  gufo::cache::Identity identity_;
};

}  // namespace unlimited_svg
