// Adapted from mecattaf/hy-memory-gufo-extension by its author; MIT in this
// repository.
#include "session.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <gufo/ext/snapshot_copy.hpp>
#include <gufo/ext/transfer_pool.hpp>
#include <limits>
#include <stdexcept>
#include <string>

#include "native_ops.hpp"

namespace unlimited_svg {
namespace c = gufo::cache;
namespace {

class Completed final : public c::CompletionSignal {
public:
  bool Ready() const noexcept override { return true; }
  c::TransferResult Wait() noexcept override {
    return c::TransferResult::kSucceeded;
  }
};
c::Completion Done() {
  return c::Completion(std::make_unique<Completed>());
}

Slot& SlotOf(c::Slot& slot) {
  return dynamic_cast<Slot&>(slot);
}
const Slot& SlotOf(const c::Slot& slot) {
  return dynamic_cast<const Slot&>(slot);
}
std::size_t Index(c::ComponentId id, const SessionLayout& layout) {
  if (!id.value || id.value > layout.components.size())
    throw std::invalid_argument("unknown unlimited-svg cache component");
  return id.value - 1;
}
void Put(std::span<std::byte> bytes, std::size_t offset, std::uint64_t value) {
  for (std::size_t i = 0; i < 8; ++i)
    bytes[offset + i] = std::byte((value >> (i * 8)) & 255U);
}
std::uint64_t Get(std::span<const std::byte> bytes, std::size_t offset) {
  std::uint64_t value = 0;
  for (std::size_t i = 0; i < 8; ++i)
    value |= std::uint64_t(std::to_integer<unsigned>(bytes[offset + i]))
             << (i * 8);
  return value;
}
void Bounds(std::size_t first, std::size_t end, std::size_t size) {
  if (first > end || end > size)
    throw std::invalid_argument("invalid unlimited-svg cache transfer extent");
}
void Transfer(c::Stream& stream, void* destination, const void* source,
              std::size_t bytes, bool load) {
  auto* native_stream = dynamic_cast<gufo::hip::TransferStream*>(&stream);
  if (!native_stream)
    throw std::invalid_argument(
        "unlimited-svg cache requires a HIP transfer stream");
  if (!bytes)
    return;
  const auto status =
      load ? gufo::hip::CopySnapshotToDevice(destination, source, bytes,
                                             *native_stream)
           : gufo::hip::CopySnapshotToHost(destination, source, bytes,
                                           native_stream->Native());
  native::Check(status, "copy unlimited-svg cache state");
  // Complete before returning: discarded completion handles cannot hide a
  // failed load, and buffers are never touched after a failed transfer.
  if (native_stream->Synchronize() != c::TransferResult::kSucceeded)
    throw std::runtime_error("unlimited-svg cache transfer failed");
}
std::size_t StatePosition(const Slot& slot, std::size_t) {
  return slot.position;
}
void* ComponentData(Slot& slot, std::size_t index) {
  if (index == 1)
    return slot.memory->data(slot.layout->frontier_buffer);
  const auto layer = (index - 2) / 2;
  return slot.memory->data(
      (index % 2 == 0 ? slot.layout->key_buffers : slot.layout->value_buffers)
          .at(layer));
}
const void* ComponentData(const Slot& slot, std::size_t index) {
  return ComponentData(const_cast<Slot&>(slot), index);
}
}  // namespace

SessionLayout::SessionLayout(DecoderConfig config, std::size_t max_context)
    : text(std::move(config)),
      context(max_context),
      logits_offset(text.hidden * sizeof(std::uint16_t)),
      frontier_bytes(logits_offset + text.vocabulary * sizeof(float)) {
  if (!context || !text.layers || !text.heads || !text.head_dim ||
      !text.hidden || !text.vocabulary || context > SIZE_MAX - 8)
    throw std::invalid_argument("invalid unlimited-svg session geometry");
  components.push_back(
      {{1}, 1, c::ComponentKind::kPrivateState, 0, 0, kMetadataBytes});
  components.push_back(
      {{2}, 1, c::ComponentKind::kPrivateState, 0, 0, frontier_bytes});
  frontier_buffer = declaration.Fixed(frontier_bytes);
  for (std::size_t i = 0; i < text.layers; ++i) {
    const gufo::mem::RegionShape shape{RowBytes(), context + 8, 1, 0};
    key_buffers.push_back(declaration.Context(shape));
    value_buffers.push_back(declaration.Context(shape));
    for (unsigned plane = 0; plane < 2; ++plane)
      components.push_back({{static_cast<std::uint32_t>(components.size() + 1)},
                            1,
                            c::ComponentKind::kAppendRows,
                            RowBytes(),
                            256,
                            0});
  }
}

Slot::Slot(std::shared_ptr<const SessionLayout> value,
                           c::MutationGuard& guard)
    : layout(std::move(value)), guard_(guard) {
  std::string error;
  memory = gufo::mem::SessionState::Create(layout->declaration, &error);
  if (!memory)
    throw std::runtime_error("allocate unlimited-svg session: " + error);
  native::Check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking),
                "create unlimited-svg execution stream");
  for (std::size_t i = 0; i < layout->text.layers; ++i) {
    LayerKv pair{memory->data(layout->key_buffers[i]),
                 memory->data(layout->value_buffers[i])};
    target_kv.push_back(pair);
  }
}
Slot::~Slot() {
  if (stream) {
    const auto result = hipStreamSynchronize(stream);
    if (result != hipSuccess)
      std::fprintf(stderr,
                   "unlimited-svg session cleanup failed to settle: %s\n",
                   hipGetErrorString(result));
  }
  for (const auto& descriptor : layout->components)
    guard_.BeforeRelease(descriptor.id, 0, layout->context + 8);
  if (stream) {
    const auto result = hipStreamDestroy(stream);
    if (result != hipSuccess)
      std::fprintf(stderr, "unlimited-svg session stream cleanup failed: %s\n",
                   hipGetErrorString(result));
  }
}
bool Slot::ExecutionComplete() const noexcept {
  return !stream || hipStreamQuery(stream) == hipSuccess;
}
KvView Slot::TargetKv() const {
  return {target_kv, layout->context + 8};
}
void* Slot::Hidden() const {
  return memory->data(layout->frontier_buffer);
}
float* Slot::Logits() const {
  return reinterpret_cast<float*>(static_cast<std::byte*>(Hidden()) +
                                  layout->logits_offset);
}
std::shared_ptr<gufo::mem::StateAccount> Slot::Account() const {
  return memory->account();
}
void Slot::Ensure(std::size_t end) {
  if (!IsValid() || end > layout->context + 8)
    throw std::logic_error("unlimited-svg execution on an invalid session");
  std::string error;
  if (Account() && !Account()->Claim(end))
    throw std::runtime_error("unlimited-svg session memory admission refused");
  for (const auto id : layout->key_buffers)
    if (!memory->region(id)->Ensure(end, &error))
      throw std::runtime_error(error);
  for (const auto id : layout->value_buffers)
    if (!memory->region(id)->Ensure(end, &error))
      throw std::runtime_error(error);
}
void Slot::GuardExecution(std::size_t first, std::size_t end) {
  for (const auto& descriptor : layout->components)
    guard_.BeforeOverwrite(descriptor.id,
                           c::HasRows(descriptor.kind) ? first : 0,
                           c::HasRows(descriptor.kind) ? end : 1);
  Ensure(end);
}

std::array<std::byte, SessionLayout::kMetadataBytes> Slot::Metadata()
    const {
  std::array<std::byte, SessionLayout::kMetadataBytes> result{};
  Put(result, 0, 0x3153564b47565355ULL);  // USVGKVS1
  Put(result, 8, position);
  Put(result, 16, prompt_tokens);
  Put(result, 24, logits_ready ? 1 : 0);
  Put(result, 32, layout->context);
  Put(result, 40, layout->text.layers);
  Put(result, 48, layout->text.heads);
  Put(result, 56, layout->text.head_dim);
  Put(result, 64, layout->text.hidden);
  Put(result, 72, layout->text.vocabulary);
  return result;
}
void Slot::RestoreMetadata(std::span<const std::byte> bytes) {
  if (bytes.size() != SessionLayout::kMetadataBytes ||
      Get(bytes, 0) != 0x3153564b47565355ULL ||
      Get(bytes, 8) > layout->context || Get(bytes, 16) > Get(bytes, 8) ||
      Get(bytes, 24) > 1 || (Get(bytes, 24) && !Get(bytes, 8)) ||
      Get(bytes, 32) != layout->context ||
      Get(bytes, 40) != layout->text.layers ||
      Get(bytes, 48) != layout->text.heads ||
      Get(bytes, 56) != layout->text.head_dim ||
      Get(bytes, 64) != layout->text.hidden ||
      Get(bytes, 72) != layout->text.vocabulary ||
      std::any_of(bytes.begin() + 80, bytes.end(),
                  [](std::byte value) { return value != std::byte{}; }))
    throw std::invalid_argument("invalid unlimited-svg checkpoint metadata");
  position = Get(bytes, 8);
  prompt_tokens = Get(bytes, 16);
  logits_ready = Get(bytes, 24) != 0;
}

Adapter::Adapter(std::shared_ptr<const SessionLayout> layout,
                                 c::Identity identity)
    : layout_(std::move(layout)), identity_(std::move(identity)) {}
std::vector<c::BackingClass> Adapter::BackingPlan(
    std::size_t ram) const {
  // Same bounded pinned-backing geometry used by Gufo's LFM3 extension.
  constexpr std::size_t page = 65536, metadata_per_block = 1024, header = 4096;
  const auto payload = ram > (4U << 20U) ? (ram - (4U << 20U)) / 10 * 9 : 0;
  const auto blocks =
      payload > header ? (payload - header) / (page + metadata_per_block) : 0;
  return blocks
             ? std::vector<c::BackingClass>{{page, blocks,
                                             header +
                                                 blocks * metadata_per_block}}
             : std::vector<c::BackingClass>{};
}
c::Capabilities Adapter::GetCapabilities() const {
  return {.continuation = true, .persistent_encoding = true};
}
std::span<const c::ComponentDescriptor> Adapter::Components() const {
  return layout_->components;
}
c::Identity Adapter::CompatibilityIdentity() const {
  return identity_;
}
std::unique_ptr<c::Slot> Adapter::CreateSlot(c::MutationGuard& guard) {
  return std::make_unique<Slot>(layout_, guard);
}
std::vector<c::ComponentPosition> Adapter::Positions(
    const c::Slot& value) const {
  const auto& slot = SlotOf(value);
  if (!slot.IsValid())
    throw std::logic_error("unlimited-svg checkpoint from invalid session");
  std::vector<c::ComponentPosition> positions;
  for (std::size_t i = 0; i < layout_->components.size(); ++i)
    positions.push_back({layout_->components[i].id, StatePosition(slot, i)});
  return positions;
}
std::vector<c::Rows> Adapter::PlanPrefill(const c::Slot&, c::Rows first,
                                                  c::Rows end) const {
  Bounds(first, end, layout_->context);
  // Initial target prefill is one numerical partition. This matches the
  // independent batch-1 reference; the runner controls continuation policy.
  return first < end ? std::vector<c::Rows>{end} : std::vector<c::Rows>{};
}
void Adapter::BeginRestore(
    c::Slot& value, std::span<const c::ComponentPosition> positions) {
  auto& slot = SlotOf(value);
  std::lock_guard lock(slot.restore_mutex);
  if (slot.failed || slot.restoring ||
      positions.size() != layout_->components.size())
    throw std::logic_error("invalid unlimited-svg restore state");
  for (std::size_t i = 0; i < positions.size(); ++i) {
    if (positions[i].id != layout_->components[i].id ||
        positions[i].valid_rows > layout_->context ||
        positions[i].valid_rows != positions.front().valid_rows)
      throw std::invalid_argument("invalid unlimited-svg restore position");
  }
  native::Check(hipStreamSynchronize(slot.stream),
                "drain unlimited-svg before restore");
  for (const auto& descriptor : layout_->components)
    slot.guard_.BeforeOverwrite(descriptor.id, 0, layout_->context + 8);
  std::size_t needed = 0;
  for (const auto& position : positions)
    needed = std::max<std::size_t>(needed, position.valid_rows);
  slot.Ensure(needed);
  slot.expected.assign(positions.begin(), positions.end());
  slot.coverage.assign(positions.size(), {});
  slot.restoring = true;
}
c::Completion Adapter::CapturePrivate(const c::Slot& value,
                                              c::ComponentId id,
                                              std::span<std::byte> bytes,
                                              c::Stream& stream) {
  return CapturePrivatePiece(value, id, 0, bytes, stream);
}
c::Completion Adapter::CapturePrivatePiece(const c::Slot& value,
                                                   c::ComponentId id,
                                                   std::size_t offset,
                                                   std::span<std::byte> bytes,
                                                   c::Stream& stream) {
  const auto& slot = SlotOf(value);
  const auto index = Index(id, *layout_);
  if (!slot.IsValid() || index > 1)
    throw std::logic_error("invalid unlimited-svg private capture");
  const auto extent = layout_->components[index].state_bytes;
  if (offset > extent || bytes.size() > extent - offset)
    throw std::invalid_argument("invalid unlimited-svg private capture extent");
  native::Check(hipStreamSynchronize(slot.stream),
                "drain unlimited-svg checkpoint");
  if (index == 0) {
    const auto metadata = slot.Metadata();
    std::copy_n(metadata.begin() + offset, bytes.size(), bytes.begin());
  } else {
    Transfer(stream, bytes.data(),
             static_cast<const std::byte*>(ComponentData(slot, index)) + offset,
             bytes.size(), false);
  }
  return Done();
}
c::Completion Adapter::CopyRowsOut(const c::Slot& value,
                                           c::ComponentId id, c::Rows first,
                                           c::Rows end,
                                           std::span<std::byte> bytes,
                                           c::Stream& stream) {
  const auto& slot = SlotOf(value);
  const auto index = Index(id, *layout_);
  if (!slot.IsValid() || index < 2)
    throw std::logic_error("invalid unlimited-svg row capture");
  Bounds(first, end, StatePosition(slot, index));
  const auto row = layout_->RowBytes();
  if (bytes.size() != (end - first) * row)
    throw std::invalid_argument("wrong unlimited-svg row capture size");
  native::Check(hipStreamSynchronize(slot.stream),
                "drain unlimited-svg row capture");
  Transfer(
      stream, bytes.data(),
      static_cast<const std::byte*>(ComponentData(slot, index)) + first * row,
      bytes.size(), false);
  return Done();
}
c::Completion Adapter::CopyRowsIn(c::Slot& value, c::ComponentId id,
                                          c::Rows first, c::Rows end,
                                          std::span<const std::byte> bytes,
                                          c::Stream& stream) {
  auto& slot = SlotOf(value);
  std::lock_guard lock(slot.restore_mutex);
  try {
    const auto index = Index(id, *layout_);
    if (!slot.restoring || slot.failed || index < 2)
      throw std::logic_error("unlimited-svg row load outside restore");
    Bounds(first, end, slot.expected.at(index).valid_rows);
    const auto row = layout_->RowBytes();
    if (bytes.size() != (end - first) * row)
      throw std::invalid_argument("wrong unlimited-svg row restore size");
    Transfer(stream,
             static_cast<std::byte*>(ComponentData(slot, index)) + first * row,
             bytes.data(), bytes.size(), true);
    slot.coverage[index].emplace_back(first * row, end * row);
    return Done();
  } catch (...) {
    slot.failed = true;
    throw;
  }
}
c::Completion Adapter::LoadPrivate(c::Slot& value, c::ComponentId id,
                                           std::span<const std::byte> bytes,
                                           c::Stream& stream) {
  return LoadPrivatePiece(value, id, 0, bytes, stream);
}
c::Completion Adapter::LoadPrivatePiece(
    c::Slot& value, c::ComponentId id, std::size_t offset,
    std::span<const std::byte> bytes, c::Stream& stream) {
  auto& slot = SlotOf(value);
  std::lock_guard lock(slot.restore_mutex);
  try {
    const auto index = Index(id, *layout_);
    if (!slot.restoring || slot.failed || index > 1)
      throw std::logic_error("unlimited-svg private load outside restore");
    const auto extent = layout_->components[index].state_bytes;
    if (offset > extent || bytes.size() > extent - offset)
      throw std::invalid_argument(
          "invalid unlimited-svg private restore extent");
    if (index == 0)
      std::copy(bytes.begin(), bytes.end(),
                slot.restored_metadata.begin() + offset);
    else
      Transfer(stream,
               static_cast<std::byte*>(ComponentData(slot, index)) + offset,
               bytes.data(), bytes.size(), true);
    slot.coverage[index].emplace_back(offset, offset + bytes.size());
    return Done();
  } catch (...) {
    slot.failed = true;
    throw;
  }
}
bool Adapter::Validate(
    c::Slot& value, std::span<const c::ComponentPosition> positions) {
  auto& slot = SlotOf(value);
  std::lock_guard lock(slot.restore_mutex);
  try {
    if (!slot.restoring || slot.failed ||
        !std::equal(positions.begin(), positions.end(), slot.expected.begin(),
                    slot.expected.end()))
      throw std::logic_error("incomplete unlimited-svg restore");
    for (std::size_t i = 0; i < positions.size(); ++i) {
      auto pieces = slot.coverage[i];
      std::sort(pieces.begin(), pieces.end());
      std::size_t covered = 0;
      for (const auto& [first, end] : pieces) {
        if (first > covered)
          throw std::logic_error("hole in unlimited-svg restore");
        covered = std::max(covered, end);
      }
      const auto required = i < 2
                                ? layout_->components[i].state_bytes
                                : positions[i].valid_rows * layout_->RowBytes();
      if (covered != required)
        throw std::logic_error("incomplete unlimited-svg component restore");
    }
    slot.RestoreMetadata(slot.restored_metadata);
    for (std::size_t i = 0; i < positions.size(); ++i)
      if (StatePosition(slot, i) != positions[i].valid_rows)
        throw std::logic_error(
            "unlimited-svg metadata disagrees with restored rows");
    slot.restoring = false;
    return true;
  } catch (...) {
    slot.failed = true;
    return false;
  }
}
bool Adapter::Invalidate(c::Slot& value) noexcept {
  auto& slot = SlotOf(value);
  std::lock_guard lock(slot.restore_mutex);
  if (hipStreamSynchronize(slot.stream) != hipSuccess)
    return false;
  for (const auto& descriptor : layout_->components)
    slot.guard_.BeforeRelease(descriptor.id, 0, layout_->context + 8);
  slot.position = slot.prompt_tokens = 0;
  slot.logits_ready = false;
  slot.restoring = false;
  slot.failed = false;
  slot.expected.clear();
  slot.coverage.clear();
  slot.guard_.AfterReset();
  return true;
}

}  // namespace unlimited_svg
