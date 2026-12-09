// Adapted from mecattaf/hy-memory-gufo-extension by its author, with the image
// prompt context of mecattaf/granite-gufo-extension; MIT in this repository.
//
// The text runner of plan section 3.8: one fixed 1060-token prompt per
// request, whose rows 1..1057 are the vision tower's output; whole-prompt
// prefill; greedy device argmax unless the sampler needs the host; the
// optional stop-only loop guard of plan 10 N6 (generation.hpp).
#include "runner.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <gufo/ext/component_cache_resources.hpp>
#include <gufo/ext/crypto.hpp>
#include <gufo/ext/experimental/admission_query.hpp>
#include <gufo/ext/host_budget.hpp>
#include <gufo/ext/options.hpp>
#include <gufo/ext/sampling.hpp>
#include <initializer_list>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "detokenizer.hpp"
#include "generation.hpp"
#include "image.hpp"
#include "model_config.hpp"
#include "model_files.hpp"
#include "native_ops.hpp"
#include "prompt.hpp"
#include "session.hpp"
#include "svg_canvas.hpp"
#include "text.hpp"
#include "vision.hpp"

namespace unlimited_svg {
namespace e = gufo::ext;
namespace s = gufo::sampling;
namespace {
using Token = e::TextRunnerToken;

DecoderConfig DecoderSettings(Precision precision) {
  DecoderConfig config;
  config.precision = precision;
  return config;
}

std::size_t Sum(std::initializer_list<std::size_t> terms) {
  std::size_t total = 0;
  for (const auto term : terms) {
    if (term > std::numeric_limits<std::size_t>::max() - total)
      throw std::overflow_error("unlimited-svg: resource claim overflows");
    total += term;
  }
  return total;
}
std::size_t Mul(std::size_t left, std::size_t right) {
  if (left && right > std::numeric_limits<std::size_t>::max() / left)
    throw std::overflow_error("unlimited-svg: resource claim overflows");
  return left * right;
}

// The prepared image of one request. Its rows occupy prompt positions
// [kImageSpanBegin, kImageSpanEnd) and attend each other, so they are one span
// that prefill never splits.
struct ImageContext final : e::TextPromptContext {
  PreparedImage image;
  std::size_t PrefillStop(std::size_t position, bool up) const override {
    if (position > kImageSpanBegin && position < kImageSpanEnd)
      return up ? kImageSpanEnd : kImageSpanBegin;
    return position;
  }
};

struct RunnerState final : e::TextRunnerState {
  RunnerState(Slot& value, Adapter& owner) : slot(value), adapter(owner) {}
  void Invalidate() noexcept override {
    if (!adapter.Invalidate(slot))
      std::fprintf(stderr,
                   "unlimited-svg state invalidation failed: device work did "
                   "not settle\n");
  }
  std::shared_ptr<gufo::mem::StateAccount> state_account() const override {
    return slot.Account();
  }
  void SetCancellationCheck(const CancellationCheck& check) override {
    cancelled = check;
  }
  e::TextRunnerMeasuredResources MeasuredResources() const noexcept override {
    // Session state plus the encoded image rows on the device and the
    // prepared pixels on the host.
    std::size_t visual = image_rows.size();
    if (input)
      visual += input->image.pixels.size();
    return {.per_request_state_bytes = slot.memory->allocated_bytes() + visual,
            .temporary_scratch_bytes = std::nullopt};
  }
  bool Cancelled() const { return cancelled && cancelled(); }
  // The output canvas of the current generation (plan 12 A2). It belongs to
  // the generation, not to the KV state: it is rebuilt when the first token
  // after the prompt is selected and whenever the prompt context is set.
  void ResetCanvas() {
    canvas = SvgCanvas();
    canvas_before = SvgCanvas();
    canvas_position.reset();
  }

  Slot& slot;
  Adapter& adapter;
  CancellationCheck cancelled;
  std::shared_ptr<const ImageContext> input;
  // Projected image rows [kImageRows][hidden] of `input`, once encoded.
  native::DeviceBuffer image_rows;
  bool encoded{false};
  SvgCanvas canvas;
  // The canvas before the piece selected at `canvas_position` was fed, so a
  // repeated selection at that position replaces its piece instead of
  // feeding it twice.
  SvgCanvas canvas_before;
  std::optional<std::size_t> canvas_position;
  // The tokens advanced after the prompt, by position: Advance at position
  // prompt_tokens + i writes entry i and drops any later ones, so the first
  // slot.position - prompt_tokens entries are always the current
  // generation's. Read by the loop guard only.
  std::vector<Token> generated;
};
RunnerState& State(e::TextRunnerState& state) {
  return dynamic_cast<RunnerState&>(state);
}
const RunnerState& State(const e::TextRunnerState& state) {
  return dynamic_cast<const RunnerState&>(state);
}

class Runner final : public e::HipTextModelRunner {
public:
  Runner(std::shared_ptr<ModelFiles> files, std::size_t context,
         CanvasMode canvas_mode, Precision precision, bool loop_guard)
      : files_(std::move(files)),
        context_(context),
        canvas_mode_(canvas_mode),
        precision_(precision),
        loop_guard_(loop_guard),
        detokenizer_(files_->directory() / "tokenizer.json"),
        // One precision for both towers (plan 10 N1): fp32 runs the FP32
        // vision tower and hands its FP32 rows to the FP32 decoder.
        vision_(files_->Lookup(), blas_, VisionPrecisionFor(precision)),
        text_(files_->Lookup(), blas_, DecoderSettings(precision)),
        fixed_tokens_(FixedPromptTokens()) {
    const auto& config = text_.config();
    if (detokenizer_.VocabularySize() != config.vocabulary)
      throw std::runtime_error(
          "unlimited-svg: tokenizer vocabulary differs from the checkpoint");
    if (fixed_tokens_.size() != kPromptTokens)
      throw std::logic_error("unlimited-svg: fixed prompt has the wrong size");
    text_.Reserve(kPromptTokens, context_);
    layout_ = std::make_shared<SessionLayout>(config, context_);
    // Everything that changes kept bytes: weights, tokenizer and config (the
    // file identity), the arithmetic profile, the context and the
    // preprocessing version (plan 3.8).
    const auto material = std::string(NumericProfile(precision_)) + "\n" +
                          files_->Identity() +
                          "\ncontext=" + std::to_string(context_) +
                          "\nprep=" + std::string(kPreprocessingVersion);
    identity_.assign(material.begin(), material.end());
    // The BOS row before the image depends on no pixels: its prefix identity
    // names the preprocessing version only.
    gufo::crypto::Sha256Hasher version;
    version.Update(std::span(
        reinterpret_cast<const std::uint8_t*>(kPreprocessingVersion.data()),
        kPreprocessingVersion.size()));
    const auto digest = version.Finish();
    version_identity_.assign(digest.begin(), digest.end());
    device_tokens_.Resize(kPromptTokens * sizeof(Token));
    device_argmax_.Resize(sizeof(Token));
    host_logits_.resize(config.vocabulary);
  }

  e::TextRunnerDescriptor Descriptor() const override {
    return {.model_id = std::string(kModelId),
            .state_abi = std::string(NumericProfile(precision_)),
            .max_context = static_cast<std::uint32_t>(context_),
            .capabilities = {.supports_vision = true,
                             .incremental_prefill = false,
                             .final_token_advance_required = true,
                             .incremental_text_is_exact = true,
                             .prefill_alignment = context_},
            .sampling_defaults = SamplingDefaults(),
            .scheduling = {context_, 1, 1}};
  }
  e::TextRunnerResourceClaim ResourceClaim() const override {
    const auto& config = text_.config();
    const auto state =
        layout_->declaration.Bytes(gufo::mem::StateBytes::kPages);
    const auto demand =
        gufo::mem::DemandMapped()
            ? layout_->declaration.ContextBytes(gufo::mem::StateBytes::kPages)
            : 0;
    // Image rows on the device and prepared pixels on the host, per request.
    const auto visual =
        Sum({Mul(Mul(kImageRows, config.hidden), ImageRowElementBytes()),
             Mul(Mul(kImageSide, kImageSide), 3)});
    // Independently owned, retained allocations: the shared hipBLASLt
    // workspace, the vision scratch, the decoder scratch, and the runner's
    // token, argmax and host-logit buffers.
    const auto scratch =
        Sum({native::Blas::kWorkspaceBytes, vision_.ScratchBytes(),
             text_.ScratchBytesForRows(kPromptTokens, context_),
             Mul(kPromptTokens, sizeof(Token)), sizeof(Token),
             Mul(host_logits_.size(), sizeof(float))});
    const auto memory = gufo::hip::QueryAdmissionMemory();
    return {.resident_weights_bytes =
                Sum({text_.ResidentBytes(), vision_.ResidentBytes()}),
            .state_capacity_bytes =
                memory ? std::optional<std::size_t>(memory->free_bytes)
                       : std::nullopt,
            .per_request_state_bytes = Sum({state, visual}),
            .temporary_scratch_bytes = scratch,
            .retained_snapshot_capacity_bytes = std::size_t{1} << 30U,
            .retained_snapshot_ceiling_bytes = std::size_t{8} << 30U,
            .requires_device_runtime_lock = true,
            .prompt_state_bytes_per_token =
                Mul(Mul(layout_->RowBytes(), 2), config.layers),
            .prompt_admission_budget_bytes = std::nullopt,
            .prompt_admission_available_bytes = {},
            .demand_mapped_state_bytes = demand};
  }
  std::vector<e::TextExecutionPlan> SupportedPlans() const override {
    return {{e::TextExecutionPlanKind::kSerial, 1}};
  }
  std::shared_ptr<const s::ConstraintVocabulary> BuildConstraintVocabulary()
      const override {
    return std::make_shared<s::ConstraintVocabulary>(
        detokenizer_.VocabularySize(), [&](std::uint32_t id) {
          return s::ConstraintVocabulary::Piece{detokenizer_.Pieces().at(id),
                                                detokenizer_.IsStop(id)};
        });
  }
  std::uint32_t VocabularySize() const override {
    return detokenizer_.VocabularySize();
  }
  std::vector<Token> Tokenize(std::string_view) const override {
    throw std::invalid_argument(
        "unlimited-svg: text completion is not supported; send one image in "
        "a chat request");
  }
  std::optional<std::vector<Token>> RenderAndTokenize(
      const e::ChatRequest& request) const override {
    (void)RequireSingleImage(request);
    return fixed_tokens_;
  }
  std::optional<e::TextPreparedPrompt> PreparePrompt(
      const e::ChatRequest& request) const override {
    const auto& part = RequireSingleImage(request);
    if (!part.bytes || part.bytes->empty())
      throw std::invalid_argument("unlimited-svg: the image part has no bytes");
    // The bytes are the encoded file the host extracted from the request;
    // PrepareImage decodes, flattens, resizes and pads it (plan 3.1).
    auto context = std::make_shared<ImageContext>();
    context->image = PrepareImage(std::span<const std::uint8_t>(*part.bytes));
    const auto digest = PixelDigest(context->image);
    context->cache_identity.assign(digest.begin(), digest.end());
    context->cache_prefixes.push_back(
        {kImageSpanBegin, std::vector<std::uint8_t>(version_identity_.begin(),
                                                    version_identity_.end())});
    return e::TextPreparedPrompt{fixed_tokens_, std::move(context), 0};
  }
  std::optional<std::size_t> CountPromptTokens(
      const e::ChatRequest& request) const override {
    (void)RequireSingleImage(request);
    return kPromptTokens;
  }
  std::optional<std::string> RenderPrompt(
      const e::ChatRequest&) const override {
    return std::string(kPromptText);
  }
  void SetPromptContext(
      e::TextRunnerState& value,
      std::shared_ptr<const e::TextPromptContext> context) const override {
    auto& state = State(value);
    auto image = std::dynamic_pointer_cast<const ImageContext>(context);
    if (context && !image)
      throw std::invalid_argument("unlimited-svg: invalid prompt context");
    state.input = std::move(image);
    state.encoded = false;
    state.ResetCanvas();
    state.generated.clear();
  }
  e::InitialOutputState InitialOutputState(
      const e::ChatRequest&) const override {
    return e::InitialOutputState::kText;
  }
  std::string Decode(std::span<const Token> tokens) const override {
    return detokenizer_.Decode(tokens);
  }

  std::unique_ptr<e::ComponentCacheResources> CreateComponentCacheResources(
      gufo::cache::ResourceLedger& ledger, std::size_t) const override {
    return Resources(ledger, 1);
  }
  std::unique_ptr<e::ComponentCacheResources>
  CreateComponentCacheResourcesForSessions(
      gufo::cache::ResourceLedger& ledger, std::size_t,
      std::size_t sessions) const override {
    return Resources(ledger, sessions);
  }
  std::unique_ptr<e::TextRunnerState> BindComponentState(
      gufo::cache::Adapter& adapter, gufo::cache::Slot& slot) const override {
    return std::make_unique<RunnerState>(dynamic_cast<Slot&>(slot),
                                         dynamic_cast<Adapter&>(adapter));
  }
  void ReconcileComponentState(e::TextRunnerState& value,
                               std::size_t position) const override {
    if (State(value).slot.position != position)
      throw std::logic_error(
          "unlimited-svg: restored checkpoint frontier mismatch");
  }
  bool HasDecodeFrontier(const e::TextRunnerState& value) const override {
    return State(value).slot.logits_ready;
  }
  bool CanContinue(const e::TextRunnerState& value,
                   std::size_t prompt_tokens) const override {
    const auto& slot = State(value).slot;
    // Only the unchanged whole prompt: a generated frontier, or any other
    // prompt length, acquires a fresh state.
    return slot.logits_ready && slot.position == slot.prompt_tokens &&
           prompt_tokens == slot.prompt_tokens &&
           prompt_tokens == kPromptTokens;
  }
  std::size_t CheckpointPosition(
      const e::TextRunnerState& value) const override {
    return State(value).slot.position;
  }

  e::TextPrefillStep Prefill(e::TextRunnerState& value,
                             std::span<const Token> prompt, std::size_t offset,
                             std::size_t budget) const override {
    auto& state = State(value);
    auto& slot = state.slot;
    if (offset != slot.position || offset || prompt.size() != kPromptTokens ||
        budget < prompt.size() || prompt.size() > context_)
      throw std::invalid_argument(
          "unlimited-svg: requires a whole-prompt prefill of the fixed "
          "1060-token prompt within the configured context");
    if (!std::equal(prompt.begin(), prompt.end(), fixed_tokens_.begin(),
                    fixed_tokens_.end()))
      throw std::invalid_argument(
          "unlimited-svg: the prompt differs from the fixed image prompt");
    if (!state.input)
      throw std::invalid_argument(
          "unlimited-svg: the prompt has no image; send one image in a chat "
          "request");
    if (state.Cancelled())
      throw std::runtime_error("generation cancelled");
    const std::function<bool()> cancelled = [&state] {
      return state.Cancelled();
    };
    const auto& config = text_.config();
    // The image rows are kept in the vision tower's element type: bf16 in
    // bf16, FP32 in fp32 (the decoder's activation type in both modes).
    const auto row_bytes = config.hidden * ImageRowElementBytes();
    const auto image_bytes = kImageRows * row_bytes;
    std::lock_guard lock(execution_mutex_);
    slot.GuardExecution(0, prompt.size());
    if (!state.encoded) {
      const auto image =
          vision_.Encode(state.input->image, slot.stream, cancelled);
      if (!image.rows || image.count != kImageRows ||
          image.width != config.hidden)
        throw std::runtime_error(
            "unlimited-svg: vision output shape differs from the prompt");
      if (image.dtype != ImageRowDtype())
        throw std::logic_error(
            "unlimited-svg: vision rows differ from the decoder's precision");
      state.image_rows.Resize(image_bytes);
      native::Check(
          hipMemcpyAsync(state.image_rows.data(), image.rows, image_bytes,
                         hipMemcpyDeviceToDevice, slot.stream),
          "keep unlimited-svg image rows");
      state.encoded = true;
    }
    UploadTokens(prompt, slot.stream);
    auto* embeddings =
        text_.Embed(static_cast<const Token*>(device_tokens_.data()),
                    prompt.size(), slot.stream);
    // The rows are already in the embeddings' element type (FP32 rows into
    // FP32 embeddings, bf16 into bf16).
    native::Check(hipMemcpyAsync(static_cast<std::byte*>(embeddings) +
                                     kImageSpanBegin * row_bytes,
                                 state.image_rows.data(), image_bytes,
                                 hipMemcpyDeviceToDevice, slot.stream),
                  "insert unlimited-svg image rows");
    const auto output =
        text_.Forward(embeddings, prompt.size(), 0, slot.TargetKv(), false,
                      slot.stream, cancelled);
    SaveFrontier(slot, output, prompt.size() - 1);
    native::Check(hipStreamSynchronize(slot.stream),
                  "finish unlimited-svg prefill");
    slot.position = slot.prompt_tokens = prompt.size();
    slot.logits_ready = true;
    return {prompt.size(), true};
  }
  e::TextDecodeSelection SelectNext(e::TextRunnerState& value,
                                    s::SamplerState& sampler) const override {
    std::lock_guard lock(execution_mutex_);
    auto& state = State(value);
    if (!state.slot.logits_ready)
      throw std::logic_error("unlimited-svg: decode without logits");
    // The loop guard ends generation before a selection, as EOS would, and
    // never changes a token. Not with stop_at_eos off (a fixed-length run).
    if (loop_guard_ && value.stop_at_eos() && LoopStops(state))
      return {.stop = true,
              .token = kEosToken,
              .piece = std::string{},
              .logprobs = std::nullopt};
    auto selection = Select(state.slot, sampler, value.stop_at_eos());
    if (!selection.stop)
      selection.piece = Publish(state, selection.piece);
    return selection;
  }
  // The bytes the canvas holds back (an unfinished root tag). SelectNext has
  // already fed the unadvanced selection's piece, so it is not added again.
  std::string HeldText(const e::TextRunnerState& value,
                       std::optional<Token> unadvanced) const override {
    (void)unadvanced;
    return std::string(State(value).canvas.Held());
  }
  void Advance(e::TextRunnerState& value, Token token) const override {
    auto& state = State(value);
    auto& slot = state.slot;
    std::lock_guard lock(execution_mutex_);
    if (slot.position >= context_ || token >= text_.config().vocabulary)
      throw std::invalid_argument(
          "unlimited-svg: decode exceeds the context or the vocabulary");
    if (state.Cancelled())
      throw std::runtime_error("generation cancelled");
    slot.GuardExecution(slot.position, slot.position + 1);
    UploadTokens(std::span(&token, 1), slot.stream);
    const auto* embeddings = text_.Embed(
        static_cast<const Token*>(device_tokens_.data()), 1, slot.stream);
    const auto output = text_.Forward(embeddings, 1, slot.position,
                                      slot.TargetKv(), false, slot.stream);
    SaveFrontier(slot, output, 0);
    native::Check(hipStreamSynchronize(slot.stream),
                  "finish unlimited-svg decode");
    if (slot.position >= slot.prompt_tokens) {
      state.generated.resize(slot.position - slot.prompt_tokens);
      state.generated.push_back(token);
    }
    ++slot.position;
    slot.logits_ready = true;
  }

private:
  // The element type of the vision tower's output rows, which the runner
  // keeps per request: FP32 in fp32, bf16 in bf16.
  StageDtype ImageRowDtype() const {
    return vision_.precision() == VisionPrecision::kFloat32
               ? StageDtype::kFloat32
               : StageDtype::kBf16;
  }
  std::size_t ImageRowElementBytes() const {
    return ImageRowDtype() == StageDtype::kFloat32 ? sizeof(float)
                                                   : sizeof(std::uint16_t);
  }
  // Whether the loop guard ends the generation at the current frontier:
  // LoopGuardFires over the tokens generated so far. Logs the stop, which
  // the client sees as an ordinary stop (finish_reason "stop").
  bool LoopStops(const RunnerState& state) const {
    const auto& slot = state.slot;
    if (slot.position < slot.prompt_tokens)
      return false;
    const auto count = slot.position - slot.prompt_tokens;
    if (count > state.generated.size())
      return false;
    const auto generated = std::span<const Token>(state.generated).first(count);
    const auto period = LoopGuardFires(generated);
    if (!period)
      return false;
    std::fprintf(stderr,
                 "[unlimited-svg] loop guard: generation ended after %zu "
                 "tokens; the last %zu repeat with a period of %zu\n",
                 count, kLoopGuard.window, *period);
    return true;
  }
  // Feeds one raw piece through the generation's output canvas and returns
  // the bytes to publish. The first selection after the prompt starts a new
  // canvas from the prepared image's box.
  std::string Publish(RunnerState& state, const std::string& piece) const {
    const auto position = state.slot.position;
    if (position == state.slot.prompt_tokens) {
      state.canvas = MakeCanvas(state);
    } else if (state.canvas_position == position) {
      state.canvas = state.canvas_before;
    }
    state.canvas_before = state.canvas;
    state.canvas_position = position;
    return state.canvas.Feed(piece);
  }
  SvgCanvas MakeCanvas(const RunnerState& state) const {
    if (canvas_mode_ != CanvasMode::kSource || !state.input)
      return SvgCanvas();
    const auto& image = state.input->image;
    return SvgCanvas(
        CanvasMode::kSource,
        CanvasBox{image.source_width, image.source_height, image.content_x,
                  image.content_y, image.content_width, image.content_height});
  }
  std::unique_ptr<e::ComponentCacheResources> Resources(
      gufo::cache::ResourceLedger& ledger, std::size_t sessions) const {
    gufo::hip::ComponentCacheHooks hooks;
    hooks.host_ceiling = [] { return e::HostSnapshotCeilingBytes(); };
    const auto transfers = gufo::hip::PlanComponentTransfers(sessions);
    hooks.transfer_streams = transfers.native_streams;
    hooks.transfer_leases = transfers.leases;
    hooks.warn = [](std::string_view message) {
      std::fprintf(stderr, "[unlimited-svg cache] %.*s\n",
                   static_cast<int>(message.size()), message.data());
    };
    hooks.info = hooks.warn;
    return gufo::hip::CreateHipComponentCacheResources(
        std::make_unique<Adapter>(layout_, identity_), ledger,
        std::move(hooks));
  }
  void UploadTokens(std::span<const Token> tokens, hipStream_t stream) const {
    device_tokens_.Resize(tokens.size_bytes());
    native::Check(
        hipMemcpyAsync(device_tokens_.data(), tokens.data(),
                       tokens.size_bytes(), hipMemcpyHostToDevice, stream),
        "upload unlimited-svg input tokens");
  }
  void SaveFrontier(Slot& slot, const TextOutput& output,
                    std::size_t row) const {
    const auto& config = text_.config();
    // bf16 or FP32 hidden rows (SessionLayout sizes the frontier to match).
    const auto hidden_bytes = config.hidden * ActivationBytes(precision_);
    const auto* hidden =
        static_cast<const std::byte*>(output.normalized_hidden) +
        row * hidden_bytes;
    const auto* logits =
        output.logits + (output.logit_rows == 1 ? 0 : row * config.vocabulary);
    native::Check(hipMemcpyAsync(slot.Hidden(), hidden, hidden_bytes,
                                 hipMemcpyDeviceToDevice, slot.stream),
                  "save unlimited-svg hidden frontier");
    native::Check(hipMemcpyAsync(slot.Logits(), logits,
                                 host_logits_.size() * sizeof(float),
                                 hipMemcpyDeviceToDevice, slot.stream),
                  "save unlimited-svg logit frontier");
  }
  e::TextDecodeSelection Select(const Slot& slot, s::SamplerState& sampler,
                                bool stop_at_eos) const {
    if (!sampler.config().logprobs &&
        sampler.config().can_use_unmodified_argmax()) {
      native::Argmax(slot.Logits(), static_cast<Token*>(device_argmax_.data()),
                     1, detokenizer_.VocabularySize(), slot.stream);
      Token token = 0;
      native::Check(hipMemcpyAsync(&token, device_argmax_.data(), sizeof(token),
                                   hipMemcpyDeviceToHost, slot.stream),
                    "read unlimited-svg argmax");
      native::Check(hipStreamSynchronize(slot.stream),
                    "finish unlimited-svg argmax");
      if (token < detokenizer_.VocabularySize() &&
          sampler.CanSelectArgmax(token)) {
        const auto stop = stop_at_eos && detokenizer_.IsStop(token);
        return {.stop = stop,
                .token = token,
                .piece = stop ? std::string{} : detokenizer_.Pieces().at(token),
                .logprobs = std::nullopt};
      }
    }
    native::Check(hipMemcpyAsync(host_logits_.data(), slot.Logits(),
                                 host_logits_.size() * sizeof(float),
                                 hipMemcpyDeviceToHost, slot.stream),
                  "read unlimited-svg logits");
    native::Check(hipStreamSynchronize(slot.stream),
                  "finish unlimited-svg logit read");
    const auto valid_logits = std::span<const float>(host_logits_)
                                  .first(detokenizer_.VocabularySize());
    const auto token = sampler.Sample(valid_logits);
    const auto stop = stop_at_eos && detokenizer_.IsStop(token);
    return {.stop = stop,
            .token = token,
            .piece = stop ? std::string{} : detokenizer_.Pieces().at(token),
            .logprobs = s::CollectLogprobs(valid_logits, token,
                                           sampler.config().logprobs)};
  }

  // Declaration order is construction order: the files outlive every view
  // of their mapping, and blas_ outlives the two encoders that borrow it.
  std::shared_ptr<ModelFiles> files_;
  std::size_t context_{};
  CanvasMode canvas_mode_{CanvasMode::kSource};
  Precision precision_{Precision::kFp32};
  bool loop_guard_{kLoopGuardDefault};
  Detokenizer detokenizer_;
  mutable native::Blas blas_;
  mutable VisionEncoder vision_;
  mutable TextDecoder text_;
  std::vector<Token> fixed_tokens_;
  std::shared_ptr<const SessionLayout> layout_;
  gufo::cache::Identity identity_;
  std::vector<std::uint8_t> version_identity_;
  mutable std::mutex execution_mutex_;
  mutable native::DeviceBuffer device_tokens_, device_argmax_;
  mutable std::vector<float> host_logits_;
};
}  // namespace

gufo::sampling::TextSamplingDefaults SamplingDefaults() {
  // Every control is set, so a request that sends only a temperature keeps
  // top_k 0, top_p 1 and min_p 0 (Gufo's ResolveTextSampling, then
  // ParseSamplingConfig over these values).
  s::TextSamplingValues values;
  values.temperature = kDefaultTemperature;
  values.top_k = 0;
  values.top_p = 1.0F;
  values.min_p = 0.0F;
  values.repeat_penalty = 1.0F;
  return s::TextSamplingDefaults{values, values, values};
}

std::shared_ptr<e::TextModelRunner> CreateRunner(
    const e::TextRunnerOptions& options, std::string* error) {
  try {
    // Reject unsupported controls before mapping files or uploading weights.
    if (options.enable_yarn)
      throw std::invalid_argument("unlimited-svg: YaRN is not supported");
    if (options.speculative.backend != e::TextSpeculativeBackend::kDisabled)
      throw std::invalid_argument(
          "unlimited-svg: speculative decoding is not supported; the "
          "checkpoint has no draft head");
    // --svg-canvas (plan 12 A2): source by default.
    const auto* canvas =
        e::FindOption<std::string>(options.provider_options, "--svg-canvas");
    const auto canvas_mode =
        canvas ? ParseCanvasMode(*canvas) : CanvasMode::kSource;
    // --svg-precision (plan 10 N1): fp32 by default; bf16 is 0.1.0's
    // arithmetic, bit-identical to the model card's PyTorch BF16 run.
    const auto* precision_text =
        e::FindOption<std::string>(options.provider_options, "--svg-precision");
    const auto precision =
        precision_text ? ParsePrecision(*precision_text) : Precision::kFp32;
    // --svg-loop-guard (plan 10 N6): kLoopGuardDefault when absent.
    const bool loop_guard = ParseLoopGuardOption(e::FindOption<std::string>(
        options.provider_options, "--svg-loop-guard"));
    const std::size_t context =
        options.max_context ? options.max_context : kNativeContext;
    if (context < kPromptTokens + 1 || context > kNativeContext)
      throw std::invalid_argument("unlimited-svg: --context must be between " +
                                  std::to_string(kPromptTokens + 1) + " and " +
                                  std::to_string(kNativeContext));
    auto files = std::make_shared<ModelFiles>(options.model_path);
    ValidateConfig(files->config());
    return std::make_shared<Runner>(std::move(files), context, canvas_mode,
                                    precision, loop_guard);
  } catch (const std::exception& failure) {
    if (error)
      *error = failure.what();
    return nullptr;
  } catch (...) {
    if (error)
      *error = "unlimited-svg: runner creation failed";
    return nullptr;
  }
}

}  // namespace unlimited_svg
