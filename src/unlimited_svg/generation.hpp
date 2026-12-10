// Generation behaviour of plan 10 N6: the defaults a request gets when it does
// not say, and the stop-only loop guard.
//
// The loop detector and its parameters are Limn's (Limn_Image_to_SVG at
// 766159b, `LoopGuard` in worker/src/limn_worker/generate.py and
// `stuck_in_loop` in crates/limn-core/src/server/mod.rs; Copyright 2026 the
// Limn authors, Apache License 2.0), reimplemented here; see
// THIRD_PARTY_NOTICES.md.
#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>

namespace unlimited_svg {

// The temperature of a request that sends none: 0.5, the makers' demo
// setting. Set at integration from plan 10 N6's measurement on the showcase
// (fp32, greedy against temperature 0.5 with three seeds): the four long inputs
// finished with a valid SVG in 12 of 12 sampled runs against 2 of 4 greedy,
// and the short-eight mean rose by 0.28 +- 0.30 dB (docs/QUALITY.md section 3).
// A request that sends temperature 0 gets greedy decoding, the model card's
// run. top_k 0, top_p 1 and min_p 0 stay with any value.
inline constexpr float kDefaultTemperature = 0.5F;

// Whether the loop guard runs when --svg-loop-guard is not given. On: plan 10
// N6 allows it only if the guard fires on no retained output that finished by
// itself, and at integration it fired on none (237 outputs that ended with EOS,
// 36 of them sampled, both precisions; docs/artifacts/loop-guard-replay.json).
inline constexpr bool kLoopGuardDefault = true;

// Limn's parameters: the last `window` generated tokens repeat with a period
// of at most `max_period` tokens, checked whenever the generated count is a
// multiple of `every`.
struct LoopGuardParameters {
  std::size_t window{256};
  std::size_t max_period{8};
  std::size_t every{16};
};
inline constexpr LoopGuardParameters kLoopGuard{};

// The smallest period p in [1, max_period] such that each of the last
// `window` tokens equals the token p places before it, or nullopt. Needs at
// least window + max_period tokens (nullopt below that), as Limn's
// `stuck_in_loop` does. `generated` holds the generated tokens only: the
// prompt's 1,057 identical image tokens would look like a loop.
std::optional<std::size_t> LoopPeriod(
    std::span<const std::uint32_t> generated,
    const LoopGuardParameters& parameters = kLoopGuard) noexcept;

// The guard's decision once `generated` holds every token generated so far:
// LoopPeriod, consulted only when the count is a positive multiple of
// `every`. Generation then ends with these tokens; none is changed.
std::optional<std::size_t> LoopGuardFires(
    std::span<const std::uint32_t> generated,
    const LoopGuardParameters& parameters = kLoopGuard) noexcept;

// --svg-loop-guard: "on" or "off"; absent (nullptr) gives kLoopGuardDefault.
// Throws std::invalid_argument for any other value.
bool ParseLoopGuardOption(const std::string* value);

}  // namespace unlimited_svg
