// unlimited_svg_generation_test
// unlimited_svg_generation_test --replay TOKEN_IDS.json...
//
// Without arguments: checks the loop guard (LoopPeriod, LoopGuardFires) on
// hand-built sequences, Limn's own test among them, and the option parser.
// Returns 0 when every check passes, else 1.
//
// With --replay: runs the guard as the runner does over each retained output
// (a token_ids.json with "ids", generated tokens with EOS last when the output
// ended by itself) and prints one JSON line per file: whether and where it
// fires. The runner consults the guard before each selection with the tokens
// advanced so far, so an output of n tokens plus EOS is checked at every count
// from 1 to n. Returns 0 when every file was read, else 1.
#include "unlimited_svg/generation.hpp"

#include <cstddef>
#include <cstdint>
#include <exception>
#include <fstream>
#include <gufo/ext/json.hpp>
#include <iostream>
#include <iterator>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

namespace us = unlimited_svg;
using Tokens = std::vector<std::uint32_t>;

int failures = 0;

void Check(bool condition, const std::string& what) {
  if (!condition) {
    ++failures;
    std::cerr << "FAIL " << what << "\n";
  }
}

std::string Show(std::optional<std::size_t> value) {
  return value ? std::to_string(*value) : std::string("none");
}

void CheckPeriod(const Tokens& tokens, std::optional<std::size_t> expected,
                 const std::string& name) {
  const auto period = us::LoopPeriod(tokens);
  Check(period == expected,
        name + ": period " + Show(period) + ", expected " + Show(expected));
}

Tokens Counting(std::size_t count, std::uint32_t first = 1000) {
  Tokens tokens(count);
  for (std::size_t i = 0; i < count; ++i)
    tokens[i] = first + static_cast<std::uint32_t>(i);
  return tokens;
}

// `prefix` distinct tokens, then `count` tokens of the cycle 1..period.
Tokens Cycle(std::size_t prefix, std::size_t period, std::size_t count) {
  auto tokens = Counting(prefix);
  for (std::size_t i = 0; i < count; ++i)
    tokens.push_back(static_cast<std::uint32_t>(1 + i % period));
  return tokens;
}

void CheckLimn() {
  // crates/limn-core/src/server/mod.rs, loop_guard_needs_a_long_short_period.
  Tokens tokens(300);
  for (std::size_t i = 0; i < tokens.size(); ++i)
    tokens[i] = static_cast<std::uint32_t>(i);
  CheckPeriod(tokens, std::nullopt, "Limn: 300 distinct tokens");
  for (int i = 0; i < 140; ++i) {
    tokens.push_back(7);
    tokens.push_back(9);
  }
  CheckPeriod(tokens, 2, "Limn: then [7, 9] x 140");
  Tokens varied(600);
  for (std::size_t i = 0; i < varied.size(); ++i)
    varied[i] = static_cast<std::uint32_t>((i * 7919) % 1000);
  CheckPeriod(varied, std::nullopt, "Limn: (i * 7919) % 1000");
}

void CheckBounds() {
  const auto& guard = us::kLoopGuard;
  Check(guard.window == 256 && guard.max_period == 8 && guard.every == 16,
        "parameters are Limn's: 256, 8, 16");
  // Too short: window + max_period tokens are needed, even all equal.
  CheckPeriod(Tokens(263, 5), std::nullopt, "263 equal tokens");
  CheckPeriod(Tokens(264, 5), 1, "264 equal tokens");
  CheckPeriod({}, std::nullopt, "empty");
  // The repeating stretch must cover window + period tokens.
  for (const std::size_t period : {1U, 2U, 5U, 8U}) {
    const auto name = "period " + std::to_string(period);
    CheckPeriod(Cycle(300, period, 256 + period), period,
                name + ", just long enough");
    CheckPeriod(Cycle(300, period, 255 + period), std::nullopt,
                name + ", one token short");
  }
  // Periods above max_period never fire, however long.
  CheckPeriod(Cycle(10, 9, 5000), std::nullopt, "period 9");
  CheckPeriod(Cycle(10, 32, 5000), std::nullopt, "period 32");
  // The smallest period is reported (a period-2 cycle also repeats at 4, 6, 8).
  CheckPeriod(Cycle(10, 2, 1000), 2, "smallest period");
  // One differing token inside the window stops the match.
  auto broken = Cycle(10, 3, 1000);
  broken[broken.size() - 100] = 999999;
  CheckPeriod(broken, std::nullopt, "one token differs inside the window");
  // ... but not when it is older than window + period tokens.
  auto old = Cycle(10, 3, 1000);
  old[old.size() - 260] = 999999;
  CheckPeriod(old, 3, "a differing token before the window");
  // Parameters are honoured.
  const us::LoopGuardParameters wide{
      .window = 512, .max_period = 32, .every = 64};
  Check(us::LoopPeriod(Cycle(10, 9, 600), wide) == 9,
        "wide rule finds period 9");
  Check(!us::LoopPeriod(Cycle(10, 9, 500), wide), "wide rule needs 512 + 9");
  Check(!us::LoopPeriod(Tokens(400, 1), {.window = 0}), "window 0 never fires");
  Check(!us::LoopPeriod(Tokens(400, 1), {.max_period = 0}),
        "max_period 0 never fires");
}

void CheckCadence() {
  // A sequence that loops from its start: the guard is consulted only at
  // positive multiples of 16 generated tokens, from 264 tokens on.
  std::optional<std::size_t> first;
  for (std::size_t count = 1; count <= 400 && !first; ++count)
    if (us::LoopGuardFires(Tokens(count, 3)))
      first = count;
  Check(first == 272, "first fire on a loop from the start at " + Show(first) +
                          ", expected 272 (first multiple of 16 >= 264)");
  Check(!us::LoopGuardFires(Tokens(401, 3)), "401 tokens: not a check point");
  Check(us::LoopGuardFires(Tokens(400, 3)) == 1, "400 tokens: fires");
  Check(!us::LoopGuardFires({}), "no tokens");
  Check(!us::LoopGuardFires(Tokens(400, 3), {.every = 0}),
        "every 0 never fires");
  // A loop that starts at 1,000: the first check point whose window lies
  // inside the loop.
  const auto looping = Cycle(1000, 4, 2000);
  first.reset();
  for (std::size_t count = 1; count <= looping.size() && !first; ++count)
    if (us::LoopGuardFires(std::span(looping).first(count)))
      first = count;
  Check(first == 1264,
        "loop from 1,000 fires at " + Show(first) + ", expected 1264");
}

void CheckOption() {
  const std::string on = "on", off = "off";
  Check(us::ParseLoopGuardOption(&on), "on");
  Check(!us::ParseLoopGuardOption(&off), "off");
  Check(us::ParseLoopGuardOption(nullptr) == us::kLoopGuardDefault,
        "absent gives the default");
  for (const std::string bad : {"ON", "true", "1", "", "on "}) {
    try {
      (void)us::ParseLoopGuardOption(&bad);
      Check(false, "'" + bad + "' accepted");
    } catch (const std::invalid_argument& error) {
      Check(std::string_view(error.what()) ==
                "unlimited-svg: --svg-loop-guard must be on or off",
            "'" + bad + "' message: " + error.what());
    }
  }
}

std::string Quote(std::string_view text) {
  std::string out = "\"";
  for (const char c : text) {
    if (c == '"' || c == '\\')
      out += '\\';
    out += c;
  }
  return out + "\"";
}

bool Replay(const std::string& path) {
  try {
    std::ifstream in(path, std::ios::binary);
    if (!in)
      throw std::runtime_error("cannot open");
    const std::string text{std::istreambuf_iterator<char>(in),
                           std::istreambuf_iterator<char>()};
    const auto root = gufo::json::parse(text);
    const auto* ids = root.find("ids");
    if (ids == nullptr || !ids->is_array())
      throw std::runtime_error("no ids array");
    Tokens tokens;
    tokens.reserve(ids->size());
    for (const auto& id : ids->items())
      tokens.push_back(static_cast<std::uint32_t>(id.as_size()));
    const auto* eos_member = root.find("eos_token_id");
    const auto eos = eos_member ? eos_member->as_size() : std::size_t{1};
    const bool ended = !tokens.empty() && tokens.back() == eos;
    const auto generated = ended ? tokens.size() - 1 : tokens.size();
    std::optional<std::size_t> fired_at, period;
    for (std::size_t count = 1; count <= generated && !fired_at; ++count) {
      if (const auto found =
              us::LoopGuardFires(std::span(tokens).first(count))) {
        fired_at = count;
        period = found;
      }
    }
    std::cout << "{\"file\":" << Quote(path) << ",\"tokens\":" << generated
              << ",\"ends_with_eos\":" << (ended ? "true" : "false")
              << ",\"fires_at\":"
              << (fired_at ? std::to_string(*fired_at) : "null")
              << ",\"period\":" << (period ? std::to_string(*period) : "null");
    if (period) {
      std::cout << ",\"cycle\":[";
      for (std::size_t i = 0; i < *period; ++i)
        std::cout << (i ? "," : "") << tokens[*fired_at - *period + i];
      std::cout << "]";
    }
    std::cout << "}\n";
    return true;
  } catch (const std::exception& error) {
    std::cout << "{\"file\":" << Quote(path)
              << ",\"error\":" << Quote(error.what()) << "}\n";
    return false;
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc > 1 && std::string_view(argv[1]) == "--replay") {
    bool ok = true;
    for (int i = 2; i < argc; ++i)
      ok = Replay(argv[i]) && ok;
    return ok ? 0 : 1;
  }
  if (argc > 1) {
    std::cerr << "usage: unlimited_svg_generation_test [--replay FILE...]\n";
    return 2;
  }
  try {
    CheckLimn();
    CheckBounds();
    CheckCadence();
    CheckOption();
  } catch (const std::exception& error) {
    std::cerr << "FAIL unexpected exception: " << error.what() << "\n";
    return 1;
  }
  if (failures) {
    std::cerr << failures << " check(s) failed\n";
    return 1;
  }
  std::cout << "generation: all checks passed\n";
  return 0;
}
