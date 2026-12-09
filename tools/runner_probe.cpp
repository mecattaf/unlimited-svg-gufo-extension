// Development probe for the unlimited-svg runner (plan section 5.13).
// Adapted from mecattaf/hy-memory-gufo-extension's runner_probe.cpp and
// eval_probe.cpp by its author; MIT in this repository.
//
// Plain generation drives the production runner through the calls the host
// makes (PreparePrompt, SetPromptContext, Prefill, SelectNext, Advance).
// --dump-stages, --inject-embeds and --teacher-forced need observers or
// inputs the runner does not expose, so they drive VisionEncoder and
// TextDecoder directly with a private KV allocation, repeating the runner's
// arithmetic call for call (embed, overwrite image rows, forward, argmax).
// --prepare-only uses neither: no model, no GPU.
//
// Exit codes: 0 success, 2 usage, 1 failure (message on stderr). The probe
// reads no environment variables.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <gufo/ext/adapter.hpp>
#include <gufo/ext/json.hpp>
#include <gufo/ext/ledger.hpp>
#include <gufo/ext/sampling.hpp>
#include <gufo/ext/text.hpp>
#include <initializer_list>
#include <iostream>
#include <iterator>
#include <limits>
#include <memory>
#include <optional>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "unlimited_svg/bf16.hpp"
#include "unlimited_svg/detokenizer.hpp"
#include "unlimited_svg/generation.hpp"
#include "unlimited_svg/image.hpp"
#include "unlimited_svg/model_config.hpp"
#include "unlimited_svg/model_files.hpp"
#include "unlimited_svg/native_ops.hpp"
#include "unlimited_svg/prompt.hpp"
#include "unlimited_svg/runner.hpp"
#include "unlimited_svg/svg_canvas.hpp"
#include "unlimited_svg/tensor.hpp"
#include "unlimited_svg/text.hpp"
#include "unlimited_svg/vision.hpp"

namespace {
namespace fs = std::filesystem;
namespace e = gufo::ext;
namespace j = gufo::json;
namespace c = gufo::cache;
namespace s = gufo::sampling;
namespace u = unlimited_svg;
namespace n = unlimited_svg::native;
using Token = e::TextRunnerToken;
using Clock = std::chrono::steady_clock;

// The runner always passes a cancellation callable; so does the probe.
const std::function<bool()> kNeverCancelled = [] { return false; };

constexpr std::string_view kUsage =
    "usage: unlimited_svg_runner_probe --model DIR --out DIR [--image FILE]\n"
    "    [--context N=32768] [--max-tokens N=30000] [--temperature T=0]\n"
    "    [--seed S=0] [--dump-stages] [--inject-embeds FILE.npy]\n"
    "    [--teacher-forced TOKENS.json] [--ignore-eos] [--prepare-only]\n"
    "    [--svg-canvas source|model=model] [--svg-precision fp32|bf16=fp32]\n"
    "    [--svg-loop-guard on|off] [--vision-precision bf16|fp32]\n"
    "    [--vision-repeat N=0] [--vision-stage-times]\n"
    "Exactly one of --image and --inject-embeds; --prepare-only needs only\n"
    "--image and --out. The vision tower follows --svg-precision unless\n"
    "--vision-precision overrides it (direct modes with --image only: fp32\n"
    "rows are rounded to bf16 for a bf16 decoder, bf16 rows are widened for\n"
    "an fp32 one). --vision-repeat applies to the direct modes too.\n"
    "--vision-stage-times (not with --dump-stages) times the main encode\n"
    "stage by stage.\n";

struct UsageError final : std::invalid_argument {
  using std::invalid_argument::invalid_argument;
};

struct Options {
  fs::path model, out, image, inject, teacher;
  std::size_t context = u::kNativeContext;
  std::size_t max_tokens = 30000;
  double temperature = 0;
  std::int64_t seed = 0;
  bool dump = false, ignore_eos = false, prepare_only = false;
  // Plan 12 A2. The probe defaults to the model's canvas so that every parity
  // step reads raw text; with --svg-canvas the published reply is also
  // written to reply.txt.
  std::optional<std::string> svg_canvas;
  // Plan 10 N1, as the runner: fp32 unless --svg-precision bf16 (the
  // 0.1.0 parity tests T6-decoder, T7 and T8 need bf16).
  u::Precision precision = u::Precision::kFp32;
  // The vision tower's arithmetic in the direct modes: the runner's
  // (u::VisionPrecisionFor(precision)) unless --vision-precision overrides
  // it (plan 10 N3: d32 = fp32 decoder on the bf16 tower), and extra encodes
  // timed one by one before the main one (vision_repeat_ms in timing.json).
  std::optional<u::VisionPrecision> vision_precision;
  std::size_t vision_repeat = 0;
  bool vision_stage_times = false;
  u::VisionPrecision Vision() const {
    return vision_precision.value_or(u::VisionPrecisionFor(precision));
  }
  // Plan 10 N6: passed to the runner as given; absent, the runner's default.
  std::optional<std::string> loop_guard;
  bool UsesDirect() const {
    return dump || !inject.empty() || !teacher.empty();
  }
};

std::size_t ParseSize(std::string_view flag, const std::string& text) {
  if (text.empty() ||
      text.find_first_not_of("0123456789") != std::string::npos ||
      text.size() > 18)
    throw UsageError(std::string(flag) + " needs a non-negative integer");
  return static_cast<std::size_t>(std::stoull(text));
}

Options ParseOptions(int argc, char** argv) {
  Options options;
  bool seen_image = false, seen_inject = false;
  for (int i = 1; i < argc; ++i) {
    const std::string_view flag(argv[i]);
    if (flag == "--dump-stages") {
      options.dump = true;
      continue;
    }
    if (flag == "--ignore-eos") {
      options.ignore_eos = true;
      continue;
    }
    if (flag == "--prepare-only") {
      options.prepare_only = true;
      continue;
    }
    if (flag == "--vision-stage-times") {
      options.vision_stage_times = true;
      continue;
    }
    if (i + 1 >= argc)
      throw UsageError(std::string(flag) + " needs a value");
    const std::string value(argv[++i]);
    if (flag == "--model") {
      options.model = value;
    } else if (flag == "--out") {
      options.out = value;
    } else if (flag == "--image") {
      options.image = value;
      seen_image = true;
    } else if (flag == "--inject-embeds") {
      options.inject = value;
      seen_inject = true;
    } else if (flag == "--teacher-forced") {
      options.teacher = value;
    } else if (flag == "--svg-canvas") {
      (void)u::ParseCanvasMode(value);
      options.svg_canvas = value;
    } else if (flag == "--svg-precision") {
      try {
        options.precision = u::ParsePrecision(value);
      } catch (const std::invalid_argument& error) {
        throw UsageError(error.what());
      }
    } else if (flag == "--vision-precision") {
      if (value == "bf16")
        options.vision_precision = u::VisionPrecision::kBf16;
      else if (value == "fp32")
        options.vision_precision = u::VisionPrecision::kFloat32;
      else
        throw UsageError("--vision-precision must be bf16 or fp32");
    } else if (flag == "--vision-repeat") {
      options.vision_repeat = ParseSize(flag, value);
    } else if (flag == "--svg-loop-guard") {
      (void)u::ParseLoopGuardOption(&value);
      options.loop_guard = value;
    } else if (flag == "--context") {
      options.context = ParseSize(flag, value);
    } else if (flag == "--max-tokens") {
      options.max_tokens = ParseSize(flag, value);
    } else if (flag == "--seed") {
      options.seed = static_cast<std::int64_t>(ParseSize(flag, value));
    } else if (flag == "--temperature") {
      char* end = nullptr;
      options.temperature = std::strtod(value.c_str(), &end);
      if (value.empty() || end != value.c_str() + value.size() ||
          !std::isfinite(options.temperature) || options.temperature < 0)
        throw UsageError("--temperature needs a finite number >= 0");
    } else {
      throw UsageError("unknown argument " + std::string(flag));
    }
  }
  if (options.out.empty())
    throw UsageError("--out is required");
  if (options.prepare_only) {
    if (!seen_image)
      throw UsageError("--prepare-only needs --image");
    return options;
  }
  if (options.model.empty())
    throw UsageError("--model is required");
  if (seen_image == seen_inject)
    throw UsageError("give exactly one of --image and --inject-embeds");
  if (options.context < u::kPromptTokens + 1 ||
      options.context > u::kNativeContext)
    throw UsageError("--context must be between " +
                     std::to_string(u::kPromptTokens + 1) + " and " +
                     std::to_string(u::kNativeContext));
  if (!options.max_tokens)
    throw UsageError("--max-tokens must be at least 1");
  if (options.svg_canvas && options.UsesDirect())
    throw UsageError("--svg-canvas applies to plain generation only");
  if (options.vision_stage_times && options.dump)
    throw UsageError(
        "--vision-stage-times does not combine with --dump-stages");
  if ((options.vision_precision || options.vision_repeat ||
       options.vision_stage_times) &&
      (!options.UsesDirect() || !seen_image))
    throw UsageError(
        "--vision-precision and --vision-repeat need --image and a direct "
        "mode (--dump-stages or --teacher-forced)");
  if (options.loop_guard && options.UsesDirect())
    throw UsageError("--svg-loop-guard applies to plain generation only");
  return options;
}

double Seconds(Clock::time_point begin, Clock::time_point end) {
  return std::chrono::duration<double>(end - begin).count();
}
double Milliseconds(Clock::time_point begin, Clock::time_point end) {
  return std::chrono::duration<double, std::milli>(end - begin).count();
}
j::Value Count(std::size_t value) {
  return j::Value(static_cast<unsigned long long>(value));
}
// JSON has no infinities; a non-finite measurement is written as null.
j::Value Number(double value) {
  return std::isfinite(value) ? j::Value(value) : j::Value(nullptr);
}
std::size_t Product(std::size_t left, std::size_t right) {
  if (left && right > std::numeric_limits<std::size_t>::max() / left)
    throw std::overflow_error("unlimited-svg probe: size overflows");
  return left * right;
}

std::vector<std::uint8_t> ReadFile(const fs::path& path) {
  std::ifstream file(path, std::ios::binary);
  if (!file)
    throw std::runtime_error("cannot open " + path.string());
  std::vector<std::uint8_t> bytes((std::istreambuf_iterator<char>(file)),
                                  std::istreambuf_iterator<char>());
  if (file.bad())
    throw std::runtime_error("cannot read " + path.string());
  return bytes;
}
void WriteBytes(const fs::path& path, const void* data, std::size_t size) {
  std::ofstream file(path, std::ios::binary | std::ios::trunc);
  if (!file)
    throw std::runtime_error("cannot create " + path.string());
  file.write(static_cast<const char*>(data),
             static_cast<std::streamsize>(size));
  if (!file)
    throw std::runtime_error("cannot write " + path.string());
}
void WriteJson(const fs::path& path, const j::Value& value) {
  const auto text = value.dump() + "\n";
  WriteBytes(path, text.data(), text.size());
}

std::size_t DeviceUsed() {
  std::size_t free_bytes = 0, total_bytes = 0;
  n::Check(hipMemGetInfo(&free_bytes, &total_bytes), "read device memory");
  return total_bytes - free_bytes;
}

std::string Hex(std::span<const std::uint8_t> bytes) {
  static constexpr char kDigits[] = "0123456789abcdef";
  std::string text;
  for (const auto byte : bytes) {
    text.push_back(kDigits[byte >> 4]);
    text.push_back(kDigits[byte & 15]);
  }
  return text;
}

j::Value ContentBox(const u::PreparedImage& image) {
  auto box = j::Value::object();
  box["image_side"] = Count(u::kImageSide);
  box["source_width"] = Count(image.source_width);
  box["source_height"] = Count(image.source_height);
  box["content_x"] = Count(image.content_x);
  box["content_y"] = Count(image.content_y);
  box["content_width"] = Count(image.content_width);
  box["content_height"] = Count(image.content_height);
  // The model draws in a 1024-unit viewBox over the padded square (README).
  auto svg = j::Value::array();
  for (const auto value : {image.content_x, image.content_y,
                           image.content_width, image.content_height})
    svg.push_back(j::Value(value / 2.0));
  box["svg_box"] = std::move(svg);
  box["preprocessing"] = std::string(u::kPreprocessingVersion);
  box["pixel_sha256"] = Hex(u::PixelDigest(image));
  return box;
}

u::PreparedImage Prepare(const fs::path& path) {
  const auto bytes = ReadFile(path);
  auto prepared = u::PrepareImage(bytes);
  if (prepared.pixels.size() != u::kImageSide * u::kImageSide * 3)
    throw std::runtime_error("prepared image has the wrong size");
  return prepared;
}

// Reads a version 1.0 .npy holding little-endian float32 in C order with
// exactly `shape`. Anything else is rejected.
std::vector<float> ReadNpyFloat32(const fs::path& path,
                                  std::span<const std::size_t> shape) {
  static_assert(std::endian::native == std::endian::little);
  const auto bytes = ReadFile(path);
  constexpr std::array<std::uint8_t, 6> kMagic{0x93, 'N', 'U', 'M', 'P', 'Y'};
  if (bytes.size() < 10 ||
      !std::equal(kMagic.begin(), kMagic.end(), bytes.begin()))
    throw std::runtime_error(path.string() + " is not a .npy file");
  if (bytes[6] != 1 || bytes[7] != 0)
    throw std::runtime_error(path.string() + ": only .npy version 1.0");
  const std::size_t header_size = bytes[8] | (std::size_t{bytes[9]} << 8);
  if (bytes.size() < 10 + header_size)
    throw std::runtime_error(path.string() + ": truncated .npy header");
  const std::string header(bytes.begin() + 10,
                           bytes.begin() + 10 + header_size);
  const auto value_of = [&](std::string_view key) {
    const auto at = header.find(key);
    if (at == std::string::npos ||
        header.find(key, at + 1) != std::string::npos)
      throw std::runtime_error(path.string() + ": .npy header lacks " +
                               std::string(key));
    auto begin = at + key.size();
    while (begin < header.size() && header[begin] == ' ')
      ++begin;
    return begin;
  };
  const auto descr = value_of("'descr':");
  if (header.compare(descr, 6, "'<f4',") != 0)
    throw std::runtime_error(path.string() + ": .npy dtype is not '<f4'");
  const auto order = value_of("'fortran_order':");
  if (header.compare(order, 6, "False,") != 0)
    throw std::runtime_error(path.string() + ": .npy is not in C order");
  auto at = value_of("'shape':");
  if (at >= header.size() || header[at] != '(')
    throw std::runtime_error(path.string() + ": malformed .npy shape");
  const auto close = header.find(')', at);
  if (close == std::string::npos)
    throw std::runtime_error(path.string() + ": malformed .npy shape");
  std::vector<std::size_t> found;
  std::string digits;
  for (auto i = at + 1; i <= close; ++i) {
    const char ch = header[i];
    if (ch >= '0' && ch <= '9') {
      digits.push_back(ch);
    } else if (ch == ',' || ch == ')') {
      if (!digits.empty()) {
        if (digits.size() > 12)
          throw std::runtime_error(path.string() + ": .npy shape too large");
        found.push_back(static_cast<std::size_t>(std::stoull(digits)));
        digits.clear();
      }
    } else if (ch != ' ') {
      throw std::runtime_error(path.string() + ": malformed .npy shape");
    }
  }
  if (!std::equal(found.begin(), found.end(), shape.begin(), shape.end()))
    throw std::runtime_error(path.string() +
                             ": .npy shape differs from the expected shape");
  std::size_t count = 1;
  for (const auto dimension : shape)
    count = Product(count, dimension);
  const auto payload = Product(count, sizeof(float));
  if (bytes.size() != 10 + header_size + payload)
    throw std::runtime_error(path.string() + ": .npy payload size mismatch");
  std::vector<float> values(count);
  std::memcpy(values.data(), bytes.data() + 10 + header_size, payload);
  return values;
}

// Reference ids: the bench's token_ids.json ({"ids": [...]}) or a plain array.
std::vector<Token> ReadTokenIds(const fs::path& path) {
  const auto value = u::ReadJson(path);
  const auto* ids = value.is_array() ? &value : value.find("ids");
  if (!ids || !ids->is_array() || ids->items().empty())
    throw std::runtime_error(path.string() + ": no ids array");
  std::vector<Token> result;
  result.reserve(ids->items().size());
  for (const auto& entry : ids->items()) {
    const auto id = entry.as_size(std::numeric_limits<std::size_t>::max());
    if (!entry.is_number() || id >= u::kVocabulary ||
        entry.as_double() != static_cast<double>(id))
      throw std::runtime_error(path.string() + ": invalid token id");
    result.push_back(static_cast<Token>(id));
  }
  return result;
}

std::string_view DtypeName(u::StageDtype dtype) {
  switch (dtype) {
    case u::StageDtype::kBf16:
      return "bf16";
    case u::StageDtype::kFloat32:
      return "float32";
    case u::StageDtype::kUint32:
      return "uint32";
    case u::StageDtype::kUint8:
      return "uint8";
  }
  throw std::logic_error("unknown stage dtype");
}
std::size_t DtypeBytes(u::StageDtype dtype) {
  switch (dtype) {
    case u::StageDtype::kBf16:
      return 2;
    case u::StageDtype::kFloat32:
    case u::StageDtype::kUint32:
      return 4;
    case u::StageDtype::kUint8:
      return 1;
  }
  throw std::logic_error("unknown stage dtype");
}

// Writes each observed stage once to <out>/stages/<name>.bin (raw
// little-endian) and lists it in <out>/stages/index.json.
class StageWriter {
public:
  StageWriter(fs::path directory, hipStream_t stream)
      : directory_(std::move(directory)), stream_(stream) {
    fs::create_directories(directory_);
  }
  void Write(std::string_view name, const void* values, std::size_t rows,
             std::size_t width, u::StageDtype dtype) {
    const std::string stage(name);
    if (stage.empty() ||
        stage.find_first_not_of("abcdefghijklmnopqrstuvwxyz"
                                "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-") !=
            std::string::npos ||
        stage.front() == '.')
      throw std::runtime_error("unexpected stage name " + stage);
    if (!written_.insert(stage).second)
      return;  // the first observation of a name is the one kept
    const auto bytes = Product(Product(rows, width), DtypeBytes(dtype));
    std::vector<std::byte> host(bytes);
    if (bytes) {
      n::Check(hipMemcpyAsync(host.data(), values, bytes, hipMemcpyDeviceToHost,
                              stream_),
               "read observed stage");
      n::Check(hipStreamSynchronize(stream_), "finish observed stage read");
    }
    const auto file = stage + ".bin";
    WriteBytes(directory_ / file, host.data(), host.size());
    auto item = j::Value::object();
    item["name"] = stage;
    item["dtype"] = std::string(DtypeName(dtype));
    item["rows"] = Count(rows);
    item["width"] = Count(width);
    item["file"] = file;
    index_.push_back(std::move(item));
    Save();
  }
  bool Has(std::string_view name) const {
    return written_.contains(std::string(name));
  }
  u::StageObserver Observer() {
    return [this](std::string_view name, const void* values, std::size_t rows,
                  std::size_t width, u::StageDtype dtype) {
      Write(name, values, rows, width, dtype);
    };
  }

private:
  void Save() const {
    auto index = j::Value::object();
    index["stages"] = index_;
    WriteJson(directory_ / "index.json", index);
  }
  fs::path directory_;
  hipStream_t stream_;
  std::set<std::string> written_;
  j::Value index_ = j::Value::array();
};

class Stream {
public:
  Stream() {
    n::Check(hipStreamCreateWithFlags(&stream_, hipStreamNonBlocking),
             "create probe stream");
  }
  ~Stream() {
    if (stream_) {
      (void)hipStreamSynchronize(stream_);
      (void)hipStreamDestroy(stream_);
    }
  }
  Stream(const Stream&) = delete;
  Stream& operator=(const Stream&) = delete;
  hipStream_t get() const { return stream_; }

private:
  hipStream_t stream_ = nullptr;
};

struct Guard final : c::MutationGuard {
  void BeforeOverwrite(c::ComponentId, c::Rows, c::Rows) override {}
  void BeforeRelease(c::ComponentId, c::Rows, c::Rows) noexcept override {}
};

// Timing and memory of one generation, written to timing.json.
struct Timing {
  Clock::time_point request_start;
  std::optional<Clock::time_point> first, last;
  double load_seconds = 0;
  std::optional<double> prepare_ms, vision_ms, prefill_ms;
  std::vector<double> vision_repeat_ms;
  // (stage, ms since the start of the main encode), when the encode
  // synchronises at each stage for an observer that only takes the time.
  j::Value vision_stage_ms = j::Value::array();
  std::size_t tokens = 0;
  std::size_t device_after_load = 0, device_peak = 0;
  j::Value trace = j::Value::array();

  void Sample() { device_peak = std::max(device_peak, DeviceUsed()); }
  void OnToken(Clock::time_point now) {
    ++tokens;
    if (!first)
      first = now;
    last = now;
    if (tokens == 1 || tokens % 500 == 0) {
      auto point = j::Value::array();
      point.push_back(Count(tokens));
      point.push_back(Number(Seconds(request_start, now)));
      trace.push_back(std::move(point));
      Sample();
    }
  }
  j::Value Json() const {
    auto value = j::Value::object();
    value["load_seconds"] = Number(load_seconds);
    const auto optional = [](const std::optional<double>& ms) {
      return ms ? Number(*ms) : j::Value(nullptr);
    };
    value["prepare_ms"] = optional(prepare_ms);
    value["vision_ms"] = optional(vision_ms);
    auto repeats = j::Value::array();
    for (const auto ms : vision_repeat_ms)
      repeats.push_back(Number(ms));
    value["vision_repeat_ms"] = std::move(repeats);
    value["vision_stage_ms"] = vision_stage_ms;
    value["prefill_ms"] = optional(prefill_ms);
    value["ttft_ms"] =
        first ? Number(Milliseconds(request_start, *first)) : j::Value(nullptr);
    value["tokens"] = Count(tokens);
    value["decode_tokens_per_second"] =
        tokens > 1 && *last > *first
            ? Number(static_cast<double>(tokens - 1) / Seconds(*first, *last))
            : j::Value(nullptr);
    value["rate_trace_tokens_seconds"] = trace;
    value["device_bytes_after_load"] = Count(device_after_load);
    value["device_bytes_peak"] = Count(device_peak);
    return value;
  }
};

j::Value TokenIdsJson(const std::vector<Token>& ids) {
  auto value = j::Value::object();
  value["prompt_tokens"] = Count(u::kPromptTokens);
  value["eos_token_id"] = Count(u::kEosToken);
  value["ends_with_eos"] = !ids.empty() && ids.back() == u::kEosToken;
  auto list = j::Value::array();
  for (const auto id : ids)
    list.push_back(Count(id));
  value["ids"] = std::move(list);
  return value;
}

// token_ids.json and raw.txt. raw.txt holds the decoded bytes of the
// generated ids without a final EOS, as the served text.
void WriteGeneration(
    const fs::path& out, const std::vector<Token>& ids,
    const std::function<std::string(std::span<const Token>)>& decode) {
  WriteJson(out / "token_ids.json", TokenIdsJson(ids));
  auto text_ids = std::span<const Token>(ids);
  if (!text_ids.empty() && text_ids.back() == u::kEosToken)
    text_ids = text_ids.first(text_ids.size() - 1);
  const auto text = decode(text_ids);
  WriteBytes(out / "raw.txt", text.data(), text.size());
}

s::SamplingConfig Sampling(const Options& options) {
  s::SamplingConfig sampling;
  sampling.temperature = static_cast<float>(options.temperature);
  sampling.seed = options.seed;
  return sampling;
}

j::Value ClaimJson(const e::TextRunnerResourceClaim& claim) {
  const auto optional = [](const std::optional<std::size_t>& bytes) {
    return bytes ? Count(*bytes) : j::Value(nullptr);
  };
  auto value = j::Value::object();
  value["resident_weights_bytes"] = optional(claim.resident_weights_bytes);
  value["state_capacity_bytes"] = optional(claim.state_capacity_bytes);
  value["per_request_state_bytes"] = optional(claim.per_request_state_bytes);
  value["temporary_scratch_bytes"] = optional(claim.temporary_scratch_bytes);
  value["demand_mapped_state_bytes"] =
      optional(claim.demand_mapped_state_bytes);
  value["prompt_state_bytes_per_token"] =
      optional(claim.prompt_state_bytes_per_token);
  return value;
}

// Plain generation through the production runner.
void RunRunner(const Options& options) {
  Timing timing;
  const auto load_begin = Clock::now();
  e::TextRunnerOptions runner_options;
  runner_options.model_path = options.model.string();
  runner_options.max_context = static_cast<std::uint32_t>(options.context);
  runner_options.session_count = 1;
  runner_options.speculative.backend = e::TextSpeculativeBackend::kDisabled;
  runner_options.provider_options["--svg-canvas"] =
      options.svg_canvas.value_or("model");
  runner_options.provider_options["--svg-precision"] =
      std::string(u::PrecisionName(options.precision));
  if (options.loop_guard)
    runner_options.provider_options["--svg-loop-guard"] = *options.loop_guard;
  std::string error;
  const auto runner = u::CreateRunner(runner_options, &error);
  if (!runner)
    throw std::runtime_error(error.empty() ? "runner creation failed" : error);
  timing.load_seconds = Seconds(load_begin, Clock::now());
  timing.device_after_load = timing.device_peak = DeviceUsed();
  const auto claim = runner->ResourceClaim();
  const auto claim_json = ClaimJson(claim);
  std::cerr << "resource claim: " << claim_json.dump() << '\n';

  const auto image_bytes = std::make_shared<const std::vector<std::uint8_t>>(
      ReadFile(options.image));
  e::ChatMessage message(e::ChatRole::kUser, "");
  e::ChatMessage::ImagePart part;
  part.offset = 0;
  part.bytes = image_bytes;
  message.images.push_back(std::move(part));
  const e::ChatRequest request(std::vector<e::ChatMessage>{message});

  timing.request_start = Clock::now();
  auto prepared = runner->PreparePrompt(request);
  if (!prepared)
    throw std::runtime_error("runner refused the prompt");
  const auto prepared_at = Clock::now();
  timing.prepare_ms = Milliseconds(timing.request_start, prepared_at);

  // Each run owns its ledger, adapter, slot and state, as one host session.
  const std::size_t gib = std::size_t{1} << 30U;
  c::ResourceLedger ledger({8 * gib, 8 * gib, gib, 8 * gib});
  auto resources = runner->CreateComponentCacheResources(ledger, 0);
  Guard guard;
  auto slot = resources->adapter->CreateSlot(guard);
  auto state = runner->BindComponentState(*resources->adapter, *slot);
  state->SetStopAtEos(!options.ignore_eos);
  runner->SetPromptContext(*state, prepared->context);
  state->SetPrefillPromptEnd(prepared->tokens.size());
  const auto prefill_begin = Clock::now();
  const auto step = runner->Prefill(
      *state, prepared->tokens, 0, runner->Descriptor().scheduling.pass_tokens);
  if (step.consumed_tokens != prepared->tokens.size() || !step.decode_ready)
    throw std::runtime_error("prefill did not complete");
  state->SetPrefillPromptEnd(0);
  timing.prefill_ms = Milliseconds(prefill_begin, Clock::now());
  timing.Sample();

  s::SamplerState sampler(Sampling(options), prepared->tokens);
  std::vector<Token> ids;
  std::string reply;
  // The runner reports a loop-guard stop as a plain stop; the probe tells it
  // from EOS with the same decision over the same tokens, and writes no EOS.
  const bool loop_guard = u::ParseLoopGuardOption(
      options.loop_guard ? &*options.loop_guard : nullptr);
  bool loop_guard_stop = false;
  while (ids.size() < options.max_tokens) {
    const auto selection = runner->SelectNext(*state, sampler);
    if (selection.stop && loop_guard && u::LoopGuardFires(ids)) {
      loop_guard_stop = true;
      break;
    }
    timing.OnToken(Clock::now());
    ids.push_back(selection.token);
    reply += selection.piece;
    if (selection.stop)
      break;
    sampler.Accept(selection.token);
    if (ids.size() >= options.max_tokens ||
        runner->CheckpointPosition(*state) >= options.context)
      break;
    runner->Advance(*state, selection.token);
  }
  timing.Sample();
  WriteGeneration(options.out, ids, [&](std::span<const Token> tokens) {
    return runner->Decode(tokens);
  });
  if (options.svg_canvas) {
    // The text the host publishes: the selections' pieces, then the held
    // bytes (TextModelRunner::HeldText) at the end of generation.
    reply += runner->HeldText(*state, std::nullopt);
    WriteBytes(options.out / "reply.txt", reply.data(), reply.size());
  }
  auto report = timing.Json();
  report["mode"] = "runner";
  report["loop_guard"] = loop_guard;
  report["loop_guard_stop"] = loop_guard_stop;
  report["prefill_includes_vision"] = true;
  report["context"] = Count(options.context);
  report["precision"] = std::string(u::PrecisionName(options.precision));
  report["resource_claim"] = claim_json;
  WriteJson(options.out / "timing.json", report);
  WriteJson(options.out / "content_box.json",
            ContentBox(Prepare(options.image)));
}

u::DecoderConfig DecoderSettings(u::Precision precision) {
  u::DecoderConfig config;
  config.precision = precision;
  return config;
}

// VisionEncoder and TextDecoder driven directly: stage dumps, injected
// embeddings and teacher forcing.
class Direct {
public:
  Direct(const Options& options, std::size_t capacity)
      : files_(options.model),
        detokenizer_((ValidateFiles(files_), options.model / "tokenizer.json")),
        text_(files_.Lookup(), blas_, DecoderSettings(options.precision)),
        capacity_(capacity) {
    if (!options.image.empty())
      vision_ = std::make_unique<u::VisionEncoder>(files_.Lookup(), blas_,
                                                   options.Vision());
    const auto& config = text_.config();
    text_.Reserve(u::kPromptTokens, capacity_);
    const auto kv_bytes =
        Product(Product(capacity_ + 8, Product(config.heads, config.head_dim)),
                u::ActivationBytes(config.precision));
    keys_.reserve(config.layers);
    values_.reserve(config.layers);
    for (std::size_t i = 0; i < config.layers; ++i) {
      keys_.emplace_back(kv_bytes);
      values_.emplace_back(kv_bytes);
      layers_.push_back({keys_.back().data(), values_.back().data()});
    }
    tokens_.Resize(u::kPromptTokens * sizeof(Token));
    argmax_.Resize(sizeof(Token));
    host_logits_.resize(config.vocabulary);
  }
  const u::DecoderConfig& config() const { return text_.config(); }
  const u::Detokenizer& detokenizer() const { return detokenizer_; }
  hipStream_t stream() const { return stream_.get(); }
  u::KvView Kv() const { return {layers_, capacity_ + 8}; }
  std::size_t capacity() const { return capacity_; }
  j::Value Sizes() const {
    auto value = j::Value::object();
    value["decoder_resident_bytes"] = Count(text_.ResidentBytes());
    value["decoder_scratch_bytes"] = Count(text_.ScratchBytes());
    value["vision_resident_bytes"] =
        vision_ ? Count(vision_->ResidentBytes()) : j::Value(nullptr);
    value["vision_scratch_bytes"] =
        vision_ ? Count(vision_->ScratchBytes()) : j::Value(nullptr);
    value["vision_precision"] =
        !vision_ ? j::Value(nullptr)
        : vision_->precision() == u::VisionPrecision::kFloat32
            ? j::Value("fp32")
            : j::Value("bf16");
    value["kv_capacity_rows"] = Count(capacity_ + 8);
    return value;
  }

  // Embeddings of the fixed prompt with the image rows overwritten, as the
  // runner's Prefill builds them.
  void* ImageEmbeddings(const u::PreparedImage& image,
                        const u::StageObserver& observer, Timing& timing,
                        std::size_t repeat = 0, bool stage_times = false) {
    if (!vision_)
      throw std::logic_error("probe has no vision encoder");
    for (std::size_t r = 0; r < repeat; ++r) {
      const auto start = Clock::now();
      (void)vision_->Encode(image, stream(), kNeverCancelled);
      n::Check(hipStreamSynchronize(stream()), "finish vision");
      timing.vision_repeat_ms.push_back(Milliseconds(start, Clock::now()));
      timing.Sample();
    }
    const auto begin = Clock::now();
    u::StageObserver timer;
    if (stage_times && !observer)
      timer = [&](std::string_view stage, const void*, std::size_t, std::size_t,
                  u::StageDtype) {
        auto point = j::Value::array();
        point.push_back(j::Value(std::string(stage)));
        point.push_back(Number(Milliseconds(begin, Clock::now())));
        timing.vision_stage_ms.push_back(std::move(point));
      };
    auto rows = vision_->Encode(image, stream(), kNeverCancelled,
                                observer ? observer : timer);
    n::Check(hipStreamSynchronize(stream()), "finish vision");
    timing.vision_ms = Milliseconds(begin, Clock::now());
    timing.Sample();
    if (!rows.rows || rows.count != u::kImageRows ||
        rows.width != config().hidden)
      throw std::runtime_error("vision output shape differs from the prompt");
    if (rows.dtype != u::StageDtype::kFloat32 &&
        rows.dtype != u::StageDtype::kBf16)
      throw std::runtime_error("vision rows have an unexpected dtype");
    const auto count = u::kImageRows * config().hidden;
    const bool fp32_decoder = config().precision == u::Precision::kFp32;
    const bool fp32_rows = rows.dtype == u::StageDtype::kFloat32;
    if (fp32_rows && !fp32_decoder) {
      // v32: FP32 rows for a bf16 decoder, rounded once (RNE), as the
      // reference's v32 variant does.
      rounded_.Resize(count * sizeof(std::uint16_t));
      n::FloatToBf16(static_cast<const float*>(rows.rows), rounded_.data(),
                     count, stream());
      rows.rows = rounded_.data();
      rows.dtype = u::StageDtype::kBf16;
    }
    const auto prompt = u::FixedPromptTokens();
    if (prompt.size() != u::kPromptTokens)
      throw std::runtime_error("fixed prompt has the wrong size");
    UploadTokens(prompt);
    auto* embeddings = text_.Embed(static_cast<const Token*>(tokens_.data()),
                                   prompt.size(), stream());
    const auto row_bytes =
        config().hidden * u::ActivationBytes(config().precision);
    if (fp32_decoder && !fp32_rows)
      // d32 (plan 10 N3): the bf16 rows widened exactly into FP32 embeddings.
      n::Bf16ToFloat(rows.rows,
                     static_cast<float*>(embeddings) +
                         u::kImageSpanBegin * config().hidden,
                     count, stream());
    else
      // As the runner: rows already in the embeddings' element type.
      n::Check(hipMemcpyAsync(static_cast<std::byte*>(embeddings) +
                                  u::kImageSpanBegin * row_bytes,
                              rows.rows, u::kImageRows * row_bytes,
                              hipMemcpyDeviceToDevice, stream()),
               "insert image rows");
    n::Check(hipStreamSynchronize(stream()), "finish prompt embeddings");
    return embeddings;
  }
  // The reference's input_embeds (float32): as they are in fp32 precision,
  // rounded to bf16 on the host in bf16 precision.
  const void* InjectedEmbeddings(const fs::path& path) {
    const std::array<std::size_t, 3> shape{1, u::kPromptTokens,
                                           config().hidden};
    const auto values = ReadNpyFloat32(path, shape);
    if (config().precision == u::Precision::kFp32) {
      injected_.Upload(std::as_bytes(std::span(values)));
      return injected_.data();
    }
    std::vector<std::uint16_t> bits(values.size());
    std::transform(values.begin(), values.end(), bits.begin(),
                   [](float value) { return u::RoundToBf16(value); });
    injected_.Upload(std::as_bytes(std::span(bits)));
    return injected_.data();
  }
  // Prefill of the 1060 rows; returns the last row's logits (device).
  const float* Prefill(const void* embeddings, const u::StageObserver& observer,
                       Timing& timing) {
    const auto begin = Clock::now();
    const auto output =
        text_.Forward(embeddings, u::kPromptTokens, 0, Kv(), false, stream(),
                      kNeverCancelled, observer);
    n::Check(hipStreamSynchronize(stream()), "finish prefill");
    timing.prefill_ms = Milliseconds(begin, Clock::now());
    if (output.logit_rows != 1 || !output.logits)
      throw std::runtime_error("prefill returned no last-row logits");
    return output.logits;
  }
  // One decode step at `position`; returns its logits (device).
  const float* Advance(Token token, std::size_t position) {
    if (position >= capacity_ || token >= config().vocabulary)
      throw std::invalid_argument("decode exceeds the context or vocabulary");
    UploadTokens(std::span(&token, 1));
    const auto* embeddings =
        text_.Embed(static_cast<const Token*>(tokens_.data()), 1, stream());
    const auto output = text_.Forward(embeddings, 1, position, Kv(), false,
                                      stream(), kNeverCancelled);
    n::Check(hipStreamSynchronize(stream()), "finish decode");
    return output.logits;
  }
  // The runner's selection rule: device argmax when the sampler allows an
  // unmodified argmax, otherwise the host sampler over all logits.
  Token Select(const float* logits, s::SamplerState& sampler) {
    if (!sampler.config().logprobs &&
        sampler.config().can_use_unmodified_argmax()) {
      const auto token = Argmax(logits);
      if (token < config().vocabulary && sampler.CanSelectArgmax(token))
        return token;
    }
    return sampler.Sample(HostLogits(logits));
  }
  Token Argmax(const float* logits) {
    n::Argmax(logits, static_cast<Token*>(argmax_.data()), 1,
              config().vocabulary, stream());
    Token token = 0;
    n::Check(hipMemcpyAsync(&token, argmax_.data(), sizeof(token),
                            hipMemcpyDeviceToHost, stream()),
             "read argmax");
    n::Check(hipStreamSynchronize(stream()), "finish argmax");
    return token;
  }
  std::span<const float> HostLogits(const float* logits) {
    n::Check(hipMemcpyAsync(host_logits_.data(), logits,
                            host_logits_.size() * sizeof(float),
                            hipMemcpyDeviceToHost, stream()),
             "read logits");
    n::Check(hipStreamSynchronize(stream()), "finish logit read");
    return host_logits_;
  }

private:
  static bool ValidateFiles(const u::ModelFiles& files) {
    u::ValidateConfig(files.config());
    return true;
  }
  void UploadTokens(std::span<const Token> tokens) {
    tokens_.Resize(tokens.size_bytes());
    n::Check(hipMemcpyAsync(tokens_.data(), tokens.data(), tokens.size_bytes(),
                            hipMemcpyHostToDevice, stream()),
             "upload tokens");
    // The host span may end with the caller's scope.
    n::Check(hipStreamSynchronize(stream()), "finish token upload");
  }

  u::ModelFiles files_;
  u::Detokenizer detokenizer_;
  Stream stream_;
  n::Blas blas_;
  std::unique_ptr<u::VisionEncoder> vision_;
  u::TextDecoder text_;
  std::size_t capacity_;
  std::vector<n::DeviceBuffer> keys_, values_;
  std::vector<u::LayerKv> layers_;
  n::DeviceBuffer tokens_, argmax_, injected_, rounded_;
  std::vector<float> host_logits_;
};

void RunDirect(const Options& options) {
  Timing timing;
  std::vector<Token> reference;
  if (!options.teacher.empty())
    reference = ReadTokenIds(options.teacher);
  const auto steps = reference.empty()
                         ? options.max_tokens
                         : std::min(reference.size(), options.max_tokens);
  const auto capacity = std::min(options.context, u::kPromptTokens + steps);
  std::optional<u::PreparedImage> image;
  const auto load_begin = Clock::now();
  Direct direct(options, capacity);
  timing.load_seconds = Seconds(load_begin, Clock::now());
  timing.device_after_load = timing.device_peak = DeviceUsed();
  std::cerr << "probe sizes: " << direct.Sizes().dump() << '\n';

  std::unique_ptr<StageWriter> writer;
  u::StageObserver observer;
  if (options.dump) {
    writer =
        std::make_unique<StageWriter>(options.out / "stages", direct.stream());
    observer = writer->Observer();
  }
  timing.request_start = Clock::now();
  const void* embeddings = nullptr;
  if (!options.inject.empty()) {
    embeddings = direct.InjectedEmbeddings(options.inject);
    timing.prepare_ms = Milliseconds(timing.request_start, Clock::now());
  } else {
    image = Prepare(options.image);
    timing.prepare_ms = Milliseconds(timing.request_start, Clock::now());
    embeddings =
        direct.ImageEmbeddings(*image, observer, timing, options.vision_repeat,
                               options.vision_stage_times);
  }
  const auto hidden = direct.config().hidden;
  const auto vocabulary = direct.config().vocabulary;
  if (writer)
    writer->Write("input_embeds", embeddings, u::kPromptTokens, hidden,
                  direct.config().precision == u::Precision::kFp32
                      ? u::StageDtype::kFloat32
                      : u::StageDtype::kBf16);
  const float* logits = direct.Prefill(embeddings, observer, timing);
  timing.Sample();
  std::size_t position = u::kPromptTokens;

  auto report = j::Value::object();
  if (!reference.empty()) {
    // Teacher forcing: our argmax at every step, then the reference's token.
    std::vector<Token> predicted;
    std::size_t agree = 0;
    std::optional<std::size_t> first_disagreement;
    auto disagreements = j::Value::array();
    for (std::size_t step = 0; step < steps; ++step) {
      if (writer && step && step < 8)
        writer->Write("logits_step" + std::to_string(step), logits, 1,
                      vocabulary, u::StageDtype::kFloat32);
      const auto ours = direct.Argmax(logits);
      timing.OnToken(Clock::now());
      predicted.push_back(ours);
      const auto expected = reference[step];
      if (ours == expected) {
        ++agree;
      } else {
        if (!first_disagreement)
          first_disagreement = step;
        if (disagreements.size() < 50) {
          const auto row = direct.HostLogits(logits);
          auto item = j::Value::object();
          item["step"] = Count(step);
          item["position"] = Count(position);
          item["reference_id"] = Count(expected);
          item["ours_id"] = Count(ours);
          item["reference_logit"] = Number(row[expected]);
          item["ours_logit"] =
              ours < row.size() ? Number(row[ours]) : j::Value(nullptr);
          disagreements.push_back(std::move(item));
        }
      }
      if (step + 1 == steps || position >= direct.capacity())
        break;
      logits = direct.Advance(expected, position++);
    }
    auto forced = j::Value::object();
    forced["reference"] = options.teacher.string();
    forced["reference_ids"] = Count(reference.size());
    forced["positions"] = Count(predicted.size());
    forced["agree"] = Count(agree);
    forced["agreement"] = predicted.empty()
                              ? j::Value(nullptr)
                              : Number(static_cast<double>(agree) /
                                       static_cast<double>(predicted.size()));
    forced["first_disagreement"] =
        first_disagreement ? Count(*first_disagreement) : j::Value(nullptr);
    forced["first_token"] =
        predicted.empty() ? j::Value(nullptr) : Count(predicted.front());
    forced["disagreements"] = std::move(disagreements);
    auto list = j::Value::array();
    for (const auto id : predicted)
      list.push_back(Count(id));
    forced["predicted_ids"] = std::move(list);
    WriteJson(options.out / "teacher_forced.json", forced);
    report["mode"] = "direct-teacher-forced";
  } else {
    // Free generation with the runner's selection rule.
    const auto prompt = u::FixedPromptTokens();
    s::SamplerState sampler(Sampling(options), prompt);
    std::vector<Token> ids;
    while (ids.size() < steps) {
      if (writer && !ids.empty() && ids.size() < 8)
        writer->Write("logits_step" + std::to_string(ids.size()), logits, 1,
                      vocabulary, u::StageDtype::kFloat32);
      const auto token = direct.Select(logits, sampler);
      timing.OnToken(Clock::now());
      ids.push_back(token);
      if (token == u::kEosToken && !options.ignore_eos)
        break;
      sampler.Accept(token);
      if (ids.size() >= steps || position >= direct.capacity())
        break;
      logits = direct.Advance(token, position++);
    }
    WriteGeneration(options.out, ids, [&](std::span<const Token> tokens) {
      return direct.detokenizer().Decode(tokens);
    });
    report["mode"] = options.inject.empty() ? "direct" : "direct-injected";
  }
  timing.Sample();
  auto measured = timing.Json();
  for (const auto& [key, value] : measured.members())
    report[key] = value;
  report["prefill_includes_vision"] = false;
  report["context"] = Count(options.context);
  report["precision"] = std::string(u::PrecisionName(options.precision));
  report["sizes"] = direct.Sizes();
  WriteJson(options.out / "timing.json", report);
  if (image)
    WriteJson(options.out / "content_box.json", ContentBox(*image));
}

void RunPrepareOnly(const Options& options) {
  const auto image = Prepare(options.image);
  WriteBytes(options.out / "prepared.rgb", image.pixels.data(),
             image.pixels.size());
  WriteJson(options.out / "content_box.json", ContentBox(image));
}
}  // namespace

int main(int argc, char** argv) {
  Options options;
  try {
    options = ParseOptions(argc, argv);
  } catch (const UsageError& error) {
    std::cerr << "unlimited_svg_runner_probe: " << error.what() << '\n'
              << kUsage;
    return 2;
  } catch (const std::exception& error) {
    std::cerr << "unlimited_svg_runner_probe: " << error.what() << '\n'
              << kUsage;
    return 2;
  }
  try {
    fs::create_directories(options.out);
    if (options.prepare_only)
      RunPrepareOnly(options);
    else if (options.UsesDirect())
      RunDirect(options);
    else
      RunRunner(options);
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "unlimited_svg_runner_probe: " << error.what() << '\n';
    return 1;
  }
}
