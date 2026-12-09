// Adapted from mecattaf/hy-memory-gufo-extension by its author (MIT in this
// repository),
// tests/model_contract_test.cpp: the loader checks are kept, the configuration
// cases are written for Unlimited-SVG.
//
//   unlimited_svg_model_contract_test <fixtures>/config.json
//
// Needs no model directory and no GPU. Returns 0 on success, 1 on failure.
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "unlimited_svg/model_files.hpp"

namespace {
namespace j = gufo::json;
namespace fs = std::filesystem;

void Require(bool condition, const std::string& message) {
  if (!condition)
    throw std::runtime_error(message);
}

struct TemporaryDirectory {
  fs::path path =
      fs::temp_directory_path() /
      ("unlimited-svg-model-contract-" +
       std::to_string(
           std::chrono::steady_clock::now().time_since_epoch().count()));
  TemporaryDirectory() {
    if (!fs::create_directory(path))
      throw std::runtime_error("cannot create a private test directory");
  }
  ~TemporaryDirectory() {
    std::error_code ignored;
    fs::remove_all(path, ignored);
  }
  TemporaryDirectory(const TemporaryDirectory&) = delete;
  TemporaryDirectory& operator=(const TemporaryDirectory&) = delete;
};

void WriteText(const fs::path& path, const std::string& text) {
  std::ofstream output(path, std::ios::binary | std::ios::trunc);
  output << text;
  if (!output)
    throw std::runtime_error("cannot write " + path.string());
}

void WriteJson(const fs::path& path, const j::Value& value) {
  WriteText(path, value.dump());
}

void WriteShard(const fs::path& path, std::string header,
                std::span<const unsigned char> payload) {
  while (header.size() % 8)
    header.push_back(' ');
  std::ofstream output(path, std::ios::binary | std::ios::trunc);
  std::array<char, 8> length{};
  for (std::size_t i = 0; i < length.size(); ++i)
    length[i] =
        static_cast<char>((std::uint64_t(header.size()) >> (8 * i)) & 255U);
  output.write(length.data(), length.size());
  output.write(header.data(), static_cast<std::streamsize>(header.size()));
  output.write(reinterpret_cast<const char*>(payload.data()),
               static_cast<std::streamsize>(payload.size()));
  if (!output)
    throw std::runtime_error("cannot write safetensors fixture");
}

bool SameBytes(std::span<const std::byte> bytes,
               std::span<const unsigned char> expected) {
  return std::equal(
      bytes.begin(), bytes.end(), expected.begin(), expected.end(),
      [](std::byte x, unsigned char y) { return x == std::byte(y); });
}

// Runs `action`, which must throw an exception of type E whose message
// contains `fragment`.
template<typename E, typename F>
void RequireThrows(F&& action, const std::string& fragment,
                   const std::string& label) {
  try {
    action();
  } catch (const E& error) {
    const std::string what = error.what();
    Require(what.find(fragment) != std::string::npos,
            label + ": message does not name \"" + fragment + "\": " + what);
    return;
  }
  throw std::runtime_error(label + ": accepted");
}

constexpr const char* kShard = "model-00001-of-000001.safetensors";
constexpr std::array<unsigned char, 4> kBf16{0x80, 0x3f, 0x00, 0xc0};
constexpr std::array<unsigned char, 4> kFp32{0x00, 0x00, 0x80, 0x3f};
const std::string kBf16Header =
    R"({"a.weight":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]}})";
const std::string kFp32Header =
    R"({"b.weight":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}})";

// A directory that the probe should accept: the real config, the single
// upstream shard name and tokenizer.json (the probe reads neither).
void WriteCompleteDirectory(const fs::path& path, const j::Value& config) {
  fs::create_directory(path);
  WriteJson(path / "config.json", config);
  WriteShard(path / kShard, kBf16Header, kBf16);
  WriteText(path / "tokenizer.json", "{}");
}

std::size_t ProbeChecks(const j::Value& config) {
  TemporaryDirectory temporary;
  std::size_t checks = 0;

  const auto complete = temporary.path / "complete";
  WriteCompleteDirectory(complete, config);
  Require(unlimited_svg::ProbeModel(complete.string()),
          "probe declined a complete model directory");
  ++checks;

  const auto no_shard = temporary.path / "no-shard";
  WriteCompleteDirectory(no_shard, config);
  fs::remove(no_shard / kShard);
  Require(!unlimited_svg::ProbeModel(no_shard.string()),
          "probe accepted a directory without the shard");
  ++checks;

  const auto no_tokenizer = temporary.path / "no-tokenizer";
  WriteCompleteDirectory(no_tokenizer, config);
  fs::remove(no_tokenizer / "tokenizer.json");
  Require(!unlimited_svg::ProbeModel(no_tokenizer.string()),
          "probe accepted a directory without tokenizer.json");
  ++checks;

  const auto no_config = temporary.path / "no-config";
  WriteCompleteDirectory(no_config, config);
  fs::remove(no_config / "config.json");
  Require(!unlimited_svg::ProbeModel(no_config.string()),
          "probe accepted a directory without config.json");
  ++checks;

  // An index that names a shard which is not there.
  const auto indexed = temporary.path / "indexed";
  WriteCompleteDirectory(indexed, config);
  WriteJson(indexed / "model.safetensors.index.json",
            j::parse(R"({"weight_map":{"a.weight":"other.safetensors"}})"));
  Require(!unlimited_svg::ProbeModel(indexed.string()),
          "probe accepted an index naming a missing shard");
  WriteJson(indexed / "model.safetensors.index.json",
            j::parse(std::string(R"({"weight_map":{"a.weight":")") + kShard +
                     "\"}}"));
  Require(unlimited_svg::ProbeModel(indexed.string()),
          "probe declined an index naming the present shard");
  checks += 2;

  // DeepSeek-OCR and other deepseek_vl_v2 checkpoints are never claimed.
  auto ocr = config;
  auto architectures = j::Value::array();
  architectures.push_back("DeepseekOCRForCausalLM");
  ocr["architectures"] = std::move(architectures);
  const auto other = temporary.path / "deepseek-ocr";
  WriteCompleteDirectory(other, ocr);
  Require(!unlimited_svg::ProbeModel(other.string()),
          "probe claimed a DeepSeek-OCR directory");
  RequireThrows<std::runtime_error>([&] { unlimited_svg::ValidateConfig(ocr); },
                                    "architectures[0]", "DeepSeek-OCR config");
  checks += 2;

  // Missing, empty and non-directory paths: false, never an exception.
  Require(!unlimited_svg::ProbeModel((temporary.path / "absent").string()),
          "probe accepted a missing directory");
  Require(!unlimited_svg::ProbeModel(""), "probe accepted an empty path");
  Require(!unlimited_svg::ProbeModel((complete / kShard).string()),
          "probe accepted a file path");
  WriteText(no_config / "config.json", "{not json");
  Require(!unlimited_svg::ProbeModel(no_config.string()),
          "probe accepted an unparsable config.json");
  checks += 4;
  return checks;
}

std::size_t LoaderChecks(const j::Value& config) {
  TemporaryDirectory temporary;
  std::size_t checks = 0;
  WriteJson(temporary.path / "config.json", config);
  WriteText(temporary.path / "tokenizer.json", "{}");

  // Without an index: the single upstream shard.
  WriteShard(temporary.path / kShard, kBf16Header, kBf16);
  std::string single_identity;
  {
    unlimited_svg::ModelFiles files(temporary.path);
    const auto a = files.Find("a.weight");
    Require(a.dtype == gufo::safetensors::Dtype::kBF16 &&
                a.shape == std::vector<std::uint64_t>{2} &&
                SameBytes(a.bytes, kBf16),
            "single-shard payload or layout changed");
    Require(files.Contains("a.weight") && !files.Contains("b.weight"),
            "single-shard inventory is wrong");
    Require(files.config().find("architectures") != nullptr &&
                files.directory() == temporary.path,
            "loader lost its config or directory");
    single_identity = files.Identity();
    Require(single_identity.size() == 64 &&
                single_identity.find_first_not_of("0123456789abcdef") ==
                    std::string::npos &&
                files.Identity() == single_identity,
            "identity is not a stable SHA-256 hex digest");
    RequireThrows<std::runtime_error>(
        [&] { (void)files.Find("missing.weight"); }, "missing.weight",
        "missing tensor lookup");
  }
  checks += 5;

  // The identity covers tokenizer.json.
  WriteText(temporary.path / "tokenizer.json", R"({"changed":true})");
  {
    unlimited_svg::ModelFiles files(temporary.path);
    Require(files.Identity() != single_identity,
            "identity ignores tokenizer.json");
  }
  ++checks;

  // With an index: two shards, as hymemory.
  WriteJson(
      temporary.path / "model.safetensors.index.json",
      j::parse(
          R"({"weight_map":{"a.weight":"first.safetensors","b.weight":"second.safetensors"}})"));
  WriteShard(temporary.path / "first.safetensors", kBf16Header, kBf16);
  WriteShard(temporary.path / "second.safetensors", kFp32Header, kFp32);
  {
    unlimited_svg::ModelFiles files(temporary.path);
    const auto a = files.Find("a.weight");
    const auto b = files.Lookup()("b.weight");
    Require(a.dtype == gufo::safetensors::Dtype::kBF16 &&
                a.shape == std::vector<std::uint64_t>{2} &&
                SameBytes(a.bytes, kBf16),
            "BF16 shard payload or layout changed");
    Require(b.dtype == gufo::safetensors::Dtype::kF32 &&
                b.shape == std::vector<std::uint64_t>{1} &&
                SameBytes(b.bytes, kFp32),
            "FP32 shard payload or layout changed");
    Require(files.Contains("a.weight") && files.Contains("b.weight") &&
                !files.Contains("missing.weight"),
            "tensor inventory did not match the shards");
  }
  checks += 3;

  // An index entry whose shard does not hold the tensor.
  WriteJson(
      temporary.path / "model.safetensors.index.json",
      j::parse(
          R"({"weight_map":{"a.weight":"first.safetensors","b.weight":"first.safetensors","c.weight":"second.safetensors"}})"));
  RequireThrows<std::runtime_error>(
      [&] { unlimited_svg::ModelFiles files(temporary.path); }, "b.weight",
      "index naming the wrong shard");
  ++checks;

  // The same tensor in two shards.
  WriteJson(
      temporary.path / "model.safetensors.index.json",
      j::parse(
          R"({"weight_map":{"a.weight":"first.safetensors","b.weight":"second.safetensors"}})"));
  WriteShard(temporary.path / "second.safetensors", kBf16Header, kBf16);
  RequireThrows<std::runtime_error>(
      [&] { unlimited_svg::ModelFiles files(temporary.path); }, "duplicate",
      "duplicate tensor across shards");
  ++checks;

  // Shard names that leave the directory.
  for (const char* name : {"../escape.safetensors", "/escape.safetensors",
                           "sub/x.safetensors", "escape.bin", ""}) {
    auto index = j::Value::object();
    auto map = j::Value::object();
    map["escape"] = std::string(name);
    index["weight_map"] = std::move(map);
    WriteJson(temporary.path / "model.safetensors.index.json", index);
    RequireThrows<std::runtime_error>(
        [&] { unlimited_svg::ModelFiles files(temporary.path); },
        "invalid shard file name", std::string("shard name ") + name);
    ++checks;
  }

  // A payload extent past the end of the file (Gufo's header reader or the
  // loader's own extent check refuses it).
  WriteJson(temporary.path / "model.safetensors.index.json",
            j::parse(R"({"weight_map":{"a.weight":"first.safetensors"}})"));
  WriteShard(
      temporary.path / "first.safetensors",
      R"({"a.weight":{"dtype":"BF16","shape":[2],"data_offsets":[0,8]}})",
      kBf16);
  RequireThrows<std::runtime_error>(
      [&] { unlimited_svg::ModelFiles files(temporary.path); }, "a.weight",
      "out-of-bounds tensor payload");
  ++checks;

  // A shape whose byte size differs from its extent.
  WriteShard(
      temporary.path / "first.safetensors",
      R"({"a.weight":{"dtype":"BF16","shape":[3],"data_offsets":[0,4]}})",
      kBf16);
  RequireThrows<std::runtime_error>(
      [&] { unlimited_svg::ModelFiles files(temporary.path); }, "a.weight",
      "shape and extent disagree");
  ++checks;

  // A configuration the validator refuses stops the loader too.
  auto changed = config;
  changed["model_type"] = "llama";
  WriteJson(temporary.path / "config.json", changed);
  RequireThrows<std::runtime_error>(
      [&] { unlimited_svg::ModelFiles files(temporary.path); }, "model_type",
      "loader with a foreign config");
  ++checks;
  return checks;
}

struct Mutation {
  std::vector<std::string> path;
  std::string replacement;
  // The field the error must name, as "config.json: <field> is".
  std::string field;
};

j::Value* At(j::Value& root, const std::vector<std::string>& path) {
  auto* member = &root;
  for (const auto& key : path)
    member = &(*member)[key];
  return member;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 2)
      throw std::invalid_argument(
          "usage: unlimited_svg_model_contract_test CONFIG.json");
    const auto original = unlimited_svg::ReadJson(argv[1]);
    unlimited_svg::ValidateConfig(original);

    const std::vector<Mutation> changes{
        {{"architectures"},
         R"(["DeepseekOCRForCausalLM"])",
         "architectures[0]"},
        {{"architectures"}, "[]", "architectures[0]"},
        {{"architectures"}, "null", "architectures[0]"},
        {{"model_type"}, "\"deepseek_vl\"", "model_type"},
        {{"quantization_config"},
         R"({"quant_method":"awq"})",
         "quantization_config"},
        {{"language_config"}, "null", "language_config"},
        {{"language_config", "hidden_size"},
         "2048",
         "language_config.hidden_size"},
        {{"language_config", "hidden_size"},
         "1280.5",
         "language_config.hidden_size"},
        {{"language_config", "hidden_size"},
         "\"1280\"",
         "language_config.hidden_size"},
        {{"language_config", "num_hidden_layers"},
         "13",
         "language_config.num_hidden_layers"},
        {{"language_config", "num_attention_heads"},
         "16",
         "language_config.num_attention_heads"},
        {{"language_config", "num_key_value_heads"},
         "2",
         "language_config.num_key_value_heads"},
        {{"language_config", "intermediate_size"},
         "6849",
         "language_config.intermediate_size"},
        {{"language_config", "moe_intermediate_size"},
         "1024",
         "language_config.moe_intermediate_size"},
        {{"language_config", "n_routed_experts"},
         "72",
         "language_config.n_routed_experts"},
        {{"language_config", "n_shared_experts"},
         "1",
         "language_config.n_shared_experts"},
        {{"language_config", "num_experts_per_tok"},
         "8",
         "language_config.num_experts_per_tok"},
        {{"language_config", "first_k_dense_replace"},
         "0",
         "language_config.first_k_dense_replace"},
        {{"language_config", "topk_method"},
         "\"noaux_tc\"",
         "language_config.topk_method"},
        {{"language_config", "n_group"}, "8", "language_config.n_group"},
        {{"language_config", "use_mla"}, "true", "language_config.use_mla"},
        {{"language_config", "vocab_size"},
         "102400",
         "language_config.vocab_size"},
        {{"language_config", "max_position_embeddings"},
         "8192",
         "language_config.max_position_embeddings"},
        {{"language_config", "bos_token_id"},
         "100000",
         "language_config.bos_token_id"},
        {{"language_config", "eos_token_id"},
         "100001",
         "language_config.eos_token_id"},
        {{"language_config", "rope_theta"},
         "50000",
         "language_config.rope_theta"},
        {{"language_config", "rope_scaling"},
         R"({"type":"linear","factor":2})",
         "language_config.rope_scaling"},
        {{"language_config", "scoring_func"},
         "\"sigmoid\"",
         "language_config.scoring_func"},
        {{"language_config", "norm_topk_prob"},
         "true",
         "language_config.norm_topk_prob"},
        {{"language_config", "routed_scaling_factor"},
         "2.5",
         "language_config.routed_scaling_factor"},
        {{"hidden_size"}, "2048", "hidden_size"},
        {{"num_hidden_layers"}, "null", "num_hidden_layers"},
        {{"use_mla"}, "true", "use_mla"},
        {{"rms_norm_eps"}, "0.00001", "rms_norm_eps"},
        {{"hidden_act"}, "\"gelu\"", "hidden_act"},
        {{"projector_config", "projector_type"},
         "\"mlp_gelu\"",
         "projector_config.projector_type"},
        {{"projector_config", "input_dim"},
         "1024",
         "projector_config.input_dim"},
        {{"projector_config", "n_embed"}, "2048", "projector_config.n_embed"},
        {{"vision_config", "width", "sam_vit_b", "width"},
         "1024",
         "vision_config.width.sam_vit_b.width"},
        {{"vision_config", "width", "sam_vit_b", "layers"},
         "24",
         "vision_config.width.sam_vit_b.layers"},
        {{"vision_config", "width", "sam_vit_b", "heads"},
         "16",
         "vision_config.width.sam_vit_b.heads"},
        {{"vision_config", "width", "sam_vit_b", "global_attn_indexes"},
         "[2,5,8]",
         "vision_config.width.sam_vit_b.global_attn_indexes"},
        {{"vision_config", "width", "sam_vit_b", "global_attn_indexes"},
         "[2,5,8,10]",
         "vision_config.width.sam_vit_b.global_attn_indexes"},
        {{"vision_config", "width", "sam_vit_b", "downsample_channels"},
         "[256,512]",
         "vision_config.width.sam_vit_b.downsample_channels"},
        {{"vision_config", "width", "clip-l-14-224", "width"},
         "768",
         "vision_config.width.clip-l-14-224.width"},
        {{"vision_config", "width", "clip-l-14-224", "layers"},
         "12",
         "vision_config.width.clip-l-14-224.layers"},
        {{"vision_config", "width", "clip-l-14-224", "heads"},
         "12",
         "vision_config.width.clip-l-14-224.heads"},
        {{"vision_config", "width"}, "\"sam_vit_b\"", "vision_config.width"},
    };
    std::size_t rejected = 0;
    for (const auto& mutation : changes) {
      auto changed = original;
      *At(changed, mutation.path) = j::parse(mutation.replacement);
      RequireThrows<std::runtime_error>(
          [&] { unlimited_svg::ValidateConfig(changed); },
          "config.json: " + mutation.field + " is",
          "config with " + mutation.field + " = " + mutation.replacement);
      ++rejected;
    }
    // Absent optional defaults are accepted; present ones equal to the default
    // are too.
    {
      auto changed = original;
      (*At(changed, {"language_config"}))["rms_norm_eps"] = 1e-6;
      (*At(changed, {"language_config"}))["rope_theta"] = 10000;
      (*At(changed, {"language_config"}))["hidden_act"] = "silu";
      changed["rope_scaling"] = nullptr;
      unlimited_svg::ValidateConfig(changed);
    }
    RequireThrows<std::runtime_error>(
        [] { unlimited_svg::ValidateConfig(j::parse("[]")); },
        "not a JSON object", "a config that is not an object");
    ++rejected;

    const auto probe_checks = ProbeChecks(original);
    const auto loader_checks = LoaderChecks(original);
    std::cout << "{\"status\":\"pass\",\"original_profiles\":1,"
                 "\"unsupported_profiles_rejected\":"
              << rejected << ",\"probe_checks\":" << probe_checks
              << ",\"loader_checks\":" << loader_checks << "}\n";
    return 0;
  } catch (const std::exception& failure) {
    std::cerr << failure.what() << '\n';
    return 1;
  }
}
