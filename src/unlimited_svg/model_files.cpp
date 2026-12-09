// Adapted from mecattaf/hy-memory-gufo-extension by its author, itself adapted
// from mecattaf/granite-gufo-extension; MIT in this repository. The mapping,
// the safetensors index and the lazy identity follow hymemory; the
// configuration validator and the probe are written for Unlimited-SVG (plan
// section 2).
#include "model_files.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <gufo/ext/crypto.hpp>
#include <initializer_list>
#include <limits>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>

#include "model_config.hpp"

namespace unlimited_svg {
namespace {

namespace json = gufo::json;

constexpr std::string_view kShardName = "model-00001-of-000001.safetensors";
constexpr std::string_view kIndexName = "model.safetensors.index.json";
constexpr std::string_view kConfigName = "config.json";
constexpr std::string_view kTokenizerName = "tokenizer.json";
// config.json is 2.9 kB and the index 258 kB; anything this large is not
// model metadata.
constexpr std::size_t kMaxMetadataBytes = std::size_t{32} << 20U;

// ---- Configuration checks -------------------------------------------------

std::string Join(std::string_view prefix, std::string_view name) {
  std::string field(prefix);
  if (!field.empty())
    field += '.';
  field += name;
  return field;
}

std::string Found(const json::Value* value) {
  if (!value)
    return "missing";
  std::string text = value->dump();
  if (text.size() > 80)
    text = text.substr(0, 77) + "...";
  return text;
}

[[noreturn]] void Mismatch(const std::string& field, const json::Value* found,
                           std::string_view expected) {
  throw std::runtime_error("unlimited-svg: config.json: " + field + " is " +
                           Found(found) + ", expected " +
                           std::string(expected));
}

const json::Value& RequireObject(const json::Value& parent,
                                 std::string_view prefix, const char* name) {
  const auto* found = parent.find(name);
  if (!found || !found->is_object())
    Mismatch(Join(prefix, name), found, "an object");
  return *found;
}

// An integer equal to `expected`; 1280.0 is accepted, 1280.5 and "1280" are
// not.
void RequireSize(const json::Value& object, std::string_view prefix,
                 const char* name, std::size_t expected) {
  const auto* found = object.find(name);
  constexpr auto kNotInteger = std::numeric_limits<std::size_t>::max();
  if (!found || !found->is_number() || found->as_size(kNotInteger) != expected)
    Mismatch(Join(prefix, name), found, std::to_string(expected));
}

void RequireString(const json::Value& object, std::string_view prefix,
                   const char* name, std::string_view expected) {
  const auto* found = object.find(name);
  if (!found || !found->is_string() || found->str() != expected)
    Mismatch(Join(prefix, name), found, "\"" + std::string(expected) + "\"");
}

void RequireBool(const json::Value& object, std::string_view prefix,
                 const char* name, bool expected) {
  const auto* found = object.find(name);
  if (!found || !found->is_bool() || found->as_bool() != expected)
    Mismatch(Join(prefix, name), found, expected ? "true" : "false");
}

void RequireSizes(const json::Value& object, std::string_view prefix,
                  const char* name,
                  std::initializer_list<std::size_t> expected) {
  const auto* found = object.find(name);
  std::string text = "[";
  for (const auto value : expected) {
    if (text.size() > 1)
      text += ',';
    text += std::to_string(value);
  }
  text += ']';
  if (!found || !found->is_array() || found->size() != expected.size())
    Mismatch(Join(prefix, name), found, text);
  constexpr auto kNotInteger = std::numeric_limits<std::size_t>::max();
  std::size_t i = 0;
  for (const auto value : expected) {
    const auto& item = found->items()[i++];
    if (!item.is_number() || item.as_size(kNotInteger) != value)
      Mismatch(Join(prefix, name), found, text);
  }
}

// DeepseekV2Config defaults that config.json leaves out and the arithmetic of
// plan section 3.6 assumes: a value that is present (and not null) must equal
// the default.
void OptionalNumber(const json::Value& object, std::string_view prefix,
                    const char* name, double expected,
                    std::string_view spelled) {
  const auto* found = object.find(name);
  if (found && !found->is_null() &&
      (!found->is_number() || found->as_double() != expected))
    Mismatch(Join(prefix, name), found, std::string(spelled) + " or absent");
}

void OptionalString(const json::Value& object, std::string_view prefix,
                    const char* name, std::string_view expected) {
  const auto* found = object.find(name);
  if (found && !found->is_null() &&
      (!found->is_string() || found->str() != expected))
    Mismatch(Join(prefix, name), found,
             "\"" + std::string(expected) + "\" or absent");
}

void OptionalBool(const json::Value& object, std::string_view prefix,
                  const char* name, bool expected) {
  const auto* found = object.find(name);
  if (found && !found->is_null() &&
      (!found->is_bool() || found->as_bool() != expected))
    Mismatch(Join(prefix, name), found,
             std::string(expected ? "true" : "false") + " or absent");
}

void OptionalNull(const json::Value& object, std::string_view prefix,
                  const char* name) {
  const auto* found = object.find(name);
  if (found && !found->is_null())
    Mismatch(Join(prefix, name), found, "null or absent");
}

// The decoder hyperparameters. The upstream UnlimitedSVGConfig is a
// DeepseekV2Config built from the top level of config.json, and the file also
// carries them under language_config; both copies must describe this model.
void ValidateDecoder(const json::Value& object, std::string_view prefix) {
  const DecoderConfig decoder;
  RequireSize(object, prefix, "hidden_size", decoder.hidden);
  RequireSize(object, prefix, "num_hidden_layers", decoder.layers);
  RequireSize(object, prefix, "num_attention_heads", decoder.heads);
  RequireSize(object, prefix, "num_key_value_heads", decoder.heads);
  RequireSize(object, prefix, "intermediate_size", decoder.intermediate);
  RequireSize(object, prefix, "moe_intermediate_size",
              decoder.expert_intermediate);
  RequireSize(object, prefix, "n_routed_experts", decoder.experts);
  RequireSize(object, prefix, "n_shared_experts",
              decoder.shared_intermediate / decoder.expert_intermediate);
  RequireSize(object, prefix, "num_experts_per_tok", decoder.experts_per_token);
  RequireSize(object, prefix, "first_k_dense_replace",
              decoder.first_dense_layers);
  RequireString(object, prefix, "topk_method", "greedy");
  RequireSize(object, prefix, "n_group", 1);
  RequireBool(object, prefix, "use_mla", false);
  RequireSize(object, prefix, "vocab_size", decoder.vocabulary);
  RequireSize(object, prefix, "max_position_embeddings", kNativeContext);
  RequireSize(object, prefix, "bos_token_id", kBosToken);
  RequireSize(object, prefix, "eos_token_id", kEosToken);
  OptionalNumber(object, prefix, "rms_norm_eps", 1e-6, "1e-06");
  OptionalNumber(object, prefix, "rope_theta", 10000.0, "10000");
  OptionalNull(object, prefix, "rope_scaling");
  OptionalString(object, prefix, "hidden_act", "silu");
  OptionalString(object, prefix, "scoring_func", "softmax");
  OptionalBool(object, prefix, "norm_topk_prob", false);
  OptionalNumber(object, prefix, "routed_scaling_factor", 1.0, "1.0");
  OptionalBool(object, prefix, "attention_bias", false);
  OptionalBool(object, prefix, "tie_word_embeddings", false);
  OptionalNumber(object, prefix, "moe_layer_freq", 1.0, "1");
}

// ---- Files ----------------------------------------------------------------

bool RegularFile(const std::filesystem::path& path) {
  std::error_code error;
  return std::filesystem::is_regular_file(path, error) && !error;
}

// The shard file names: the index's when model.safetensors.index.json exists
// (as hymemory), otherwise the single upstream shard. Returns the index's
// weight map (tensor name -> file) in `map` when there is one.
std::vector<std::string> ShardNames(
    const std::filesystem::path& directory,
    std::vector<std::pair<std::string, std::string>>* map = nullptr) {
  const auto index_path = directory / kIndexName;
  if (!std::filesystem::exists(index_path))
    return {std::string(kShardName)};
  const auto index = ReadJson(index_path);
  const auto* weights = index.find("weight_map");
  if (!weights || !weights->is_object())
    throw std::runtime_error("unlimited-svg: " + std::string(kIndexName) +
                             " has no weight_map object");
  std::set<std::string> files;
  for (const auto& [name, value] : weights->members()) {
    if (!value.is_string())
      throw std::runtime_error("unlimited-svg: " + std::string(kIndexName) +
                               ": the shard of " + name + " is not a string");
    const auto& file = value.str();
    const std::filesystem::path relative(file);
    if (file.empty() || relative.is_absolute() || relative.has_parent_path() ||
        relative.filename() != relative ||
        relative.extension() != ".safetensors")
      throw std::runtime_error("unlimited-svg: " + std::string(kIndexName) +
                               ": invalid shard file name \"" + file + "\"");
    files.insert(file);
    if (map)
      map->emplace_back(name, file);
  }
  if (files.empty())
    throw std::runtime_error("unlimited-svg: " + std::string(kIndexName) +
                             " names no shard");
  return {files.begin(), files.end()};
}

std::uint64_t CheckedMultiply(std::uint64_t left, std::uint64_t right,
                              const std::string& tensor) {
  if (right != 0 && left > std::numeric_limits<std::uint64_t>::max() / right)
    throw std::runtime_error("unlimited-svg: tensor " + tensor +
                             " has a size that overflows 64 bits");
  return left * right;
}

// The checks plan 5.5 asks of every indexed tensor, on top of Gufo's own
// header validation: an ordered extent inside the mapped payload whose length
// is exactly the element count times the element size.
void CheckExtent(const gufo::safetensors::Header& header,
                 const gufo::safetensors::Tensor& tensor,
                 std::size_t file_size) {
  const auto fail = [&](const char* what) {
    throw std::runtime_error("unlimited-svg: tensor " + tensor.name + ": " +
                             what);
  };
  if (tensor.begin > tensor.end)
    fail("its data offsets are reversed");
  if (header.payload_offset > file_size ||
      tensor.end > file_size - header.payload_offset)
    fail("its data lies past the end of the file");
  const unsigned bits = gufo::safetensors::Bits(tensor.dtype);
  if (bits == 0)
    fail("its dtype has no size");
  std::uint64_t elements = 1;
  if (std::find(tensor.shape.begin(), tensor.shape.end(), 0U) !=
      tensor.shape.end()) {
    elements = 0;
  } else {
    for (const auto dimension : tensor.shape)
      elements = CheckedMultiply(elements, dimension, tensor.name);
  }
  const auto total_bits = CheckedMultiply(elements, bits, tensor.name);
  if (total_bits % 8 != 0)
    fail("its elements do not fill whole bytes");
  if (tensor.end - tensor.begin != total_bits / 8)
    fail("its byte length differs from its shape and dtype");
}

}  // namespace

gufo::json::Value ReadJson(const std::filesystem::path& path) {
  std::ifstream input(path, std::ios::binary);
  if (!input)
    throw std::runtime_error("unlimited-svg: cannot open " + path.string());
  std::string text;
  std::array<char, 8192> block{};
  while (input.read(block.data(), block.size()) || input.gcount() > 0) {
    const auto count = static_cast<std::size_t>(input.gcount());
    if (text.size() + count > kMaxMetadataBytes)
      throw std::runtime_error("unlimited-svg: oversized model metadata " +
                               path.string());
    text.append(block.data(), count);
  }
  if (input.bad())
    throw std::runtime_error("unlimited-svg: cannot read " + path.string());
  try {
    return gufo::json::parse(text);
  } catch (const std::runtime_error& error) {
    throw std::runtime_error("unlimited-svg: " + path.string() +
                             " is not valid JSON: " + error.what());
  }
}

void ValidateConfig(const gufo::json::Value& config) {
  if (!config.is_object())
    throw std::runtime_error("unlimited-svg: config.json is not a JSON object");
  const auto* architectures = config.find("architectures");
  const json::Value* first = nullptr;
  if (architectures && architectures->is_array() && !architectures->empty())
    first = &architectures->items().front();
  if (!first || !first->is_string() || first->str() != kArchitecture)
    Mismatch("architectures[0]", first ? first : architectures,
             "\"" + std::string(kArchitecture) + "\"");
  RequireString(config, "", "model_type", "deepseek_vl_v2");
  OptionalNull(config, "", "quantization_config");

  ValidateDecoder(RequireObject(config, "", "language_config"),
                  "language_config");
  ValidateDecoder(config, "");

  const auto& projector = RequireObject(config, "", "projector_config");
  RequireString(projector, "projector_config", "projector_type", "linear");
  RequireSize(projector, "projector_config", "input_dim", 2048);
  RequireSize(projector, "projector_config", "n_embed", DecoderConfig{}.hidden);

  const auto& vision = RequireObject(config, "", "vision_config");
  const auto& widths = RequireObject(vision, "vision_config", "width");
  const SamConfig sam;
  const auto& sam_config =
      RequireObject(widths, "vision_config.width", "sam_vit_b");
  constexpr std::string_view kSam = "vision_config.width.sam_vit_b";
  RequireSize(sam_config, kSam, "width", sam.width);
  RequireSize(sam_config, kSam, "layers", sam.layers);
  RequireSize(sam_config, kSam, "heads", sam.heads);
  RequireSizes(sam_config, kSam, "global_attn_indexes",
               {sam.global_blocks[0], sam.global_blocks[1],
                sam.global_blocks[2], sam.global_blocks[3]});
  RequireSizes(sam_config, kSam, "downsample_channels", {sam.down1, sam.down2});
  const ClipConfig clip;
  const auto& clip_config =
      RequireObject(widths, "vision_config.width", "clip-l-14-224");
  constexpr std::string_view kClip = "vision_config.width.clip-l-14-224";
  RequireSize(clip_config, kClip, "width", clip.width);
  RequireSize(clip_config, kClip, "layers", clip.layers);
  RequireSize(clip_config, kClip, "heads", clip.heads);
}

bool ProbeModel(std::string_view directory) {
  try {
    const std::filesystem::path root{std::string(directory)};
    std::error_code error;
    if (directory.empty() || !std::filesystem::is_directory(root, error) ||
        error)
      return false;
    if (!RegularFile(root / kConfigName) || !RegularFile(root / kTokenizerName))
      return false;
    ValidateConfig(ReadJson(root / kConfigName));
    for (const auto& name : ShardNames(root))
      if (!RegularFile(root / name))
        return false;
    return true;
  } catch (...) {
    // The probe declines; it never reports why. Loading reports it.
    return false;
  }
}

ModelFiles::ModelFiles(std::filesystem::path directory)
    : directory_(std::move(directory)),
      config_(ReadJson(directory_ / kConfigName)) {
  ValidateConfig(config_);
  std::vector<std::pair<std::string, std::string>> weight_map;
  for (const auto& name : ShardNames(directory_, &weight_map)) {
    std::string error;
    Shard shard;
    shard.path = directory_ / name;
    shard.mapping =
        gufo::platform::ReadOnlyMappedFile::Open(shard.path, &error);
    if (!shard.mapping.valid())
      throw std::runtime_error("unlimited-svg: cannot map " +
                               shard.path.string() + ": " + error);
    shard.header = gufo::safetensors::Parse(
        std::as_bytes(std::span(shard.mapping.data(), shard.mapping.size())));
    const auto shard_index = shards_.size();
    for (std::size_t i = 0; i < shard.header.tensors.size(); ++i) {
      const auto& tensor = shard.header.tensors[i];
      CheckExtent(shard.header, tensor, shard.mapping.size());
      if (!tensors_.emplace(tensor.name, Location{shard_index, i}).second)
        throw std::runtime_error("unlimited-svg: duplicate tensor " +
                                 tensor.name + " in " + shard.path.string());
    }
    shards_.push_back(std::move(shard));
  }
  // An index must describe the shards it names.
  for (const auto& [tensor, file] : weight_map) {
    const auto found = tensors_.find(tensor);
    if (found == tensors_.end() ||
        shards_.at(found->second.shard).path.filename() != file)
      throw std::runtime_error("unlimited-svg: " + std::string(kIndexName) +
                               " places " + tensor + " in " + file +
                               ", which does not hold it");
  }
}

TensorView ModelFiles::Find(std::string_view name) const {
  const auto found = tensors_.find(name);
  if (found == tensors_.end())
    throw std::runtime_error("unlimited-svg: missing model tensor " +
                             std::string(name));
  const auto& shard = shards_.at(found->second.shard);
  const auto& tensor = shard.header.tensors.at(found->second.tensor);
  // Offsets were checked against the mapping when the shard was indexed.
  const auto* data =
      shard.mapping.data() + shard.header.payload_offset + tensor.begin;
  return {tensor.dtype, tensor.shape,
          std::as_bytes(std::span(
              data, static_cast<std::size_t>(tensor.end - tensor.begin)))};
}

bool ModelFiles::Contains(std::string_view name) const {
  return tensors_.contains(name);
}

TensorLookup ModelFiles::Lookup() const {
  return [this](std::string_view name) { return Find(name); };
}

const std::string& ModelFiles::Identity() const {
  std::call_once(identity_once_, [&] {
    // Everything that changes what the runtime computes: the weights, the
    // configuration it validated and the token table it decodes with.
    std::vector<std::filesystem::path> paths;
    for (const auto& shard : shards_)
      paths.push_back(shard.path);
    paths.push_back(directory_ / kConfigName);
    paths.push_back(directory_ / kTokenizerName);
    std::sort(paths.begin(), paths.end());
    gufo::crypto::Sha256Hasher hasher;
    for (const auto& path : paths) {
      const auto record = path.filename().string() + ":" +
                          gufo::crypto::Sha256FileHex(path) + "\n";
      hasher.Update(std::span(
          reinterpret_cast<const std::uint8_t*>(record.data()), record.size()));
    }
    identity_ = hasher.FinishHex();
  });
  return identity_;
}

}  // namespace unlimited_svg
