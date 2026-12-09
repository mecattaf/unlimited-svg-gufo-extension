// Adapted from mecattaf/hy-memory-gufo-extension by its author, itself adapted
// from mecattaf/granite-gufo-extension; MIT in this repository.
#pragma once

#include <filesystem>
#include <gufo/ext/json.hpp>
#include <gufo/ext/platform/mapped_file.hpp>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

#include "tensor.hpp"

namespace unlimited_svg {

// Metadata discovery never opens a GPU or reads tensor payloads.
gufo::json::Value ReadJson(const std::filesystem::path& path);
// Throws std::runtime_error naming the first field that differs from the
// model facts of the plan's section 2 (architectures[0], model_type, the
// language_config values, projector_config, vision widths).
void ValidateConfig(const gufo::json::Value& config);
// GPU-free and fast: config.json exists, architectures[0] == kArchitecture,
// ValidateConfig passes, and the single shard and tokenizer.json exist.
// Never throws; false on any failure.
bool ProbeModel(std::string_view directory);

class ModelFiles {
public:
  // Maps the safetensors shard(s) of `directory` and indexes every tensor.
  // For every indexed tensor it checks begin <= end, that end lies inside the
  // mapped payload, and that end - begin equals the element count times the
  // dtype size; any violation throws std::runtime_error naming the tensor.
  explicit ModelFiles(std::filesystem::path directory);
  ModelFiles(const ModelFiles&) = delete;
  ModelFiles& operator=(const ModelFiles&) = delete;

  TensorView Find(std::string_view name) const;  // throws if absent
  bool Contains(std::string_view name) const;
  // A lookup borrowing this object; ModelFiles must outlive every call.
  TensorLookup Lookup() const;
  // Lazy content identity over the weights, config and tokenizer, as
  // hymemory. Computed on the inference host, never in the probe.
  const std::string& Identity() const;
  const gufo::json::Value& config() const { return config_; }
  const std::filesystem::path& directory() const { return directory_; }

private:
  struct Shard {
    std::filesystem::path path;
    gufo::platform::ReadOnlyMappedFile mapping;
    gufo::safetensors::Header header;
  };
  struct Location {
    std::size_t shard;
    std::size_t tensor;
  };
  std::filesystem::path directory_;
  gufo::json::Value config_;
  std::vector<Shard> shards_;
  std::map<std::string, Location, std::less<>> tensors_;
  mutable std::once_flag identity_once_;
  mutable std::string identity_;
};

}  // namespace unlimited_svg
