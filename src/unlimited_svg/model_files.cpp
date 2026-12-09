// Stub written by the scaffold; package P2 replaces it.
#include "model_files.hpp"

#include <stdexcept>
#include <utility>

namespace unlimited_svg {

gufo::json::Value ReadJson(const std::filesystem::path&) {
  throw std::logic_error("unlimited-svg: not implemented");
}
void ValidateConfig(const gufo::json::Value&) {
  throw std::logic_error("unlimited-svg: not implemented");
}
// Documented never to throw: the stub declines every directory.
bool ProbeModel(std::string_view) { return false; }

ModelFiles::ModelFiles(std::filesystem::path directory)
    : directory_(std::move(directory)) {
  throw std::logic_error("unlimited-svg: not implemented");
}
TensorView ModelFiles::Find(std::string_view) const {
  throw std::logic_error("unlimited-svg: not implemented");
}
bool ModelFiles::Contains(std::string_view) const {
  throw std::logic_error("unlimited-svg: not implemented");
}
TensorLookup ModelFiles::Lookup() const {
  throw std::logic_error("unlimited-svg: not implemented");
}
const std::string& ModelFiles::Identity() const {
  throw std::logic_error("unlimited-svg: not implemented");
}

}  // namespace unlimited_svg
