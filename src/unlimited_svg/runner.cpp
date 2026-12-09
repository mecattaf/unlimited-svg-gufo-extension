// Stub written by the scaffold; package P5 replaces it.
#include "runner.hpp"

#include <gufo/ext/experimental/admission_query.hpp>
#include <stdexcept>

#include "session.hpp"

namespace unlimited_svg {

gufo::sampling::TextSamplingDefaults SamplingDefaults() {
  throw std::logic_error("unlimited-svg: not implemented");
}
// Documented never to throw: the stub reports the failure through `error`.
std::shared_ptr<gufo::ext::TextModelRunner> CreateRunner(
    const gufo::ext::TextRunnerOptions&, std::string* error) {
  if (error)
    *error = "unlimited-svg: not implemented";
  return nullptr;
}

}  // namespace unlimited_svg
