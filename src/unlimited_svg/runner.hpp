// Adapted from mecattaf/hy-memory-gufo-extension by its author; MIT in this
// repository.
#pragma once

#include <gufo/ext/text.hpp>
#include <memory>
#include <string>

namespace unlimited_svg {
// The same values for every thinking mode: temperature kDefaultTemperature
// (generation.hpp; 0, greedy), top_k 0, top_p 1, min_p 0, repeat penalty 1.
// (TextSamplingDefaults lives in namespace gufo::sampling at Gufo v0.41.0.)
gufo::sampling::TextSamplingDefaults SamplingDefaults();
// Never throws: on failure returns nullptr with *error set (when error is not
// null).
std::shared_ptr<gufo::ext::TextModelRunner> CreateRunner(
    const gufo::ext::TextRunnerOptions& options, std::string* error);
}  // namespace unlimited_svg
