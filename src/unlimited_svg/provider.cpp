// Adapted from mecattaf/hy-memory-gufo-extension by its author; MIT in this
// repository.
#include <gufo/ext/registry.hpp>

#if defined(UNLIMITED_SVG_PROVIDER_RUNTIME)
#include <gufo/ext/generated/unlimited_svg_constants.hpp>
#include <gufo/ext/text.hpp>

#include "model_files.hpp"
#include "runner.hpp"

void unlimited_svg_provider_register(gufo::ext::Registry& registry) {
  registry.AddProvider(
      gufo::ext::generated::extension_unlimited_svg::kProvider_unlimited_svg);
  registry.AddTextProvider({
      .id = "unlimited-svg",
      .probe = &unlimited_svg::ProbeModel,
      .create = &unlimited_svg::CreateRunner,
  });
}
#else
void unlimited_svg_register(gufo::ext::Registry&) {}
#endif
