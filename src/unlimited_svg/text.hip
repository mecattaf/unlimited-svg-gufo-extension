// Stub written by the scaffold; package P4 replaces it.
#include <exception>
#include <stdexcept>

#include "text.hpp"
#include "text_internal.hpp"

namespace unlimited_svg {

struct TextDecoder::Impl {};

TextDecoder::TextDecoder(const TensorLookup&, native::Blas&, DecoderConfig) {
  throw std::logic_error("unlimited-svg: not implemented");
}
TextDecoder::~TextDecoder() = default;
// noexcept stubs cannot throw; they stop the process instead.
const DecoderConfig& TextDecoder::config() const noexcept { std::terminate(); }
std::size_t TextDecoder::ResidentBytes() const noexcept { std::terminate(); }
std::size_t TextDecoder::ScratchBytes() const noexcept { std::terminate(); }
std::size_t TextDecoder::ScratchBytesForRows(std::size_t, std::size_t) const {
  throw std::logic_error("unlimited-svg: not implemented");
}
void TextDecoder::Reserve(std::size_t, std::size_t) {
  throw std::logic_error("unlimited-svg: not implemented");
}
void* TextDecoder::Embed(const std::uint32_t*, std::size_t, hipStream_t) {
  throw std::logic_error("unlimited-svg: not implemented");
}
TextOutput TextDecoder::Forward(const void*, std::size_t, std::size_t, KvView,
                                bool, hipStream_t,
                                const std::function<bool()>&,
                                const StageObserver&) {
  throw std::logic_error("unlimited-svg: not implemented");
}
const float* TextDecoder::Project(const void*, std::size_t, hipStream_t) {
  throw std::logic_error("unlimited-svg: not implemented");
}

}  // namespace unlimited_svg
