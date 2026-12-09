// Adapted from mecattaf/hy-memory-gufo-extension by its author; MIT in this
// repository.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <gufo/ext/safetensors.hpp>
#include <span>
#include <string_view>
#include <vector>

namespace unlimited_svg {

// Borrowed immutable payload. The model's TensorSource owns its mappings for
// longer than every consumer of this view, including asynchronous uploads.
struct TensorView {
  gufo::safetensors::Dtype dtype{};
  std::vector<std::uint64_t> shape;
  std::span<const std::byte> bytes;
};

// A missing name throws; dimensions and types are checked by each consumer.
using TensorLookup = std::function<TensorView(std::string_view)>;

// Element type of an observed stage (see the stage names below).
enum class StageDtype { kBf16, kFloat32, kUint32, kUint8 };

// Called after each named stage when set; it must cost nothing when unset.
// `values` is a device pointer, valid only during the call. The data is
// `rows` x `width` elements of `dtype`, row-major and dense.
//
// Stage names are part of the interface (the probe and compare_stages.py
// rely on them):
//   vision:  pixels (uint8, 2048*2048 rows x 3), sam.patch_embed,
//            sam.pos_added, sam.block.0 .. sam.block.11, sam.neck, sam.net_2,
//            sam_out (1024 x 1024), clip.embeddings, clip.layer.0 ..
//            clip.layer.23, clip_out (float32, 1025 x 1024),
//            projected (1024 x 1280), image_rows (1057 x 1280)
//   decoder: input_embeds (rows x 1280), layer.<N>.attn_out,
//            layer.<N>.router.experts (uint32, rows x 6),
//            layer.<N>.router.weights (float32, rows x 6), layer.<N>.mlp_out,
//            layer.<N>.out, final_norm, logits (float32, 1 x 129280)
// Stages are bf16 unless marked otherwise.
using StageObserver = std::function<void(std::string_view stage,
                                         const void* values, std::size_t rows,
                                         std::size_t width, StageDtype dtype)>;

}  // namespace unlimited_svg
