#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "tensor.hpp"

namespace unlimited_svg {

// NHWC FP32 in ([source_height][source_width][channels]), NHWC FP32 out
// ([height][width][channels]); torch F.interpolate(mode="bicubic",
// antialias=True, align_corners=False) on the NCHW view.
std::vector<float> ResizeBicubicAntialias(std::span<const float> source,
                                          std::size_t source_height,
                                          std::size_t source_width,
                                          std::size_t channels,
                                          std::size_t height,
                                          std::size_t width);
// [length][channels] FP32 in and out; torch F.interpolate(mode="linear",
// align_corners=False) along the length axis.
std::vector<float> InterpolateLinear(std::span<const float> table,
                                     std::size_t length, std::size_t channels,
                                     std::size_t new_length);

// Host tables of section 3.2, as BF16 bit patterns, built once at load.
struct VisionTables {
  std::vector<std::uint16_t> sam_positions;  // [16384][768] bf16
  std::array<std::vector<std::uint16_t>, 4> global_rel_h,
      global_rel_w;                           // [255][64] bf16
  std::vector<std::uint16_t> clip_positions;  // [1025][1024] bf16
};
// The same tables before the final rounding: FP32, what the reference's
// interpolations return when the model runs in FP32 (model.float(); plan 10
// N1). The BF16 tables are exactly these values rounded to nearest even.
struct VisionTablesFloat {
  std::vector<float> sam_positions;                              // [16384][768]
  std::array<std::vector<float>, 4> global_rel_h, global_rel_w;  // [255][64]
  std::vector<float> clip_positions;                             // [1025][1024]
};
VisionTablesFloat BuildVisionTablesFloat(const TensorLookup& tensors);
// Reads the four source tensors through `tensors` and builds every table of
// section 3.2. Index i of global_rel_h/w belongs to SamConfig::global_blocks[i]
// (blocks 2, 5, 8, 11). Throws std::runtime_error naming the tensor on a dtype
// or shape mismatch.
VisionTables BuildVisionTables(const TensorLookup& tensors);

}  // namespace unlimited_svg
