// Position tables of plan section 3.2, built once at load on the host, as
// upstream deepencoder.py builds them (get_abs_pos_sam, get_rel_pos,
// get_abs_pos): BF16 widened to FP32, interpolated, rounded back to BF16.
//
// The interpolation is a port of PyTorch's CPU kernels at commit
// a8ec1f47c5b233927bf23f5cd8f68db3475af226 (aten/src/ATen/native/UpSample.h
// and cpu/UpSampleKernel.cpp; BSD-3-Clause, see third_party/pytorch-LICENSE):
// the antialias weights of _compute_indices_min_size_weights_aa with
// HelperInterpCubic::aa_filter, the separable horizontal-then-vertical
// passes, and the linear indices of compute_source_index_and_lambda. Torch
// compiles those kernels with multiply-add contraction and its results depend
// on it, so the fusions it performs are written out here with std::fma
// (tools/reference/fixtures_image.py states the same arithmetic in numpy and
// matched CPU torch 2.13.0 bit for bit on every element of the real tables).
#include "position_tables.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "bf16.hpp"
#include "model_config.hpp"

namespace unlimited_svg {
namespace {

std::size_t CheckedMul(std::size_t a, std::size_t b) {
  if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a)
    throw std::invalid_argument("unlimited-svg: interpolation size overflows");
  return a * b;
}

struct Taps {
  std::size_t first{};
  std::vector<float> weights;
};

// HelperInterpCubic::aa_filter<float> (A = -0.5): cubic_convolution1 below 1
// and cubic_convolution2 below 2, with each multiply-add fused as CPU torch
// runs them.
float AntialiasCubic(float x) {
  constexpr float a = -0.5F;
  x = std::fabs(x);
  if (x < 1.0F) {
    // ((A + 2) * x - (A + 3)) * x * x + 1
    const float inner = std::fma(a + 2.0F, x, -(a + 3.0F));
    return std::fma(inner * x, x, 1.0F);
  }
  if (x < 2.0F) {
    // ((A * x - 5 * A) * x + 8 * A) * x - 4 * A
    float inner = std::fma(a, x, -(5.0F * a));
    inner = std::fma(inner, x, 8.0F * a);
    return std::fma(inner, x, -(4.0F * a));
  }
  return 0.0F;
}

// _compute_indices_min_size_weights_aa for float, align_corners=False and no
// scale factor; the double promotions of the C++ source are kept.
std::vector<Taps> AntialiasTaps(std::size_t input, std::size_t output) {
  constexpr int kInterpSize = 4;
  const float scale = static_cast<float>(input) / static_cast<float>(output);
  const float support = scale >= 1.0F
                            ? static_cast<float>((kInterpSize * 0.5) * scale)
                            : static_cast<float>(kInterpSize * 0.5);
  const auto max_taps = static_cast<std::int64_t>(std::ceil(support)) * 2 + 1;
  const float invscale = scale >= 1.0F ? static_cast<float>(1.0 / scale) : 1.0F;
  std::vector<Taps> result(output);
  for (std::size_t i = 0; i < output; ++i) {
    const float center =
        static_cast<float>(scale * (static_cast<double>(i) + 0.5));
    const auto xmin = std::max<std::int64_t>(
        static_cast<std::int64_t>(static_cast<double>(center - support) + 0.5),
        0);
    auto xsize =
        std::min<std::int64_t>(static_cast<std::int64_t>(
                                   static_cast<double>(center + support) + 0.5),
                               static_cast<std::int64_t>(input)) -
        xmin;
    xsize = std::clamp<std::int64_t>(xsize, 0, max_taps);
    if (xsize == 0)
      throw std::logic_error("unlimited-svg: empty interpolation window");
    auto& taps = result[i];
    taps.first = static_cast<std::size_t>(xmin);
    taps.weights.reserve(static_cast<std::size_t>(xsize));
    float total = 0.0F;
    for (std::int64_t j = 0; j < xsize; ++j) {
      const float argument = static_cast<float>(
          (static_cast<double>(static_cast<float>(j + xmin) - center) + 0.5) *
          static_cast<double>(invscale));
      const float w = AntialiasCubic(argument);
      taps.weights.push_back(w);
      total += w;
    }
    if (total != 0.0F)
      for (auto& w : taps.weights)
        w /= total;
  }
  return result;
}

// interpolate_separable_1d: out = in[first] * w0, then
// out = fma(in[first + k], wk, out) in tap order, for `count` elements whose
// taps lie `tap_stride` apart.
void Accumulate(const Taps& taps, const float* base, std::size_t tap_stride,
                float* out, std::size_t count) {
  const float* first = base + taps.first * tap_stride;
  const float w0 = taps.weights[0];
  for (std::size_t e = 0; e < count; ++e)
    out[e] = first[e] * w0;
  for (std::size_t k = 1; k < taps.weights.size(); ++k) {
    const float* in = first + k * tap_stride;
    const float w = taps.weights[k];
    for (std::size_t e = 0; e < count; ++e)
      out[e] = std::fma(in[e], w, out[e]);
  }
}

std::string ShapeText(std::span<const std::uint64_t> shape) {
  std::string text = "[";
  for (std::size_t i = 0; i < shape.size(); ++i)
    text += (i ? ", " : "") + std::to_string(shape[i]);
  return text + "]";
}

// The tensor's BF16 payload widened to FP32, after checking dtype and shape.
std::vector<float> WidenBf16(const TensorLookup& tensors, std::string_view name,
                             std::span<const std::uint64_t> shape) {
  const TensorView view = tensors(name);
  std::size_t elements = 1;
  for (const auto dimension : shape)
    elements = CheckedMul(elements, static_cast<std::size_t>(dimension));
  if (view.dtype != gufo::safetensors::Dtype::kBF16 ||
      !std::equal(view.shape.begin(), view.shape.end(), shape.begin(),
                  shape.end()) ||
      view.bytes.size() != CheckedMul(elements, 2))
    throw std::runtime_error("unlimited-svg: tensor " + std::string(name) +
                             " must be BF16 " + ShapeText(shape) + ", found " +
                             std::string(gufo::safetensors::Name(view.dtype)) +
                             " " + ShapeText(view.shape) + " with " +
                             std::to_string(view.bytes.size()) + " bytes");
  std::vector<float> values(elements);
  for (std::size_t i = 0; i < elements; ++i) {
    const auto low = std::to_integer<std::uint16_t>(view.bytes[2 * i]);
    const auto high = std::to_integer<std::uint16_t>(view.bytes[2 * i + 1]);
    values[i] = Bf16ToFloat(static_cast<std::uint16_t>(low | (high << 8)));
  }
  return values;
}

std::vector<std::uint16_t> RoundAll(std::span<const float> values) {
  std::vector<std::uint16_t> bits(values.size());
  std::transform(values.begin(), values.end(), bits.begin(),
                 [](float value) { return RoundToBf16(value); });
  return bits;
}

}  // namespace

std::vector<float> ResizeBicubicAntialias(std::span<const float> source,
                                          std::size_t source_height,
                                          std::size_t source_width,
                                          std::size_t channels,
                                          std::size_t height,
                                          std::size_t width) {
  if (source_height == 0 || source_width == 0 || channels == 0 || height == 0 ||
      width == 0)
    throw std::invalid_argument(
        "unlimited-svg: interpolation sizes must be positive");
  if (source.size() !=
      CheckedMul(CheckedMul(source_height, source_width), channels))
    throw std::invalid_argument(
        "unlimited-svg: the interpolation source does not match its size");
  (void)CheckedMul(CheckedMul(height, width), channels);

  // Width first (the contiguous spatial dimension), then height, as
  // upsample_separable_Nd_kernel_impl; an unchanged side is not resampled.
  std::vector<float> current(source.begin(), source.end());
  std::size_t current_width = source_width;
  if (width != source_width) {
    const auto taps = AntialiasTaps(source_width, width);
    std::vector<float> next(
        CheckedMul(CheckedMul(source_height, width), channels));
    for (std::size_t y = 0; y < source_height; ++y) {
      const float* row = current.data() + y * source_width * channels;
      float* out = next.data() + y * width * channels;
      for (std::size_t x = 0; x < width; ++x) {
        if (taps[x].first + taps[x].weights.size() > source_width)
          throw std::logic_error(
              "unlimited-svg: interpolation window overflows");
        Accumulate(taps[x], row, channels, out + x * channels, channels);
      }
    }
    current = std::move(next);
    current_width = width;
  }
  if (height != source_height) {
    const auto taps = AntialiasTaps(source_height, height);
    const std::size_t row = current_width * channels;
    std::vector<float> next(CheckedMul(height, row));
    for (std::size_t y = 0; y < height; ++y) {
      if (taps[y].first + taps[y].weights.size() > source_height)
        throw std::logic_error("unlimited-svg: interpolation window overflows");
      Accumulate(taps[y], current.data(), row, next.data() + y * row, row);
    }
    current = std::move(next);
  }
  return current;
}

std::vector<float> InterpolateLinear(std::span<const float> table,
                                     std::size_t length, std::size_t channels,
                                     std::size_t new_length) {
  if (length == 0 || channels == 0 || new_length == 0)
    throw std::invalid_argument(
        "unlimited-svg: interpolation sizes must be positive");
  if (table.size() != CheckedMul(length, channels))
    throw std::invalid_argument(
        "unlimited-svg: the interpolation table does not match its size");
  if (new_length == length)
    return std::vector<float>(table.begin(), table.end());
  std::vector<float> result(CheckedMul(new_length, channels));
  // area_pixel_compute_scale<float> without a scale factor.
  const float scale =
      static_cast<float>(length) / static_cast<float>(new_length);
  const auto last = static_cast<std::int64_t>(length) - 1;
  for (std::size_t i = 0; i < new_length; ++i) {
    // area_pixel_compute_source_index: scale * (i + 0.5) - 0.5, fused.
    float real = std::fma(scale, static_cast<float>(i) + 0.5F, -0.5F);
    if (real < 0.0F)
      real = 0.0F;
    // guard_index_and_lambda and compute_source_index_and_lambda.
    const auto index0 = std::min<std::int64_t>(
        static_cast<std::int64_t>(std::floor(real)), last);
    const float lambda1 =
        std::min(std::max(real - static_cast<float>(index0), 0.0F), 1.0F);
    const auto index1 = index0 + (index0 < last ? 1 : 0);
    const float lambda0 = 1.0F - lambda1;
    const float* t0 =
        table.data() + static_cast<std::size_t>(index0) * channels;
    const float* t1 =
        table.data() + static_cast<std::size_t>(index1) * channels;
    float* out = result.data() + i * channels;
    // t0 * w0 + t1 * w1, with the first product fused.
    for (std::size_t c = 0; c < channels; ++c)
      out[c] = std::fma(t0[c], lambda0, t1[c] * lambda1);
  }
  return result;
}

VisionTablesFloat BuildVisionTablesFloat(const TensorLookup& tensors) {
  const SamConfig sam;
  const ClipConfig clip;
  const std::size_t native_length = 2 * sam.native_grid - 1;  // 127
  const std::size_t length = 2 * sam.grid - 1;                // 255
  const std::size_t native_rows =
      clip.native_grid * clip.native_grid + 1;  // 257

  // Every source is read and checked before any table is computed.
  const std::array<std::uint64_t, 4> sam_shape{1, sam.native_grid,
                                               sam.native_grid, sam.width};
  const auto sam_source =
      WidenBf16(tensors, "model.sam_model.pos_embed", sam_shape);
  const std::array<std::uint64_t, 2> rel_shape{native_length, sam.head_dim};
  std::array<std::vector<float>, 4> rel_h;
  std::array<std::vector<float>, 4> rel_w;
  for (std::size_t i = 0; i < sam.global_blocks.size(); ++i) {
    const std::string prefix = "model.sam_model.blocks." +
                               std::to_string(sam.global_blocks[i]) +
                               ".attn.rel_pos_";
    rel_h[i] = WidenBf16(tensors, prefix + "h", rel_shape);
    rel_w[i] = WidenBf16(tensors, prefix + "w", rel_shape);
  }
  const std::array<std::uint64_t, 2> clip_shape{native_rows, clip.width};
  const auto clip_source = WidenBf16(
      tensors, "model.vision_model.embeddings.position_embedding.weight",
      clip_shape);

  VisionTablesFloat tables;
  // get_abs_pos_sam: [1, 64, 64, 768] NHWC, antialiased bicubic to 128x128.
  tables.sam_positions =
      ResizeBicubicAntialias(sam_source, sam.native_grid, sam.native_grid,
                             sam.width, sam.grid, sam.grid);

  // get_rel_pos for the global blocks: [127, 64] linearly to [255, 64].
  for (std::size_t i = 0; i < sam.global_blocks.size(); ++i) {
    tables.global_rel_h[i] =
        InterpolateLinear(rel_h[i], native_length, sam.head_dim, length);
    tables.global_rel_w[i] =
        InterpolateLinear(rel_w[i], native_length, sam.head_dim, length);
  }

  // get_abs_pos: row 0 (the class position) unchanged; rows 1..256 as a
  // 16x16 grid, antialiased bicubic to 32x32.
  const auto grid = ResizeBicubicAntialias(
      std::span<const float>(clip_source).subspan(clip.width), clip.native_grid,
      clip.native_grid, clip.width, clip.grid, clip.grid);
  tables.clip_positions.reserve(CheckedMul(clip.tokens, clip.width));
  tables.clip_positions.insert(tables.clip_positions.end(), clip_source.begin(),
                               clip_source.begin() + static_cast<std::ptrdiff_t>(clip.width));
  tables.clip_positions.insert(tables.clip_positions.end(), grid.begin(),
                               grid.end());
  return tables;
}

// The bf16 tables: every FP32 value rounded once (row 0 of the CLIP table is
// a widened bf16 value, so its rounding is exact).
VisionTables BuildVisionTables(const TensorLookup& tensors) {
  const auto source = BuildVisionTablesFloat(tensors);
  VisionTables tables;
  tables.sam_positions = RoundAll(source.sam_positions);
  for (std::size_t i = 0; i < source.global_rel_h.size(); ++i) {
    tables.global_rel_h[i] = RoundAll(source.global_rel_h[i]);
    tables.global_rel_w[i] = RoundAll(source.global_rel_w[i]);
  }
  tables.clip_positions = RoundAll(source.clip_positions);
  return tables;
}

}  // namespace unlimited_svg
