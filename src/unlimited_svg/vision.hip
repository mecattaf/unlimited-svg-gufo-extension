// VisionEncoder: SAM ViT-B at 2048, CLIP-L on SAM features, projector and
// image-row layout (plan sections 3.2 to 3.5; upstream deepencoder.py and
// modeling_unlimitedsvg.py). Weight checks follow
// mecattaf/hy-memory-gufo-extension text_internal.hpp by its author; MIT in
// this repository.
//
// Not bit-identical to the reference: every GEMM is a hipBLASLt call and the
// attention is unfused (scores in FP32, bias softmax, BF16 probabilities,
// BF16 apply). The rounding points are those of the reference under BF16
// autocast, step by step as section 3 lists them.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "bf16.hpp"
#include "position_tables.hpp"
#include "vision.hpp"
#include "vision_ops.hpp"

namespace unlimited_svg {
namespace {

using native::DeviceBuffer;
using Bf16 = std::uint16_t;

// Global-attention query rows per score chunk (3.3; 12 x 1024 x 16384 FP32
// scores = 768 MiB).
constexpr std::size_t kGlobalChunkRows = 1024;

std::size_t Multiply(std::size_t a, std::size_t b) {
  if (b && a > std::numeric_limits<std::size_t>::max() / b)
    throw std::overflow_error("unlimited-svg: vision size overflows");
  return a * b;
}
std::size_t Sum(std::size_t a, std::size_t b) {
  if (a > std::numeric_limits<std::size_t>::max() - b)
    throw std::overflow_error("unlimited-svg: vision size overflows");
  return a + b;
}

std::string ShapeText(std::span<const std::uint64_t> shape) {
  std::string text = "[";
  for (std::size_t i = 0; i < shape.size(); ++i)
    text += (i ? "," : "") + std::to_string(shape[i]);
  return text + "]";
}

// The tensor `name`, checked for dtype BF16, the exact shape and the exact
// byte size before anything reads it.
TensorView Require(const TensorLookup& tensors, const std::string& name,
                   std::initializer_list<std::uint64_t> shape) {
  auto tensor = tensors(name);
  std::size_t elements = 1;
  for (const auto dimension : shape)
    elements = Multiply(elements, static_cast<std::size_t>(dimension));
  const auto bytes = Multiply(elements, sizeof(Bf16));
  const std::vector<std::uint64_t> expected(shape);
  if (tensor.dtype != gufo::safetensors::Dtype::kBF16 ||
      tensor.shape != expected || tensor.bytes.size() != bytes)
    throw std::runtime_error(
        "unlimited-svg: tensor " + name + " is " +
        (tensor.dtype == gufo::safetensors::Dtype::kBF16 ? "BF16"
                                                         : "not BF16") +
        " " + ShapeText(tensor.shape) + " of " +
        std::to_string(tensor.bytes.size()) + " bytes; expected BF16 " +
        ShapeText(expected) + " of " + std::to_string(bytes) + " bytes");
  return tensor;
}

// Pointer to element `offset` of a bf16 device buffer.
Bf16* At(DeviceBuffer& buffer, std::size_t offset) {
  return static_cast<Bf16*>(buffer.data()) + offset;
}

}  // namespace

struct VisionEncoder::Impl {
  struct SamBlockWeights {
    bool global = false;
    DeviceBuffer norm1_weight, norm1_bias, norm2_weight, norm2_bias;
    DeviceBuffer qkv_weight, qkv_bias, proj_weight, proj_bias;
    // [27][64] as stored (window blocks) or [255][64] interpolated (global).
    DeviceBuffer rel_h, rel_w;
    DeviceBuffer lin1_weight, lin1_bias, lin2_weight, lin2_bias;
  };
  struct ClipLayerWeights {
    DeviceBuffer norm1_weight, norm1_bias, norm2_weight, norm2_bias;
    DeviceBuffer qkv_weight, qkv_bias, out_weight, out_bias;
    DeviceBuffer fc1_weight, fc1_bias, fc2_weight, fc2_bias;
  };

  native::Blas& blas;
  const VisionPrecision precision;
  const bool fp32 = precision == VisionPrecision::kFloat32;
  const SamConfig sam{};
  const ClipConfig clip{};
  const std::size_t hidden = DecoderConfig{}.hidden;  // projector output, 1280

  // Derived geometry (constants of the checkpoint; see model_config.hpp).
  const std::size_t tokens = sam.grid * sam.grid;           // 16384
  const std::size_t window_area = sam.window * sam.window;  // 196
  const std::size_t window_count =
      sam.windows_per_side * sam.windows_per_side;               // 100
  const std::size_t window_tokens = window_count * window_area;  // 19600
  const std::size_t qkv_width = 3 * sam.width;                   // 2304
  const std::size_t neck_grid = sam.grid;                        // 128
  const std::size_t net2_grid = sam.grid / 2;                    // 64
  const std::size_t out_grid = sam.grid / 4;                     // 32
  const std::size_t out_tokens = out_grid * out_grid;            // 1024
  const std::size_t clip_qkv_width = 3 * clip.width;             // 3072
  const std::size_t feature_width = clip.width + sam.down2;      // 2048

  std::size_t resident_bytes = 0;
  std::size_t scratch_bytes = 0;

  // Resident: weights and tables.
  DeviceBuffer lut;  // 256 bf16: the pixel transform of 3.1
  DeviceBuffer patch_weight, patch_bias, sam_positions;
  std::vector<SamBlockWeights> blocks;
  DeviceBuffer neck0, neck1_weight, neck1_bias, neck2, neck3_weight, neck3_bias,
      net2_weight, net3_weight;
  DeviceBuffer class_embedding, clip_positions, pre_norm_weight, pre_norm_bias;
  std::vector<ClipLayerWeights> layers;
  DeviceBuffer projector_weight, projector_bias;
  DeviceBuffer newline_rows;  // [kGrid][hidden]: model.image_newline repeated
  DeviceBuffer separator;     // [hidden]: model.view_seperator

  // Scratch, allocated once here and reused by every Encode.
  DeviceBuffer pixels;        // u8 [2048*2048*3]
  DeviceBuffer sam_x;         // bf16 [16384][768] residual stream
  DeviceBuffer sam_norm;      // bf16 [16384][768] patches, norms, unpartitioned
  DeviceBuffer windows;       // bf16 [19600][768] window-partitioned norm1
  DeviceBuffer qkv;           // bf16 [19600][2304] (CLIP: [1025][3072])
  DeviceBuffer attention;     // bf16 [19600][768] (CLIP: [1025][1024])
  DeviceBuffer projection;    // bf16 [19600][768] (CLIP: [1025][1024])
  DeviceBuffer hidden_rows;   // bf16 MLP hidden and im2col columns
  DeviceBuffer rel_h, rel_w;  // bf16 head-major relative-position terms
  DeviceBuffer scores;        // FP32 attention scores
  DeviceBuffer probabilities;    // bf16 attention probabilities
  DeviceBuffer neck_a, neck_b;   // bf16 [16384][256]
  DeviceBuffer net2;             // bf16 [4096][512]
  DeviceBuffer sam_out;          // bf16 [1024][1024]
  DeviceBuffer clip_embeddings;  // bf16 [1025][1024]
  DeviceBuffer clip_x;           // FP32 [1025][1024] residual stream
  DeviceBuffer clip_norm;        // bf16 [1025][1024]
  DeviceBuffer features;         // bf16 [1024][2048]
  DeviceBuffer projected;        // bf16 [1024][1280]
  DeviceBuffer image_rows;       // bf16 [1057][1280]

  // fp32 mode only (plan 10 N1): FP32 GEMMs, the widened weight of the
  // current GEMM, and FP32 scratch in the shapes of the bf16 buffers above.
  // The softmax runs in place on the scores, so there is no probability
  // buffer.
  struct FloatScratch {
    native::FloatBlas blas;
    DeviceBuffer weight;
    DeviceBuffer sam_x, sam_norm, windows, qkv, attention, projection,
        hidden_rows, rel_h, rel_w, scores, neck_a, neck_b, net2, sam_out,
        clip_embeddings, clip_x, clip_norm, features, projected, image_rows;
  };
  std::unique_ptr<FloatScratch> f;

  Impl(const TensorLookup& tensors, native::Blas& blas_,
       VisionPrecision precision_)
      : blas(blas_), precision(precision_) {
    if (precision != VisionPrecision::kBf16 &&
        precision != VisionPrecision::kFloat32)
      throw std::invalid_argument("unlimited-svg: unknown vision precision");
    CheckGeometry();
    LoadSam(tensors);
    LoadClip(tensors);
    LoadProjector(tensors);
    if (fp32)
      AllocateFloatScratch();
    else
      AllocateScratch();
  }

  void CheckGeometry() const {
    if (sam.width != sam.heads * sam.head_dim ||
        clip.width != clip.heads * clip.head_dim ||
        sam.windows_per_side * sam.window < sam.grid ||
        sam.padded_grid != sam.windows_per_side * sam.window ||
        kImageSide != sam.grid * sam.patch || sam.grid % 4 != 0 ||
        out_grid != clip.grid || clip.tokens != out_tokens + 1 ||
        sam.down2 != clip.width || out_tokens != kGrid * kGrid ||
        tokens % kGlobalChunkRows != 0)
      throw std::logic_error("unlimited-svg: inconsistent vision geometry");
  }

  DeviceBuffer Load(const TensorLookup& tensors, const std::string& name,
                    std::initializer_list<std::uint64_t> shape) {
    const auto tensor = Require(tensors, name, shape);
    DeviceBuffer buffer;
    buffer.Upload(tensor.bytes);
    resident_bytes = Sum(resident_bytes, buffer.size());
    return buffer;
  }
  DeviceBuffer UploadBits(std::span<const std::uint16_t> bits,
                          std::size_t expected, const char* what) {
    if (bits.size() != expected)
      throw std::runtime_error(std::string("unlimited-svg: ") + what + " has " +
                               std::to_string(bits.size()) +
                               " values, expected " + std::to_string(expected));
    DeviceBuffer buffer;
    buffer.Upload(std::as_bytes(bits));
    resident_bytes = Sum(resident_bytes, buffer.size());
    return buffer;
  }
  // fp32 mode: FP32 values, or a BF16 tensor widened exactly on the host.
  DeviceBuffer UploadFloats(std::span<const float> values,
                            std::size_t expected, const char* what) {
    if (values.size() != expected)
      throw std::runtime_error(std::string("unlimited-svg: ") + what + " has " +
                               std::to_string(values.size()) +
                               " values, expected " + std::to_string(expected));
    DeviceBuffer buffer;
    buffer.Upload(std::as_bytes(values));
    resident_bytes = Sum(resident_bytes, buffer.size());
    return buffer;
  }
  static std::vector<float> Widen(const TensorView& tensor) {
    std::vector<float> values(tensor.bytes.size() / sizeof(Bf16));
    for (std::size_t i = 0; i < values.size(); ++i) {
      Bf16 bits;
      std::memcpy(&bits, tensor.bytes.data() + i * sizeof(Bf16), sizeof(bits));
      values[i] = Bf16ToFloat(bits);
    }
    return values;
  }
  DeviceBuffer LoadWidened(const TensorLookup& tensors, const std::string& name,
                           std::initializer_list<std::uint64_t> shape) {
    const auto values = Widen(Require(tensors, name, shape));
    return UploadFloats(values, values.size(), name.c_str());
  }
  DeviceBuffer Allocate(std::size_t elements, std::size_t element_bytes) {
    DeviceBuffer buffer(Multiply(elements, element_bytes));
    scratch_bytes = Sum(scratch_bytes, buffer.size());
    return buffer;
  }

  void LoadSam(const TensorLookup& tensors) {
    // lut[v] = bf16((float(v) / 255 - 0.5) / 0.5): ToTensor, Normalize(0.5,
    // 0.5) and .to(bfloat16), all FP32 in that order (127 -> 0xbb81).
    std::array<std::uint16_t, 256> table{};
    for (std::size_t v = 0; v < table.size(); ++v)
      table[v] = RoundToBf16((static_cast<float>(v) / 255.F - 0.5F) / 0.5F);
    lut = UploadBits(table, 256, "the pixel table");

    const std::string p = "model.sam_model.";
    const auto width = sam.width;
    // [768][3][16][16] is already the [768][768] matrix whose columns follow
    // Patchify's c*256 + kh*16 + kw order.
    patch_weight = Load(tensors, p + "patch_embed.proj.weight",
                        {width, 3, sam.patch, sam.patch});
    patch_bias = Load(tensors, p + "patch_embed.proj.bias", {width});

    // bf16: the tables of section 3.2 rounded to BF16 (0.1.0). fp32: the
    // same tables before rounding, and the window tables widened.
    std::optional<VisionTables> tables;
    std::optional<VisionTablesFloat> float_tables;
    if (fp32) {
      float_tables = BuildVisionTablesFloat(tensors);
      sam_positions =
          UploadFloats(float_tables->sam_positions, Multiply(tokens, width),
                       "the FP32 SAM position table");
    } else {
      tables = BuildVisionTables(tensors);
      sam_positions = UploadBits(tables->sam_positions, Multiply(tokens, width),
                                 "the SAM position table");
    }

    const auto window_table = 2 * sam.window - 1;  // 27
    const auto global_table = 2 * sam.grid - 1;    // 255
    blocks.reserve(sam.layers);
    for (std::size_t i = 0; i < sam.layers; ++i) {
      const auto b = p + "blocks." + std::to_string(i) + ".";
      SamBlockWeights w;
      const auto global =
          std::find(sam.global_blocks.begin(), sam.global_blocks.end(), i);
      w.global = global != sam.global_blocks.end();
      w.norm1_weight = Load(tensors, b + "norm1.weight", {width});
      w.norm1_bias = Load(tensors, b + "norm1.bias", {width});
      w.qkv_weight = Load(tensors, b + "attn.qkv.weight", {qkv_width, width});
      w.qkv_bias = Load(tensors, b + "attn.qkv.bias", {qkv_width});
      w.proj_weight = Load(tensors, b + "attn.proj.weight", {width, width});
      w.proj_bias = Load(tensors, b + "attn.proj.bias", {width});
      if (w.global && fp32) {
        const auto slot =
            static_cast<std::size_t>(global - sam.global_blocks.begin());
        w.rel_h = UploadFloats(float_tables->global_rel_h[slot],
                               Multiply(global_table, sam.head_dim),
                               "a global FP32 rel_pos_h table");
        w.rel_w = UploadFloats(float_tables->global_rel_w[slot],
                               Multiply(global_table, sam.head_dim),
                               "a global FP32 rel_pos_w table");
      } else if (w.global) {
        const auto slot =
            static_cast<std::size_t>(global - sam.global_blocks.begin());
        w.rel_h = UploadBits(tables->global_rel_h[slot],
                             Multiply(global_table, sam.head_dim),
                             "a global rel_pos_h table");
        w.rel_w = UploadBits(tables->global_rel_w[slot],
                             Multiply(global_table, sam.head_dim),
                             "a global rel_pos_w table");
      } else if (fp32) {
        w.rel_h = LoadWidened(tensors, b + "attn.rel_pos_h",
                              {window_table, sam.head_dim});
        w.rel_w = LoadWidened(tensors, b + "attn.rel_pos_w",
                              {window_table, sam.head_dim});
      } else {
        w.rel_h =
            Load(tensors, b + "attn.rel_pos_h", {window_table, sam.head_dim});
        w.rel_w =
            Load(tensors, b + "attn.rel_pos_w", {window_table, sam.head_dim});
      }
      w.norm2_weight = Load(tensors, b + "norm2.weight", {width});
      w.norm2_bias = Load(tensors, b + "norm2.bias", {width});
      w.lin1_weight = Load(tensors, b + "mlp.lin1.weight", {sam.mlp, width});
      w.lin1_bias = Load(tensors, b + "mlp.lin1.bias", {sam.mlp});
      w.lin2_weight = Load(tensors, b + "mlp.lin2.weight", {width, sam.mlp});
      w.lin2_bias = Load(tensors, b + "mlp.lin2.bias", {width});
      blocks.push_back(std::move(w));
    }

    neck0 = Load(tensors, p + "neck.0.weight", {sam.neck, width, 1, 1});
    neck1_weight = Load(tensors, p + "neck.1.weight", {sam.neck});
    neck1_bias = Load(tensors, p + "neck.1.bias", {sam.neck});
    neck2 = Load(tensors, p + "neck.2.weight", {sam.neck, sam.neck, 3, 3});
    neck3_weight = Load(tensors, p + "neck.3.weight", {sam.neck});
    neck3_bias = Load(tensors, p + "neck.3.bias", {sam.neck});
    net2_weight =
        Load(tensors, p + "net_2.weight", {sam.down1, sam.neck, 3, 3});
    net3_weight =
        Load(tensors, p + "net_3.weight", {sam.down2, sam.down1, 3, 3});

    // The CLIP position table comes from the same BuildVisionTables call.
    if (fp32)
      clip_positions = UploadFloats(float_tables->clip_positions,
                                    Multiply(clip.tokens, clip.width),
                                    "the FP32 CLIP position table");
    else
      clip_positions =
          UploadBits(tables->clip_positions, Multiply(clip.tokens, clip.width),
                     "the CLIP position table");
  }

  void LoadClip(const TensorLookup& tensors) {
    const std::string p = "model.vision_model.";
    const auto width = clip.width;
    // embeddings.patch_embedding.weight is unused by the reference (CLIP
    // takes SAM's features as its patch embeddings) and is not uploaded.
    class_embedding =
        fp32 ? LoadWidened(tensors, p + "embeddings.class_embedding", {width})
             : Load(tensors, p + "embeddings.class_embedding", {width});
    pre_norm_weight = Load(tensors, p + "pre_layrnorm.weight", {width});
    pre_norm_bias = Load(tensors, p + "pre_layrnorm.bias", {width});
    layers.reserve(clip.layers);
    for (std::size_t i = 0; i < clip.layers; ++i) {
      const auto l = p + "transformer.layers." + std::to_string(i) + ".";
      ClipLayerWeights w;
      w.norm1_weight = Load(tensors, l + "layer_norm1.weight", {width});
      w.norm1_bias = Load(tensors, l + "layer_norm1.bias", {width});
      w.qkv_weight = Load(tensors, l + "self_attn.qkv_proj.weight",
                          {clip_qkv_width, width});
      w.qkv_bias =
          Load(tensors, l + "self_attn.qkv_proj.bias", {clip_qkv_width});
      w.out_weight =
          Load(tensors, l + "self_attn.out_proj.weight", {width, width});
      w.out_bias = Load(tensors, l + "self_attn.out_proj.bias", {width});
      w.norm2_weight = Load(tensors, l + "layer_norm2.weight", {width});
      w.norm2_bias = Load(tensors, l + "layer_norm2.bias", {width});
      w.fc1_weight = Load(tensors, l + "mlp.fc1.weight", {clip.mlp, width});
      w.fc1_bias = Load(tensors, l + "mlp.fc1.bias", {clip.mlp});
      w.fc2_weight = Load(tensors, l + "mlp.fc2.weight", {width, clip.mlp});
      w.fc2_bias = Load(tensors, l + "mlp.fc2.bias", {width});
      layers.push_back(std::move(w));
    }
  }

  void LoadProjector(const TensorLookup& tensors) {
    projector_weight =
        Load(tensors, "model.projector.layers.weight", {hidden, feature_width});
    projector_bias = Load(tensors, "model.projector.layers.bias", {hidden});
    // model.image_newline closes each of the kGrid rows; it is repeated here
    // so that one strided copy places all of them.
    const auto newline = Require(tensors, "model.image_newline", {hidden});
    if (fp32) {
      const auto row = Widen(newline);
      std::vector<float> rows;
      rows.reserve(Multiply(kGrid, row.size()));
      for (std::size_t r = 0; r < kGrid; ++r)
        rows.insert(rows.end(), row.begin(), row.end());
      newline_rows =
          UploadFloats(rows, Multiply(kGrid, hidden), "the FP32 newline rows");
      separator = LoadWidened(tensors, "model.view_seperator", {hidden});
      return;
    }
    std::vector<std::byte> repeated(Multiply(kGrid, newline.bytes.size()));
    for (std::size_t r = 0; r < kGrid; ++r)
      std::copy(newline.bytes.begin(), newline.bytes.end(),
                repeated.begin() +
                    static_cast<std::ptrdiff_t>(r * newline.bytes.size()));
    newline_rows.Upload(repeated);
    resident_bytes = Sum(resident_bytes, newline_rows.size());
    // Upstream spells it "seperator".
    separator = Load(tensors, "model.view_seperator", {hidden});
  }

  void AllocateScratch() {
    const auto two = sizeof(Bf16), four = sizeof(float);
    const auto rows = std::max(tokens, window_tokens);
    const auto clip_rows = Multiply(clip.tokens, clip.width);
    pixels = Allocate(Multiply(kImageSide * kImageSide, 3), 1);
    sam_x = Allocate(Multiply(tokens, sam.width), two);
    sam_norm = Allocate(Multiply(tokens, sam.width), two);
    windows = Allocate(Multiply(window_tokens, sam.width), two);
    qkv = Allocate(std::max(Multiply(rows, qkv_width),
                            Multiply(clip.tokens, clip_qkv_width)),
                   two);
    attention = Allocate(std::max(Multiply(rows, sam.width), clip_rows), two);
    projection = Allocate(std::max(Multiply(rows, sam.width), clip_rows), two);
    hidden_rows = Allocate(
        std::max({Multiply(tokens, sam.mlp),
                  Multiply(Multiply(neck_grid, neck_grid), sam.neck * 9),
                  Multiply(Multiply(net2_grid, net2_grid), sam.neck * 9),
                  Multiply(out_tokens, sam.down1 * 9),
                  Multiply(clip.tokens, clip.mlp)}),
        two);
    const auto rel_elements =
        std::max(Multiply(Multiply(sam.heads, window_tokens), sam.window),
                 Multiply(Multiply(sam.heads, tokens), sam.grid));
    rel_h = Allocate(rel_elements, two);
    rel_w = Allocate(rel_elements, two);
    const auto score_elements = std::max(
        {Multiply(Multiply(sam.heads, window_count), window_area * window_area),
         Multiply(Multiply(sam.heads, kGlobalChunkRows), tokens),
         Multiply(Multiply(clip.heads, clip.tokens), clip.tokens)});
    scores = Allocate(score_elements, four);
    probabilities = Allocate(score_elements, two);
    neck_a = Allocate(Multiply(tokens, sam.neck), two);
    neck_b = Allocate(Multiply(tokens, sam.neck), two);
    net2 = Allocate(Multiply(net2_grid * net2_grid, sam.down1), two);
    sam_out = Allocate(Multiply(out_tokens, sam.down2), two);
    clip_embeddings = Allocate(clip_rows, two);
    clip_x = Allocate(clip_rows, four);
    clip_norm = Allocate(clip_rows, two);
    features = Allocate(Multiply(out_tokens, feature_width), two);
    projected = Allocate(Multiply(out_tokens, hidden), two);
    image_rows = Allocate(Multiply(kImageRows, hidden), two);
  }

  // fp32 mode: the bf16 buffers' shapes in FP32 (twice the bytes), no
  // probability buffer (the softmax is in place), one widened-weight buffer
  // the size of the largest weight.
  void AllocateFloatScratch() {
    f = std::make_unique<FloatScratch>();
    scratch_bytes = Sum(scratch_bytes, f->blas.ScratchBytes());
    const auto four = sizeof(float);
    const auto rows = std::max(tokens, window_tokens);
    const auto clip_rows = Multiply(clip.tokens, clip.width);
    pixels = Allocate(Multiply(kImageSide * kImageSide, 3), 1);
    f->weight = Allocate(
        std::max({Multiply(qkv_width, sam.width), Multiply(sam.mlp, sam.width),
                  Multiply(sam.neck, sam.neck * 9),
                  Multiply(sam.down1, sam.neck * 9),
                  Multiply(sam.down2, sam.down1 * 9),
                  Multiply(clip_qkv_width, clip.width),
                  Multiply(clip.mlp, clip.width),
                  Multiply(hidden, feature_width)}),
        four);
    f->sam_x = Allocate(Multiply(tokens, sam.width), four);
    f->sam_norm = Allocate(Multiply(tokens, sam.width), four);
    f->windows = Allocate(Multiply(window_tokens, sam.width), four);
    f->qkv = Allocate(std::max(Multiply(rows, qkv_width),
                               Multiply(clip.tokens, clip_qkv_width)),
                      four);
    f->attention =
        Allocate(std::max(Multiply(rows, sam.width), clip_rows), four);
    f->projection =
        Allocate(std::max(Multiply(rows, sam.width), clip_rows), four);
    f->hidden_rows = Allocate(
        std::max({Multiply(tokens, sam.mlp),
                  Multiply(Multiply(neck_grid, neck_grid), sam.neck * 9),
                  Multiply(Multiply(net2_grid, net2_grid), sam.neck * 9),
                  Multiply(out_tokens, sam.down1 * 9),
                  Multiply(clip.tokens, clip.mlp)}),
        four);
    const auto rel_elements =
        std::max(Multiply(Multiply(sam.heads, window_tokens), sam.window),
                 Multiply(Multiply(sam.heads, tokens), sam.grid));
    f->rel_h = Allocate(rel_elements, four);
    f->rel_w = Allocate(rel_elements, four);
    f->scores = Allocate(
        std::max({Multiply(Multiply(sam.heads, window_count),
                           window_area * window_area),
                  Multiply(Multiply(sam.heads, kGlobalChunkRows), tokens),
                  Multiply(Multiply(clip.heads, clip.tokens), clip.tokens)}),
        four);
    f->neck_a = Allocate(Multiply(tokens, sam.neck), four);
    f->neck_b = Allocate(Multiply(tokens, sam.neck), four);
    f->net2 = Allocate(Multiply(net2_grid * net2_grid, sam.down1), four);
    f->sam_out = Allocate(Multiply(out_tokens, sam.down2), four);
    f->clip_embeddings = Allocate(clip_rows, four);
    f->clip_x = Allocate(clip_rows, four);
    f->clip_norm = Allocate(clip_rows, four);
    f->features = Allocate(Multiply(out_tokens, feature_width), four);
    f->projected = Allocate(Multiply(out_tokens, hidden), four);
    f->image_rows = Allocate(Multiply(kImageRows, hidden), four);
  }

  // ---- Encode -------------------------------------------------------------

  // Window blocks (3.3 step 4): 100 windows of 14x14 tokens, 12 heads.
  void WindowAttention(const SamBlockWeights& w, hipStream_t stream) {
    const auto side = sam.window;
    native::RelPosTerms(qkv.data(), qkv_width, w.rel_h.data(), w.rel_w.data(),
                        rel_h.data(), rel_w.data(), window_count, sam.heads,
                        side, sam.head_dim, stream);
    const auto window_stride = window_area * qkv_width;
    const auto head_scores = window_count * window_area * window_area;
    auto* score_base = static_cast<float*>(scores.data());
    for (std::size_t h = 0; h < sam.heads; ++h)
      blas.BatchedScores(At(qkv, h * sam.head_dim), window_stride, qkv_width,
                         At(qkv, sam.width + h * sam.head_dim), window_stride,
                         qkv_width, score_base + h * head_scores, window_count,
                         window_area, window_area, sam.head_dim, stream);
    native::BiasSoftmax(score_base, rel_h.data(), rel_w.data(),
                        probabilities.data(),
                        sam.heads * window_count * window_area, window_area,
                        side, Scale(sam.head_dim), stream);
    for (std::size_t h = 0; h < sam.heads; ++h)
      blas.BatchedApply(
          At(probabilities, h * head_scores),
          At(qkv, 2 * sam.width + h * sam.head_dim), window_stride, qkv_width,
          At(attention, h * sam.head_dim), window_area * sam.width, sam.width,
          window_count, window_area, window_area, sam.head_dim, stream);
  }

  // Global blocks (2, 5, 8, 11): all 16384 tokens attend to each other.
  // Query rows go in chunks of kGlobalChunkRows; one score call covers the
  // 12 heads of a chunk ([12][1024][16384] FP32).
  void GlobalAttention(const SamBlockWeights& w, hipStream_t stream) {
    const auto side = sam.grid;
    native::RelPosTerms(qkv.data(), qkv_width, w.rel_h.data(), w.rel_w.data(),
                        rel_h.data(), rel_w.data(), 1, sam.heads, side,
                        sam.head_dim, stream);
    const auto chunk_scores = kGlobalChunkRows * tokens;
    auto* score_base = static_cast<float*>(scores.data());
    for (std::size_t q0 = 0; q0 < tokens; q0 += kGlobalChunkRows) {
      blas.BatchedScores(At(qkv, q0 * qkv_width), sam.head_dim, qkv_width,
                         At(qkv, sam.width), sam.head_dim, qkv_width,
                         score_base, sam.heads, kGlobalChunkRows, tokens,
                         sam.head_dim, stream);
      // The chunk's rows of head h are contiguous in the scores and, at
      // h*16384 + q0, in the head-major relative-position terms.
      for (std::size_t h = 0; h < sam.heads; ++h) {
        const auto rel_row = (h * tokens + q0) * side;
        native::BiasSoftmax(
            score_base + h * chunk_scores, At(rel_h, rel_row),
            At(rel_w, rel_row), At(probabilities, h * chunk_scores),
            kGlobalChunkRows, tokens, side, Scale(sam.head_dim), stream);
      }
      blas.BatchedApply(probabilities.data(), At(qkv, 2 * sam.width),
                        sam.head_dim, qkv_width, At(attention, q0 * sam.width),
                        sam.head_dim, sam.width, sam.heads, kGlobalChunkRows,
                        tokens, sam.head_dim, stream);
    }
  }

  // SDPA's default scale, 1/sqrt(head_dim): 0.125 for both towers.
  static float Scale(std::size_t head_dim) {
    return 1.F / std::sqrt(static_cast<float>(head_dim));
  }

  // One SAM block (3.3 step 4); sam_x is updated in place.
  void SamBlock(const SamBlockWeights& w, hipStream_t stream) {
    const auto count = tokens * sam.width;
    native::LayerNorm(sam_x.data(), w.norm1_weight.data(), w.norm1_bias.data(),
                      sam_norm.data(), tokens, sam.width, sam.epsilon, stream);
    // Window blocks pad after the norm: pad tokens are zero rows, so their
    // keys and values are the qkv bias, unmasked, as in the reference.
    const void* input = sam_norm.data();
    std::size_t rows = tokens;
    if (!w.global) {
      native::WindowPartition(sam_norm.data(), windows.data(), sam.grid,
                              sam.window, sam.windows_per_side, sam.width,
                              stream);
      input = windows.data();
      rows = window_tokens;
    }
    blas.LinearBias(input, w.qkv_weight.data(), w.qkv_bias.data(), qkv.data(),
                    rows, qkv_width, sam.width, stream);
    if (w.global)
      GlobalAttention(w, stream);
    else
      WindowAttention(w, stream);
    blas.LinearBias(attention.data(), w.proj_weight.data(), w.proj_bias.data(),
                    projection.data(), rows, sam.width, sam.width, stream);
    const void* attended = projection.data();
    if (!w.global) {
      native::WindowUnpartition(projection.data(), sam_norm.data(), sam.grid,
                                sam.window, sam.windows_per_side, sam.width,
                                stream);
      attended = sam_norm.data();
    }
    native::Add(sam_x.data(), attended, sam_x.data(), count, 1.F, stream);
    native::LayerNorm(sam_x.data(), w.norm2_weight.data(), w.norm2_bias.data(),
                      sam_norm.data(), tokens, sam.width, sam.epsilon, stream);
    blas.LinearBias(sam_norm.data(), w.lin1_weight.data(), w.lin1_bias.data(),
                    hidden_rows.data(), tokens, sam.mlp, sam.width, stream);
    native::Gelu(hidden_rows.data(), hidden_rows.data(), tokens * sam.mlp,
                 false, stream);
    blas.LinearBias(hidden_rows.data(), w.lin2_weight.data(),
                    w.lin2_bias.data(), projection.data(), tokens, sam.width,
                    sam.mlp, stream);
    native::Add(sam_x.data(), projection.data(), sam_x.data(), count, 1.F,
                stream);
  }

  // One CLIP layer (3.4 step 3) on the FP32 residual stream clip_x.
  void ClipLayer(const ClipLayerWeights& w, hipStream_t stream) {
    const auto rows = clip.tokens;
    const auto count = rows * clip.width;
    native::LayerNormFloat(static_cast<const float*>(clip_x.data()),
                           w.norm1_weight.data(), w.norm1_bias.data(),
                           clip_norm.data(), rows, clip.width, clip.epsilon,
                           stream);
    blas.LinearBias(clip_norm.data(), w.qkv_weight.data(), w.qkv_bias.data(),
                    qkv.data(), rows, clip_qkv_width, clip.width, stream);
    // Layout (3, 16, 64) per token; one batched call over the 16 heads.
    blas.BatchedScores(qkv.data(), clip.head_dim, clip_qkv_width,
                       At(qkv, clip.width), clip.head_dim, clip_qkv_width,
                       static_cast<float*>(scores.data()), clip.heads, rows,
                       rows, clip.head_dim, stream);
    native::BiasSoftmax(static_cast<const float*>(scores.data()), nullptr,
                        nullptr, probabilities.data(), clip.heads * rows, rows,
                        0, Scale(clip.head_dim), stream);
    blas.BatchedApply(probabilities.data(), At(qkv, 2 * clip.width),
                      clip.head_dim, clip_qkv_width, attention.data(),
                      clip.head_dim, clip.width, clip.heads, rows, rows,
                      clip.head_dim, stream);
    blas.LinearBias(attention.data(), w.out_weight.data(), w.out_bias.data(),
                    projection.data(), rows, clip.width, clip.width, stream);
    native::AddToFloat(static_cast<float*>(clip_x.data()), projection.data(),
                       count, stream);
    native::LayerNormFloat(static_cast<const float*>(clip_x.data()),
                           w.norm2_weight.data(), w.norm2_bias.data(),
                           clip_norm.data(), rows, clip.width, clip.epsilon,
                           stream);
    blas.LinearBias(clip_norm.data(), w.fc1_weight.data(), w.fc1_bias.data(),
                    hidden_rows.data(), rows, clip.mlp, clip.width, stream);
    native::QuickGelu(hidden_rows.data(), hidden_rows.data(), rows * clip.mlp,
                      stream);
    blas.LinearBias(hidden_rows.data(), w.fc2_weight.data(), w.fc2_bias.data(),
                    projection.data(), rows, clip.width, clip.mlp, stream);
    native::AddToFloat(static_cast<float*>(clip_x.data()), projection.data(),
                       count, stream);
  }

  VisionOutput Encode(const PreparedImage& image, hipStream_t stream,
                      const std::function<bool()>& cancelled,
                      const StageObserver& observer) {
    if (fp32)
      return EncodeFloat(image, stream, cancelled, observer);
    if (image.pixels.size() != pixels.size())
      throw std::invalid_argument(
          "unlimited-svg: the prepared image must hold 2048x2048 RGB8 pixels");
    // Observed values are device pointers that must be complete when the
    // observer reads them; without an observer nothing waits.
    const auto observe = [&](std::string_view stage, const void* values,
                             std::size_t rows, std::size_t width,
                             StageDtype dtype) {
      if (!observer)
        return;
      native::Check(hipStreamSynchronize(stream),
                    "finish unlimited-svg vision stage");
      observer(stage, values, rows, width, dtype);
    };
    const auto poll = [&] {
      if (cancelled && cancelled())
        throw std::runtime_error("generation cancelled");
    };
    const auto bf16 = StageDtype::kBf16;

    poll();
    native::Check(
        hipMemcpyAsync(pixels.data(), image.pixels.data(), image.pixels.size(),
                       hipMemcpyHostToDevice, stream),
        "upload unlimited-svg image");
    // The caller may release the host pixels as soon as Encode returns.
    native::Check(hipStreamSynchronize(stream), "upload unlimited-svg image");
    observe("pixels", pixels.data(), kImageSide * kImageSide, 3,
            StageDtype::kUint8);

    // SAM (3.3).
    native::Patchify(static_cast<const std::uint8_t*>(pixels.data()),
                     lut.data(), sam_norm.data(), stream);
    blas.LinearBias(sam_norm.data(), patch_weight.data(), patch_bias.data(),
                    sam_x.data(), tokens, sam.width, sam.width, stream);
    observe("sam.patch_embed", sam_x.data(), tokens, sam.width, bf16);
    native::Add(sam_x.data(), sam_positions.data(), sam_x.data(),
                tokens * sam.width, 1.F, stream);
    observe("sam.pos_added", sam_x.data(), tokens, sam.width, bf16);
    for (std::size_t i = 0; i < blocks.size(); ++i) {
      SamBlock(blocks[i], stream);
      observe("sam.block." + std::to_string(i), sam_x.data(), tokens, sam.width,
              bf16);
      poll();
    }

    // Neck and downsampling (3.3 steps 5 and 6): convolutions as GEMMs.
    blas.Linear(sam_x.data(), neck0.data(), neck_a.data(), tokens, sam.neck,
                sam.width, stream);
    native::LayerNorm2d(neck_a.data(), neck1_weight.data(), neck1_bias.data(),
                        neck_b.data(), tokens, sam.neck, sam.epsilon, stream);
    native::Im2Col3x3(neck_b.data(), hidden_rows.data(), neck_grid, neck_grid,
                      sam.neck, 1, stream);
    blas.Linear(hidden_rows.data(), neck2.data(), neck_a.data(), tokens,
                sam.neck, sam.neck * 9, stream);
    native::LayerNorm2d(neck_a.data(), neck3_weight.data(), neck3_bias.data(),
                        neck_b.data(), tokens, sam.neck, sam.epsilon, stream);
    observe("sam.neck", neck_b.data(), tokens, sam.neck, bf16);
    native::Im2Col3x3(neck_b.data(), hidden_rows.data(), neck_grid, neck_grid,
                      sam.neck, 2, stream);
    blas.Linear(hidden_rows.data(), net2_weight.data(), net2.data(),
                net2_grid * net2_grid, sam.down1, sam.neck * 9, stream);
    observe("sam.net_2", net2.data(), net2_grid * net2_grid, sam.down1, bf16);
    native::Im2Col3x3(net2.data(), hidden_rows.data(), net2_grid, net2_grid,
                      sam.down1, 2, stream);
    blas.Linear(hidden_rows.data(), net3_weight.data(), sam_out.data(),
                out_tokens, sam.down2, sam.down1 * 9, stream);
    observe("sam_out", sam_out.data(), out_tokens, sam.down2, bf16);
    poll();

    // CLIP (3.4). Row 0 is class_embedding + position 0, rows 1.. are the
    // SAM tokens in row-major 32x32 order plus their positions; both sums
    // are bf16(a + b).
    native::Add(class_embedding.data(), clip_positions.data(),
                clip_embeddings.data(), clip.width, 1.F, stream);
    native::Add(sam_out.data(), At(clip_positions, clip.width),
                At(clip_embeddings, clip.width), out_tokens * clip.width, 1.F,
                stream);
    observe("clip.embeddings", clip_embeddings.data(), clip.tokens, clip.width,
            bf16);
    native::LayerNormToFloat(clip_embeddings.data(), pre_norm_weight.data(),
                             pre_norm_bias.data(),
                             static_cast<float*>(clip_x.data()), clip.tokens,
                             clip.width, clip.epsilon, stream);
    for (std::size_t i = 0; i < layers.size(); ++i) {
      ClipLayer(layers[i], stream);
      // The CLIP residual stream is FP32.
      observe("clip.layer." + std::to_string(i), clip_x.data(), clip.tokens,
              clip.width, StageDtype::kFloat32);
      poll();
    }
    observe("clip_out", clip_x.data(), clip.tokens, clip.width,
            StageDtype::kFloat32);

    // Projector and layout (3.5): CLIP features (without the class row)
    // first, then SAM's; 32 rows of 32 projected tokens each closed by the
    // newline, then the view separator.
    native::ConcatFeatures(
        static_cast<const float*>(clip_x.data()) + clip.width, sam_out.data(),
        features.data(), out_tokens, clip.width, stream);
    blas.LinearBias(features.data(), projector_weight.data(),
                    projector_bias.data(), projected.data(), out_tokens, hidden,
                    feature_width, stream);
    observe("projected", projected.data(), out_tokens, hidden, bf16);
    const auto row_bytes = hidden * sizeof(Bf16);
    native::Check(
        hipMemcpy2DAsync(image_rows.data(), (kGrid + 1) * row_bytes,
                         projected.data(), kGrid * row_bytes, kGrid * row_bytes,
                         kGrid, hipMemcpyDeviceToDevice, stream),
        "place unlimited-svg image rows");
    native::Check(hipMemcpy2DAsync(At(image_rows, kGrid * hidden),
                                   (kGrid + 1) * row_bytes, newline_rows.data(),
                                   row_bytes, row_bytes, kGrid,
                                   hipMemcpyDeviceToDevice, stream),
                  "place unlimited-svg image newlines");
    native::Check(hipMemcpyAsync(At(image_rows, (kImageRows - 1) * hidden),
                                 separator.data(), row_bytes,
                                 hipMemcpyDeviceToDevice, stream),
                  "place unlimited-svg view separator");
    observe("image_rows", image_rows.data(), kImageRows, hidden, bf16);
    return {image_rows.data(), kImageRows, hidden, StageDtype::kBf16};
  }

  // ---- fp32 mode (plan 10 N1) ---------------------------------------------
  // The steps of Encode with every activation in FP32 and nothing rounded to
  // BF16: what upstream deepencoder.py and modeling_unlimitedsvg.py compute
  // after model.float(), with the card's bf16 pixel values widened. Same
  // chunking of the global attention as the bf16 path.

  static float* F(DeviceBuffer& buffer) {
    return static_cast<float*>(buffer.data());
  }

  // output[rows][out] = input * float(weight)^T (+ float(bias)): the bf16
  // weight is widened into f->weight first; the bias preloads the output and
  // joins the GEMM with beta 1.
  void Linear32(const float* input, const DeviceBuffer& weight,
                const DeviceBuffer* bias, float* output, std::size_t rows,
                std::size_t out, std::size_t in, hipStream_t stream) {
    const auto elements = Multiply(out, in);
    if (weight.size() != elements * sizeof(Bf16) ||
        f->weight.size() < elements * sizeof(float))
      throw std::logic_error("unlimited-svg: FP32 linear weight size");
    native::Bf16ToFloat(weight.data(), F(f->weight), elements, stream);
    if (bias)
      native::BroadcastWiden(bias->data(), output, rows, out, stream);
    f->blas.Linear(input, F(f->weight), output, rows, out, in,
                   bias ? 1.F : 0.F, stream);
  }

  void WindowAttentionFloat(const SamBlockWeights& w, hipStream_t stream) {
    const auto side = sam.window;
    const auto* qkv32 = F(f->qkv);
    native::RelPosTermsFloat(qkv32, qkv_width,
                             static_cast<const float*>(w.rel_h.data()),
                             static_cast<const float*>(w.rel_w.data()),
                             F(f->rel_h), F(f->rel_w), window_count, sam.heads,
                             side, sam.head_dim, stream);
    const auto window_stride = window_area * qkv_width;
    const auto head_scores = window_count * window_area * window_area;
    auto* score_base = F(f->scores);
    for (std::size_t h = 0; h < sam.heads; ++h)
      f->blas.BatchedScores(qkv32 + h * sam.head_dim, window_stride, qkv_width,
                            qkv32 + sam.width + h * sam.head_dim,
                            window_stride, qkv_width,
                            score_base + h * head_scores, window_count,
                            window_area, window_area, sam.head_dim, stream);
    native::BiasSoftmaxFloat(score_base, F(f->rel_h), F(f->rel_w), score_base,
                             sam.heads * window_count * window_area,
                             window_area, side, Scale(sam.head_dim), stream);
    for (std::size_t h = 0; h < sam.heads; ++h)
      f->blas.BatchedApply(score_base + h * head_scores,
                           qkv32 + 2 * sam.width + h * sam.head_dim,
                           window_stride, qkv_width,
                           F(f->attention) + h * sam.head_dim,
                           window_area * sam.width, sam.width, window_count,
                           window_area, window_area, sam.head_dim, stream);
  }

  void GlobalAttentionFloat(const SamBlockWeights& w, hipStream_t stream) {
    const auto side = sam.grid;
    const auto* qkv32 = F(f->qkv);
    native::RelPosTermsFloat(qkv32, qkv_width,
                             static_cast<const float*>(w.rel_h.data()),
                             static_cast<const float*>(w.rel_w.data()),
                             F(f->rel_h), F(f->rel_w), 1, sam.heads, side,
                             sam.head_dim, stream);
    const auto chunk_scores = kGlobalChunkRows * tokens;
    auto* score_base = F(f->scores);
    for (std::size_t q0 = 0; q0 < tokens; q0 += kGlobalChunkRows) {
      f->blas.BatchedScores(qkv32 + q0 * qkv_width, sam.head_dim, qkv_width,
                            qkv32 + sam.width, sam.head_dim, qkv_width,
                            score_base, sam.heads, kGlobalChunkRows, tokens,
                            sam.head_dim, stream);
      for (std::size_t h = 0; h < sam.heads; ++h) {
        const auto rel_row = (h * tokens + q0) * side;
        native::BiasSoftmaxFloat(score_base + h * chunk_scores,
                                 F(f->rel_h) + rel_row, F(f->rel_w) + rel_row,
                                 score_base + h * chunk_scores,
                                 kGlobalChunkRows, tokens, side,
                                 Scale(sam.head_dim), stream);
      }
      f->blas.BatchedApply(score_base, qkv32 + 2 * sam.width, sam.head_dim,
                           qkv_width, F(f->attention) + q0 * sam.width,
                           sam.head_dim, sam.width, sam.heads,
                           kGlobalChunkRows, tokens, sam.head_dim, stream);
    }
  }

  void SamBlockFloat(const SamBlockWeights& w, hipStream_t stream) {
    const auto count = tokens * sam.width;
    native::LayerNormFloatToFloat(F(f->sam_x), w.norm1_weight.data(),
                                  w.norm1_bias.data(), F(f->sam_norm), tokens,
                                  sam.width, sam.epsilon, stream);
    const float* input = F(f->sam_norm);
    std::size_t rows = tokens;
    if (!w.global) {
      native::WindowPartitionFloat(F(f->sam_norm), F(f->windows), sam.grid,
                                   sam.window, sam.windows_per_side, sam.width,
                                   stream);
      input = F(f->windows);
      rows = window_tokens;
    }
    Linear32(input, w.qkv_weight, &w.qkv_bias, F(f->qkv), rows, qkv_width,
             sam.width, stream);
    if (w.global)
      GlobalAttentionFloat(w, stream);
    else
      WindowAttentionFloat(w, stream);
    Linear32(F(f->attention), w.proj_weight, &w.proj_bias, F(f->projection),
             rows, sam.width, sam.width, stream);
    const float* attended = F(f->projection);
    if (!w.global) {
      native::WindowUnpartitionFloat(F(f->projection), F(f->sam_norm),
                                     sam.grid, sam.window, sam.windows_per_side,
                                     sam.width, stream);
      attended = F(f->sam_norm);
    }
    native::AddFloat(F(f->sam_x), attended, F(f->sam_x), count, stream);
    native::LayerNormFloatToFloat(F(f->sam_x), w.norm2_weight.data(),
                                  w.norm2_bias.data(), F(f->sam_norm), tokens,
                                  sam.width, sam.epsilon, stream);
    Linear32(F(f->sam_norm), w.lin1_weight, &w.lin1_bias, F(f->hidden_rows),
             tokens, sam.mlp, sam.width, stream);
    native::GeluFloat(F(f->hidden_rows), F(f->hidden_rows), tokens * sam.mlp,
                      stream);
    Linear32(F(f->hidden_rows), w.lin2_weight, &w.lin2_bias, F(f->projection),
             tokens, sam.width, sam.mlp, stream);
    native::AddFloat(F(f->sam_x), F(f->projection), F(f->sam_x), count, stream);
  }

  void ClipLayerFloat(const ClipLayerWeights& w, hipStream_t stream) {
    const auto rows = clip.tokens;
    const auto count = rows * clip.width;
    auto* qkv32 = F(f->qkv);
    native::LayerNormFloatToFloat(F(f->clip_x), w.norm1_weight.data(),
                                  w.norm1_bias.data(), F(f->clip_norm), rows,
                                  clip.width, clip.epsilon, stream);
    Linear32(F(f->clip_norm), w.qkv_weight, &w.qkv_bias, qkv32, rows,
             clip_qkv_width, clip.width, stream);
    f->blas.BatchedScores(qkv32, clip.head_dim, clip_qkv_width,
                          qkv32 + clip.width, clip.head_dim, clip_qkv_width,
                          F(f->scores), clip.heads, rows, rows, clip.head_dim,
                          stream);
    native::BiasSoftmaxFloat(F(f->scores), nullptr, nullptr, F(f->scores),
                             clip.heads * rows, rows, 0, Scale(clip.head_dim),
                             stream);
    f->blas.BatchedApply(F(f->scores), qkv32 + 2 * clip.width, clip.head_dim,
                         clip_qkv_width, F(f->attention), clip.head_dim,
                         clip.width, clip.heads, rows, rows, clip.head_dim,
                         stream);
    Linear32(F(f->attention), w.out_weight, &w.out_bias, F(f->projection),
             rows, clip.width, clip.width, stream);
    native::AddFloat(F(f->clip_x), F(f->projection), F(f->clip_x), count,
                     stream);
    native::LayerNormFloatToFloat(F(f->clip_x), w.norm2_weight.data(),
                                  w.norm2_bias.data(), F(f->clip_norm), rows,
                                  clip.width, clip.epsilon, stream);
    Linear32(F(f->clip_norm), w.fc1_weight, &w.fc1_bias, F(f->hidden_rows),
             rows, clip.mlp, clip.width, stream);
    native::QuickGeluFloat(F(f->hidden_rows), F(f->hidden_rows),
                           rows * clip.mlp, stream);
    Linear32(F(f->hidden_rows), w.fc2_weight, &w.fc2_bias, F(f->projection),
             rows, clip.width, clip.mlp, stream);
    native::AddFloat(F(f->clip_x), F(f->projection), F(f->clip_x), count,
                     stream);
  }

  VisionOutput EncodeFloat(const PreparedImage& image, hipStream_t stream,
                           const std::function<bool()>& cancelled,
                           const StageObserver& observer) {
    if (image.pixels.size() != pixels.size())
      throw std::invalid_argument(
          "unlimited-svg: the prepared image must hold 2048x2048 RGB8 pixels");
    const auto observe = [&](std::string_view stage, const void* values,
                             std::size_t rows, std::size_t width,
                             StageDtype dtype) {
      if (!observer)
        return;
      native::Check(hipStreamSynchronize(stream),
                    "finish unlimited-svg vision stage");
      observer(stage, values, rows, width, dtype);
    };
    const auto poll = [&] {
      if (cancelled && cancelled())
        throw std::runtime_error("generation cancelled");
    };
    const auto fp = StageDtype::kFloat32;

    poll();
    native::Check(
        hipMemcpyAsync(pixels.data(), image.pixels.data(), image.pixels.size(),
                       hipMemcpyHostToDevice, stream),
        "upload unlimited-svg image");
    native::Check(hipStreamSynchronize(stream), "upload unlimited-svg image");
    observe("pixels", pixels.data(), kImageSide * kImageSide, 3,
            StageDtype::kUint8);

    // SAM.
    native::PatchifyFloat(static_cast<const std::uint8_t*>(pixels.data()),
                          lut.data(), F(f->sam_norm), stream);
    Linear32(F(f->sam_norm), patch_weight, &patch_bias, F(f->sam_x), tokens,
             sam.width, sam.width, stream);
    observe("sam.patch_embed", f->sam_x.data(), tokens, sam.width, fp);
    native::AddFloat(F(f->sam_x), F(sam_positions), F(f->sam_x),
                     tokens * sam.width, stream);
    observe("sam.pos_added", f->sam_x.data(), tokens, sam.width, fp);
    for (std::size_t i = 0; i < blocks.size(); ++i) {
      SamBlockFloat(blocks[i], stream);
      observe("sam.block." + std::to_string(i), f->sam_x.data(), tokens,
              sam.width, fp);
      poll();
    }

    // Neck and downsampling.
    Linear32(F(f->sam_x), neck0, nullptr, F(f->neck_a), tokens, sam.neck,
             sam.width, stream);
    native::LayerNorm2dFloat(F(f->neck_a), neck1_weight.data(),
                             neck1_bias.data(), F(f->neck_b), tokens, sam.neck,
                             sam.epsilon, stream);
    native::Im2Col3x3Float(F(f->neck_b), F(f->hidden_rows), neck_grid,
                           neck_grid, sam.neck, 1, stream);
    Linear32(F(f->hidden_rows), neck2, nullptr, F(f->neck_a), tokens, sam.neck,
             sam.neck * 9, stream);
    native::LayerNorm2dFloat(F(f->neck_a), neck3_weight.data(),
                             neck3_bias.data(), F(f->neck_b), tokens, sam.neck,
                             sam.epsilon, stream);
    observe("sam.neck", f->neck_b.data(), tokens, sam.neck, fp);
    native::Im2Col3x3Float(F(f->neck_b), F(f->hidden_rows), neck_grid,
                           neck_grid, sam.neck, 2, stream);
    Linear32(F(f->hidden_rows), net2_weight, nullptr, F(f->net2),
             net2_grid * net2_grid, sam.down1, sam.neck * 9, stream);
    observe("sam.net_2", f->net2.data(), net2_grid * net2_grid, sam.down1, fp);
    native::Im2Col3x3Float(F(f->net2), F(f->hidden_rows), net2_grid, net2_grid,
                           sam.down1, 2, stream);
    Linear32(F(f->hidden_rows), net3_weight, nullptr, F(f->sam_out),
             out_tokens, sam.down2, sam.down1 * 9, stream);
    observe("sam_out", f->sam_out.data(), out_tokens, sam.down2, fp);
    poll();

    // CLIP: embeddings = [class; sam_out] + positions, all FP32.
    native::AddFloat(F(class_embedding), F(clip_positions),
                     F(f->clip_embeddings), clip.width, stream);
    native::AddFloat(F(f->sam_out), F(clip_positions) + clip.width,
                     F(f->clip_embeddings) + clip.width,
                     out_tokens * clip.width, stream);
    observe("clip.embeddings", f->clip_embeddings.data(), clip.tokens,
            clip.width, fp);
    native::LayerNormFloatToFloat(F(f->clip_embeddings), pre_norm_weight.data(),
                                  pre_norm_bias.data(), F(f->clip_x),
                                  clip.tokens, clip.width, clip.epsilon,
                                  stream);
    for (std::size_t i = 0; i < layers.size(); ++i) {
      ClipLayerFloat(layers[i], stream);
      observe("clip.layer." + std::to_string(i), f->clip_x.data(), clip.tokens,
              clip.width, fp);
      poll();
    }
    observe("clip_out", f->clip_x.data(), clip.tokens, clip.width, fp);

    // Projector and layout: CLIP features without the class row, then SAM's.
    const auto clip_bytes = clip.width * sizeof(float);
    const auto feature_bytes = feature_width * sizeof(float);
    native::Check(hipMemcpy2DAsync(f->features.data(), feature_bytes,
                                   F(f->clip_x) + clip.width, clip_bytes,
                                   clip_bytes, out_tokens,
                                   hipMemcpyDeviceToDevice, stream),
                  "place unlimited-svg FP32 CLIP features");
    const auto sam_bytes = sam.down2 * sizeof(float);
    native::Check(hipMemcpy2DAsync(F(f->features) + clip.width, feature_bytes,
                                   f->sam_out.data(), sam_bytes, sam_bytes,
                                   out_tokens, hipMemcpyDeviceToDevice, stream),
                  "place unlimited-svg FP32 SAM features");
    Linear32(F(f->features), projector_weight, &projector_bias,
             F(f->projected), out_tokens, hidden, feature_width, stream);
    observe("projected", f->projected.data(), out_tokens, hidden, fp);
    const auto row_bytes = hidden * sizeof(float);
    native::Check(hipMemcpy2DAsync(f->image_rows.data(),
                                   (kGrid + 1) * row_bytes, f->projected.data(),
                                   kGrid * row_bytes, kGrid * row_bytes, kGrid,
                                   hipMemcpyDeviceToDevice, stream),
                  "place unlimited-svg FP32 image rows");
    native::Check(hipMemcpy2DAsync(F(f->image_rows) + kGrid * hidden,
                                   (kGrid + 1) * row_bytes, newline_rows.data(),
                                   row_bytes, row_bytes, kGrid,
                                   hipMemcpyDeviceToDevice, stream),
                  "place unlimited-svg FP32 image newlines");
    native::Check(hipMemcpyAsync(F(f->image_rows) + (kImageRows - 1) * hidden,
                                 separator.data(), row_bytes,
                                 hipMemcpyDeviceToDevice, stream),
                  "place unlimited-svg FP32 view separator");
    observe("image_rows", f->image_rows.data(), kImageRows, hidden, fp);
    return {f->image_rows.data(), kImageRows, hidden, StageDtype::kFloat32};
  }
};

VisionEncoder::VisionEncoder(const TensorLookup& tensors, native::Blas& blas,
                             VisionPrecision precision)
    : impl_(std::make_unique<Impl>(tensors, blas, precision)) {}
VisionEncoder::~VisionEncoder() = default;
VisionPrecision VisionEncoder::precision() const noexcept {
  return impl_->precision;
}
std::size_t VisionEncoder::ResidentBytes() const noexcept {
  return impl_->resident_bytes;
}
std::size_t VisionEncoder::ScratchBytes() const noexcept {
  return impl_->scratch_bytes;
}
VisionOutput VisionEncoder::Encode(const PreparedImage& image,
                                   hipStream_t stream,
                                   const std::function<bool()>& cancelled,
                                   const StageObserver& observer) {
  return impl_->Encode(image, stream, cancelled, observer);
}

}  // namespace unlimited_svg
