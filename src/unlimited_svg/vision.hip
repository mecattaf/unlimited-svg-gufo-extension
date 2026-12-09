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
#include "vision.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "bf16.hpp"
#include "position_tables.hpp"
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
  const SamConfig sam{};
  const ClipConfig clip{};
  const std::size_t hidden = DecoderConfig{}.hidden;  // projector output, 1280

  // Derived geometry (constants of the checkpoint; see model_config.hpp).
  const std::size_t tokens = sam.grid * sam.grid;                       // 16384
  const std::size_t window_area = sam.window * sam.window;              // 196
  const std::size_t window_count = sam.windows_per_side * sam.windows_per_side;  // 100
  const std::size_t window_tokens = window_count * window_area;         // 19600
  const std::size_t qkv_width = 3 * sam.width;                          // 2304
  const std::size_t neck_grid = sam.grid;                               // 128
  const std::size_t net2_grid = sam.grid / 2;                           // 64
  const std::size_t out_grid = sam.grid / 4;                            // 32
  const std::size_t out_tokens = out_grid * out_grid;                   // 1024
  const std::size_t clip_qkv_width = 3 * clip.width;                    // 3072
  const std::size_t feature_width = clip.width + sam.down2;             // 2048

  std::size_t resident_bytes = 0;
  std::size_t scratch_bytes = 0;

  // Resident: weights and tables.
  DeviceBuffer lut;  // 256 bf16: the pixel transform of 3.1
  DeviceBuffer patch_weight, patch_bias, sam_positions;
  std::vector<SamBlockWeights> blocks;
  DeviceBuffer neck0, neck1_weight, neck1_bias, neck2, neck3_weight,
      neck3_bias, net2_weight, net3_weight;
  DeviceBuffer class_embedding, clip_positions, pre_norm_weight, pre_norm_bias;
  std::vector<ClipLayerWeights> layers;
  DeviceBuffer projector_weight, projector_bias;
  DeviceBuffer newline_rows;  // [kGrid][hidden]: model.image_newline repeated
  DeviceBuffer separator;     // [hidden]: model.view_seperator

  // Scratch, allocated once here and reused by every Encode.
  DeviceBuffer pixels;         // u8 [2048*2048*3]
  DeviceBuffer sam_x;          // bf16 [16384][768] residual stream
  DeviceBuffer sam_norm;       // bf16 [16384][768] patches, norms, unpartitioned
  DeviceBuffer windows;        // bf16 [19600][768] window-partitioned norm1
  DeviceBuffer qkv;            // bf16 [19600][2304] (CLIP: [1025][3072])
  DeviceBuffer attention;      // bf16 [19600][768] (CLIP: [1025][1024])
  DeviceBuffer projection;     // bf16 [19600][768] (CLIP: [1025][1024])
  DeviceBuffer hidden_rows;    // bf16 MLP hidden and im2col columns
  DeviceBuffer rel_h, rel_w;   // bf16 head-major relative-position terms
  DeviceBuffer scores;         // FP32 attention scores
  DeviceBuffer probabilities;  // bf16 attention probabilities
  DeviceBuffer neck_a, neck_b;  // bf16 [16384][256]
  DeviceBuffer net2;           // bf16 [4096][512]
  DeviceBuffer sam_out;        // bf16 [1024][1024]
  DeviceBuffer clip_embeddings;  // bf16 [1025][1024]
  DeviceBuffer clip_x;         // FP32 [1025][1024] residual stream
  DeviceBuffer clip_norm;      // bf16 [1025][1024]
  DeviceBuffer features;       // bf16 [1024][2048]
  DeviceBuffer projected;      // bf16 [1024][1280]
  DeviceBuffer image_rows;     // bf16 [1057][1280]

  Impl(const TensorLookup& tensors, native::Blas& blas_) : blas(blas_) {
    CheckGeometry();
    LoadSam(tensors);
    LoadClip(tensors);
    LoadProjector(tensors);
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
      throw std::runtime_error(std::string("unlimited-svg: ") + what +
                               " has " + std::to_string(bits.size()) +
                               " values, expected " + std::to_string(expected));
    DeviceBuffer buffer;
    buffer.Upload(std::as_bytes(bits));
    resident_bytes = Sum(resident_bytes, buffer.size());
    return buffer;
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
    patch_weight =
        Load(tensors, p + "patch_embed.proj.weight", {width, 3, sam.patch, sam.patch});
    patch_bias = Load(tensors, p + "patch_embed.proj.bias", {width});

    const auto tables = BuildVisionTables(tensors);
    sam_positions =
        UploadBits(tables.sam_positions, Multiply(tokens, width), "the SAM position table");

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
      if (w.global) {
        const auto slot =
            static_cast<std::size_t>(global - sam.global_blocks.begin());
        w.rel_h = UploadBits(tables.global_rel_h[slot],
                             Multiply(global_table, sam.head_dim),
                             "a global rel_pos_h table");
        w.rel_w = UploadBits(tables.global_rel_w[slot],
                             Multiply(global_table, sam.head_dim),
                             "a global rel_pos_w table");
      } else {
        w.rel_h = Load(tensors, b + "attn.rel_pos_h", {window_table, sam.head_dim});
        w.rel_w = Load(tensors, b + "attn.rel_pos_w", {window_table, sam.head_dim});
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
    net2_weight = Load(tensors, p + "net_2.weight", {sam.down1, sam.neck, 3, 3});
    net3_weight = Load(tensors, p + "net_3.weight", {sam.down2, sam.down1, 3, 3});

    // The CLIP position table comes from the same BuildVisionTables call.
    clip_positions = UploadBits(tables.clip_positions,
                                Multiply(clip.tokens, clip.width),
                                "the CLIP position table");
  }

  void LoadClip(const TensorLookup& tensors) {
    const std::string p = "model.vision_model.";
    const auto width = clip.width;
    // embeddings.patch_embedding.weight is unused by the reference (CLIP
    // takes SAM's features as its patch embeddings) and is not uploaded.
    class_embedding = Load(tensors, p + "embeddings.class_embedding", {width});
    pre_norm_weight = Load(tensors, p + "pre_layrnorm.weight", {width});
    pre_norm_bias = Load(tensors, p + "pre_layrnorm.bias", {width});
    layers.reserve(clip.layers);
    for (std::size_t i = 0; i < clip.layers; ++i) {
      const auto l = p + "transformer.layers." + std::to_string(i) + ".";
      ClipLayerWeights w;
      w.norm1_weight = Load(tensors, l + "layer_norm1.weight", {width});
      w.norm1_bias = Load(tensors, l + "layer_norm1.bias", {width});
      w.qkv_weight =
          Load(tensors, l + "self_attn.qkv_proj.weight", {clip_qkv_width, width});
      w.qkv_bias = Load(tensors, l + "self_attn.qkv_proj.bias", {clip_qkv_width});
      w.out_weight = Load(tensors, l + "self_attn.out_proj.weight", {width, width});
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
    std::vector<std::byte> repeated(Multiply(kGrid, newline.bytes.size()));
    for (std::size_t r = 0; r < kGrid; ++r)
      std::copy(newline.bytes.begin(), newline.bytes.end(),
                repeated.begin() + static_cast<std::ptrdiff_t>(r * newline.bytes.size()));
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
      blas.BatchedApply(At(probabilities, h * head_scores),
                        At(qkv, 2 * sam.width + h * sam.head_dim),
                        window_stride, qkv_width,
                        At(attention, h * sam.head_dim), window_area * sam.width,
                        sam.width, window_count, window_area, window_area,
                        sam.head_dim, stream);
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
        native::BiasSoftmax(score_base + h * chunk_scores, At(rel_h, rel_row),
                            At(rel_w, rel_row),
                            At(probabilities, h * chunk_scores),
                            kGlobalChunkRows, tokens, side,
                            Scale(sam.head_dim), stream);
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
    native::Check(hipMemcpyAsync(pixels.data(), image.pixels.data(),
                                 image.pixels.size(), hipMemcpyHostToDevice,
                                 stream),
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
      observe("sam.block." + std::to_string(i), sam_x.data(), tokens,
              sam.width, bf16);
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
    native::ConcatFeatures(static_cast<const float*>(clip_x.data()) + clip.width,
                           sam_out.data(), features.data(), out_tokens,
                           clip.width, stream);
    blas.LinearBias(features.data(), projector_weight.data(),
                    projector_bias.data(), projected.data(), out_tokens,
                    hidden, feature_width, stream);
    observe("projected", projected.data(), out_tokens, hidden, bf16);
    const auto row_bytes = hidden * sizeof(Bf16);
    native::Check(
        hipMemcpy2DAsync(image_rows.data(), (kGrid + 1) * row_bytes,
                         projected.data(), kGrid * row_bytes, kGrid * row_bytes,
                         kGrid, hipMemcpyDeviceToDevice, stream),
        "place unlimited-svg image rows");
    native::Check(
        hipMemcpy2DAsync(At(image_rows, kGrid * hidden), (kGrid + 1) * row_bytes,
                         newline_rows.data(), row_bytes, row_bytes, kGrid,
                         hipMemcpyDeviceToDevice, stream),
        "place unlimited-svg image newlines");
    native::Check(
        hipMemcpyAsync(At(image_rows, (kImageRows - 1) * hidden),
                       separator.data(), row_bytes, hipMemcpyDeviceToDevice,
                       stream),
        "place unlimited-svg view separator");
    observe("image_rows", image_rows.data(), kImageRows, hidden, bf16);
    return {image_rows.data(), kImageRows, hidden};
  }
};

VisionEncoder::VisionEncoder(const TensorLookup& tensors, native::Blas& blas)
    : impl_(std::make_unique<Impl>(tensors, blas)) {}
VisionEncoder::~VisionEncoder() = default;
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
