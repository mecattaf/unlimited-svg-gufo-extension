# Unlimited-SVG model contract

Written from the implementation plan and checked during integration. The
"Confirmed by" column names the test or measurement that confirms a row on its
own. An empty cell means no test isolates that row: the preprocessing rows are
confirmed together by gate G1 (identical bytes for PNG input), and the vision
rows are checked together by gate G2, within a tolerance and not bit for bit
(see [QUALITY.md](QUALITY.md)).

The provider targets [Baidu Unlimited-SVG](https://huggingface.co/baidu/Unlimited-SVG/tree/b639846504cd82058351bd2db65da17c4a848b6c),
revision `b639846504cd82058351bd2db65da17c4a848b6c`: a DeepEncoder vision
tower (SAM ViT-B at 2048 and CLIP-L on SAM features), a linear projector and a
DeepSeek-V2 mixture-of-experts decoder (12 layers, width 1280, 10 heads of
128, 64 routed and 2 shared experts, 6 per token, first layer dense). The
input is the publisher's original BF16 safetensors checkpoint, one shard; no
conversion or quantization.

The reference is the upstream Python run with transformers 4.46.3 and torch
2.13.0+rocm10.1.0 (git `a8ec1f47c5b233927bf23f5cd8f68db3475af226`) under
`torch.autocast("cuda", bfloat16)` on gfx1151.

Notation: **[bf16]** a value rounded to BF16, round to nearest even;
**[f32]** FP32.

## Request contract

| Aspect | Contract |
| --- | --- |
| Request | exactly one `user` message with exactly one image part; text, after trimming ASCII whitespace, empty, `SVG:`, `<image>SVG:` or `<image> SVG:`; no `tools` |
| Prompt | always the fixed 1060 ids `[0] + [128815]*1057 + [125430, 28]`; no tokenizer runs on user text |
| Rejected | no image, more than one image, a system or assistant message, other text, `tools`: `std::invalid_argument` (HTTP 4xx); `Tokenize` throws |
| Sampling | provider defaults (`SamplingDefaults`, every control set): temperature `kDefaultTemperature` (0.5 from 0.2.0, the makers' demo setting; a request's temperature 0 is greedy, the model card's run), top_k 0, top_p 1, min_p 0, repeat penalty 1; Gufo resolves a request's fields over them, so a temperature-only request keeps top_k 0, top_p 1, min_p 0. Every control Gufo parses (`temperature`, `top_k`, `top_p`, `min_p`, `min_keep`, `seed`, `repeat_penalty`, `repeat_last_n`, `frequency_penalty`, `presence_penalty`, `logprobs`) is applied by Gufo's sampler on the host path; the device argmax is used only when the sampler says an unmodified argmax is exact. Fields Gufo does not parse (vLLM's `repetition_penalty`, `no_repeat_ngram_size`, `min_tokens`, ...) never reach the runner |
| Stop | EOS id 1, not emitted as text; with the loop guard (on by default from 0.2.0; `--svg-loop-guard off` turns it off), before a selection when the generated tokens end in a loop (`generation.hpp`: last 256 repeat with period <= 8, checked when the count is a multiple of 16), reported as a plain stop; not with `stop_at_eos` off; otherwise the client's `max_tokens` or the context end |
| Context | native 32768; `--context N` for 1061 <= N <= 32768 |
| Output | `--svg-canvas source` (default): the model's text with the root `<svg>` tag rewritten to the source size (below); `--svg-canvas model`: the model's raw text, unmodified. Pieces are raw bytes; while the root tag is undecided the runner holds them (`HeldText`) |

## Output canvas

The network draws on `viewBox="0 0 1024 1024"`, the padded 2048 square at half
scale. With the source canvas, `src/unlimited_svg/svg_canvas.cpp` rewrites only
the root tag: `viewBox="X/2 Y/2 CW/2 CH/2"`, `width="W"`, `height="H"`, where
W x H is the oriented source size and (X, Y, CW, CH) the content box of
preprocessing step 6 in pixels of the 2048 canvas. An odd value prints as
`<integer>.5`. Other attributes, their order and quote characters are kept;
missing `width`/`height` are inserted before the closing `>` or `/>`. The text
is returned unchanged unless the root tag is `<svg` followed by whitespace,
quoted attributes only, exactly one `viewBox` equal to 0 0 1024 1024
(whitespace or commas, any number spelling of those values), at most one `width`
and one `height`, and ends within the first 2048 bytes, leading whitespace
included. The result does not depend on how the text is split into tokens.

Cross-check against the makers' own post-processing: their published SVG for
the bench input cad-9814b04d (480x307) wraps the raw output in
`translate(0 -86.475572519084) scale(0.46875 0.46870229007634)`, which is the
box (0, 184.5, 1024, 655). This extension gives
`viewBox="0 184.5 1024 655" width="480" height="307"` for the same input. Three
more published SVGs (charts-010e8a68, people-e9843df0, scenes-b889a604) carry
the same kind of wrapper; their boxes equal ours to within 6e-12. The only
difference is that a root viewBox scales uniformly, which is under half a
source pixel.

## Rounding points

| Stage | Computation | Confirmed by |
| --- | --- | --- |
| Decode | Gufo's decoder, display orientation; PNG alpha from the RGBA decode | |
| Alpha | Pillow `DIV255` composite on white: `t = c*a + 255*(255-a)`, `(((t+128)>>8)+(t+128))>>8` | |
| Contain | long side 2048, short side `max(1, round_half_even(short*2048/long))` | |
| Resize | Pillow bicubic, a = -0.5, 22-bit fixed-point coefficients, horizontal then vertical pass, `(acc + (1<<21)) >> 22` clipped | |
| Pad | gray 127, offset `round_half_even((2048 - size) * 0.5)` | |
| Pixel table | `lut[v] = bf16((float(v)/255 - 0.5) / 0.5)`; 127 -> `0xbb81` | |
| SAM position table | FP32 antialiased bicubic 64 -> 128 (ATen separable weights), [bf16] | |
| SAM global relative tables | FP32 linear 127 -> 255, [bf16] | |
| CLIP position table | row 0 unchanged; 16x16 -> 32x32 antialiased bicubic, [bf16] | |
| SAM patch embedding | GEMM with the bias inside the accumulation (`LinearBias`, beta 1), one rounding | |
| SAM position add | [bf16] + [bf16] -> [bf16] | |
| SAM LayerNorm | FP32 LayerNorm, [bf16] | |
| SAM qkv, proj, MLP | `LinearBias`, one rounding each; GELU erf form, bf16 in and out | |
| SAM relative terms | `bf16(sum_c q[c] * R[...][c])`, FP32 over 64 channels of unscaled q | |
| SAM scores | `BatchedScores`, bf16 in, [f32] out | |
| SAM bias and softmax | `scores*0.125 + float(bf16(rel_h + rel_w))`, FP32 softmax, [bf16] probabilities | |
| SAM apply | `BatchedApply`, bf16 in, [bf16] out | |
| SAM neck LayerNorm2d | `u = bf16(mean)`, `d = bf16(x - u)`, `s = mean_f32(d*d)`, `bf16(w * (d / sqrtf(s + 1e-6)) + b)` | |
| SAM 3x3 convolutions | im2col plus GEMM, [bf16] | |
| CLIP embeddings | `bf16(float(e) + float(pos))` | |
| CLIP residual stream | [f32]; pre-layer norm kept in FP32 | |
| CLIP layer norms | FP32 LayerNorm, [bf16] before each GEMM | |
| CLIP quick-GELU | `bf16(h * sigmoid(1.702 * h))`, all FP32, one rounding (the scripted `quick_gelu` returns FP32 under autocast; fc2's cast rounds it) | I1 harness: equal to the scripted function under autocast after rounding, 0 of 4,198,400 differ, calls 0-4 (2026-12-09) |
| CLIP residual adds | `x += float(bf16 value)` | |
| Projector input | `bf16(clip_out)` then `sam_out` | |
| Projector | `LinearBias`, [bf16] | |
| Decoder RMSNorm | `bf16(weight * bf16(x * rsqrt(mean(x^2) + eps)))`, PyTorch reduction order | T6-decoder: every layer output and final_norm bit-identical (2026-12-09) |
| Decoder q, k, v, o | BF16 GEMMs, no bias | T6-decoder layer.0/1.attn_out bit-identical (2026-12-09) |
| RoPE | NeoX rotate-half, inverse frequencies from `rope_table.hpp`, `cos`/`sin` rounded to BF16 | I1 RoPE harness: angle, cos and sin equal LlamaRotaryEmbedding on the GPU for positions 0..1059 (2026-12-09) |
| Attention | BF16 QK, `bf16(score * scale)`, causal mask, FP32 softmax rounded to BF16, BF16 PV. Prefill: Torch's two strided-batched hipBLASLt problems (batch = heads, head-major scores and PV result, then the transpose copy); decode: per-head QK, then PV as one strided-batched product read in place from the token-major value cache (0.2.0; 0.1.0 copied the values to the `repeat_kv().contiguous()` layout first, which with equal head counts is a layout change only) | prefill: I1 attention harness, 1060 x 1060 x 10 x 128, scores, probabilities and output bit-identical to LlamaAttention eager (2026-12-09); decode: same harness, one query at 1060 keys, bit-identical (0.1.0's copy); with the in-place PV, T6-decoder's 69 stage files byte-identical to 0.1.0's and T7 unchanged (2026-12-09) |
| Dense MLP (layer 0) | separate gate and up GEMMs (the reference's M = 6848), `bf16(bf16(silu(g)) * u)`, down GEMM | T6-decoder layer.0.mlp_out bit-identical (2026-12-09) |
| Router | BF16 gate GEMM, FP32 softmax, top 6 by repeated maximum (lower id wins ties), no renormalisation | T6-decoder: ids and FP32 weights of layers 1-11 bit-identical for all 1060 x 6 entries (2026-12-09) |
| Expert sum | `bf16(sum_s float(e_s) * w_s)`, FP32, association `kExpertSumOrder` = `kThreadVt4`: `(((e0+e4)+(e1+e5))+e2)+e3`, PyTorch's `Reduce.cuh` per-thread reduction with four accumulators (see Findings) | offline: equal to the captured `moe_infer` result for all 1,356,800 sums of layers 1, 2 and 3; T6-decoder layer_01..11_out bit-identical (2026-12-09) |
| Shared experts | separate gate and up GEMMs (M = 1792), SwiGLU, down GEMM | T6-decoder layer.1.mlp_out bit-identical (2026-12-09) |
| FFN add, residual adds | [bf16] + [bf16] -> [bf16] | T6-decoder layer_00..11_out bit-identical (2026-12-09) |
| Head | Prefill: one BF16 GEMM over all 1060 normalised rows (Torch's problem, M 129280, N 1060), the last row widened to FP32; decode: the one row | T6-decoder final_norm and logits steps 0-7 bit-identical (129,280 of 129,280 each); T7 teacher-forced 775/775 and free run identical to the reference, 775 ids and EOS (2026-12-09) |
| Greedy selection | device argmax, first index wins ties, non-finite skipped | T7 free run: 775 ids and EOS identical (2026-12-09) |

The table above is `--svg-precision bf16`. In `--svg-precision fp32` (the
default from 0.2.0) the vision tower and the decoder compute PyTorch's
`model.float()` forward with autocast off (the reference: the card's code with
the weights widened, eager `LlamaAttention` in the decoder, the default SDPA
backend in the vision tower), up to FP32 summation order; they do not claim
PyTorch's bits:

| Stage | fp32 computation |
| --- | --- |
| Pixels, position tables | the same as bf16 (pixels are the card's BF16 values widened); the SAM and CLIP position tables are the same interpolations without the final BF16 rounding |
| Vision GEMMs and convolutions (SAM patch embedding, qkv, proj, MLPs, neck, both stride-2 convolutions, CLIP, projector) | `native::FloatBlas`: FP32 hipBLASLt over the bf16 weights widened exactly into a scratch buffer just before each GEMM; FP32 inputs and outputs |
| Vision attention | FP32 scores and relative-position terms, FP32 softmax in place, FP32 apply; the SAM global blocks in the bf16 path's 1024-row chunks |
| Vision norms, activations, residuals | FP32 LayerNorm (rows and 2-D), GELU, quick-GELU and adds, no rounding |
| Embeddings | the bf16 table row widened exactly; image rows are the FP32 vision tower's FP32 rows |
| GEMMs of up to 8 rows (every decode step; prefill experts with few rows) | `detail::GemvF32`: one wave per output column reads the bf16 weights once, widens them exactly and accumulates `input * weight` with FP32 fused multiply-adds (eight per lane and step), then adds the 32 lane sums by a butterfly. FP32 arithmetic in another order than PyTorch's GEMM (0.2.0 speed work, plan 10 N5) |
| Other GEMMs (q, k, v, o, MLPs, experts, router, head) | `Blas::LinearF32`: the FP32 input split exactly into three bf16 terms, each multiplied with the bf16 weights by hipBLASLt (bf16 in, FP32 accumulate and out; every product exact), partials added `(p3 + p2) + p1`. Weights stay bf16 in memory. The products are exact, but hipBLASLt's sums on gfx1151 are not IEEE: some exact results move one ulp toward -infinity (an identity weight returns 4 of 96 FP32 inputs one ulp low; native_ops_test, 2026-12-09) |
| RMSNorm | `w * (x * rsqrtf(sum(x^2) * (1/width) + eps))`, FP32 |
| RoPE | the bf16 path's FP32 angle, `cosf`/`sinf` not rounded, `x*cos + (-y)*sin` each product rounded on its own |
| Attention | Prefill and chunks: FP32 QK (hipBLASLt FP32, read in place from the token-major FP32 KV), `/ sqrtf(head_dim)`, causal mask, FP32 softmax, FP32 PV. One-query decode: `detail::DecodeAttentionF32`, split-K over spans of 256 keys (one span up to 512 keys, at most 128 spans): per wave an online FP32 softmax of `dot / sqrtf(head_dim)` with `expf`, merged across waves and then across spans by the running maximum and sum |
| KV cache, hidden frontier | FP32 rows |
| MLP | `silu(g) * u` in FP32, gate and up as one GEMM over the packed weights |
| Router, expert sum | FP32 logits, the same softmax and top-k kernel; the same `kThreadVt4` association without the final rounding |
| Residual and FFN adds, final norm, logits | FP32; logits of the selected rows only |

## Deviations from the reference

- The bf16 vision tower is not bit-identical: the reference's attention
  kernel is a fused library kernel, ours is hipBLASLt GEMMs plus elementwise
  kernels (gated by stage error and token agreement, see QUALITY). In fp32
  neither tower claims bits; both are gated by stage error against the FP32
  PyTorch run (QUALITY, gates D and V).
- The reference skips the vision path when the normalised image sums to
  exactly zero; this extension does not replicate that.
- JPEG decoding differs from Pillow's (IDCT and chroma upsampling rounding).
- WebP: Gufo's decoder drops alpha without compositing and ignores the EXIF
  orientation, where the reference composites on white and applies
  `exif_transpose`; `PrepareImage` refuses a WebP that declares alpha (the
  VP8L alpha bit, else the VP8X alpha flag or an ALPH chunk, as libwebp's
  `WebPGetFeatures`) or whose EXIF chunk has an orientation from 2 to 8.

## Findings

Integration round 1 (2026-12-09, the gfx1151 qualification machine,
cad-9814b04d, reference embeddings injected unless stated).

- **hipBLASLt problem shapes decide the bits.** hipBLASLt's BF16 GEMMs on
  gfx1151 do not sum exactly (an exact cancellation leaves about one FP32 ulp
  of the largest term, for every heuristic algorithm), so two calls that
  compute the same product with different problem descriptors (batch count,
  leading dimensions, packed M) can round differently. Bit parity therefore
  needs Torch's own descriptors. A census with `HIPBLASLT_LOG_MASK=32` of the
  reference and of the probe (3 generated tokens) found:
  - prefill attention: Torch issues one strided-batched QK and one PV (batch
    10, head-major scores); ours issued ten per-head calls. Fixed: the output
    of layer 0 attention went from 3,919 differing elements to 0.
  - gate/up: the reference issues separate gate and up GEMMs; ours were
    packed. Fixed (`kPackedGateUp = false`): layer 0 MLP exact.
  - lm_head: the reference multiplies all 1060 prompt rows at prefill
    (M 129280, N 1060); ours only the last row. Torch's own N = 1 product of
    the last row differs from the last row of its N = 1060 product in 59 of
    129,280 logits (max 0.0625; round 2 capture). Fixed in round 2: prefill
    projects every row into a 1060 x 129280 BF16 buffer (274,073,600 bytes,
    counted in `ScratchBytesForRows`) and widens the last row.
  - vision: every biased Linear uses the hipBLASLt bias epilogue (BF16 bias
    vector, beta 0); ours preloads the bias and uses beta 1. SAM relative
    position terms are batched GEMMs in the reference. SAM and CLIP attention
    are fused SDPA kernels in the reference (no hipBLASLt call). Open.
  - matching already: q/k/v/o, dense down, router gate, decode PV, decode
    lm_head; decode QK differs in layout (per-head, token-major K) but a
    harness at 1060 keys gives bit-identical scores and output.
- **Router tie rule (3.9 item 1).** With exact layer-1 input, the ids of all
  1060 x 6 routing decisions equal the capture; no boundary tie occurred in
  this input, so the lower-id rule is consistent but not exercised by it.
- **Expert-sum association (3.9 item 2).** In round 1, layer_01_out differed
  from the reference in 6 elements with `kSerial`, 5 with `kBlockY4` and 2 with
  `kPairwise`. Round 2 captured `moe_infer`'s own inputs and result for layers
  1-3 (a scratch wrapper around `tools/reference/reference_run.py`; the
  recomputed result equals the real one) and tested all 945 distinct trees
  over the six FP32 products: exactly one equals the captured result in all
  1,356,800 sums of each layer, `(((e0+e4)+(e1+e5))+e2)+e3`. It is PyTorch's
  `Reduce.cuh` `thread_reduce` with `vt0 = 4`: with six values per output
  (fewer than 16 per `block.y` thread) the y dimension of the block splits
  outputs, not inputs, so one thread sums all six with four accumulators that
  start at +0 and are combined in order. The plan's `kBlockY4` assumed the
  block-y tree. `kExpertSumOrder = kThreadVt4`; `text_ops_test` has a case
  where all four orders give different BF16 results.
- **Decoder status (round 2, 2026-12-09):** with the reference embeddings
  injected, every stage is bit-identical: layer.0/1 attention and MLP outputs,
  layer_00..11_out, the router ids and FP32 weights of all 11 MoE layers,
  final_norm and logits steps 0-7. Teacher forcing agrees at 775 of 775
  positions, and the free run reproduces the reference's 775 ids and EOS.
- **Vision (T6, round 1, before the quick-GELU fix):** pixels and both
  position tables exact; sam_out relative L2 0.0070; clip_out 0.064, projected
  0.056 (above the original G2 bound of 5e-2). SAM patch
  embedding already differs (the reference's conv is not a GEMM); CLIP's error
  grows from 0.007 (layer 0) to 0.064 (layer 23), sharply after layer 15.
  After the fix (build 13): clip_out 0.0627 and projected 0.0554 relative L2,
  median row errors 0.0107 and 0.0085; that passes G2 as restated in plan
  amendment A3 (`docs/artifacts/stage-parity-vision.json`).
- **CLIP quick-GELU (round 2).** Upstream's `quick_gelu` is a
  `torch.jit.script` function. Under autocast every call returns FP32 equal
  to `x * torch.sigmoid(1.702 * x)` computed in FP32 (0 of 4,198,400 differ;
  calls 0 to 4), so the only rounding is fc2's autocast cast. Without
  autocast, the profiling executor fuses it after the first call into an NNC
  kernel `x * (1/(1 + expf(0 - x * 1.703125f)))` (the constant rounded to
  BF16), which does not apply here. Plan 3.4's eager three-rounding form
  differed after rounding in 1,607,758 of 4,198,400 values. Fixed:
  `QuickGelu` is all FP32 with one rounding. clip_out 0.0637 -> 0.0627.
- **Vision sensitivity (round 2, cad-9814b04d).** Replaying each SAM and
  CLIP layer from the reference's own input reproduces it exactly; with our
  attention arithmetic the per-layer error is 0.0007 to 0.0032, consistent
  with rounding. clip_out's relative L2 is set by a few tokens: in ours the
  top 1 % of rows carry 80 % of the squared error (rows 924 and 554 at
  about 1.0), while the median row error is 0.0107. The reference's own
  tower, run from its captured pixels with SDPA forced to PyTorch's MATH
  backend instead of AOTriton, gives sam_out 0.0066 and clip_out 0.0431
  (median row 0.0101). Other attention arithmetics measured on the same
  tower land between 0.041 and 0.063: flash-style blocks of 32 keys 0.041,
  ours 0.050, all-FP32 0.061. Upstream CLIP fed our sam_out (0.0070) gives
  0.057. Teacher-forcing the reference against its own tokens with only its
  vision SDPA changed gives 89.6 % (MATH) and 89.9 % (our arithmetic) on
  charts-19b91e6d, and 96.3 % and 95.6 % on cad-9814b04d. Ours end to end
  gives 88.6 % and 96.0 %. Plan R3's lever 2 (FP32 apply) lowers each
  layer's error but raises clip_out (0.050 -> 0.061 in the tower), so it is
  not applied. Lever 3 (FP32 bias) would move away from the reference,
  because upstream passes `rel_h + rel_w` to SDPA as a BF16 tensor.
  Emulating AOTriton's arithmetic (exp2 with a running maximum over blocks
  of 32 keys, unnormalised BF16 probabilities, FP32 normaliser) matches
  SAM's windowed block 1 for 99.2 % of outputs. It matches the global
  blocks for only 75 % of outputs, and it moves the tower from 0.050 to
  0.041. It is not implemented; that would be a new softmax arithmetic
  plus an FP32 apply. These figures, with the run behind each, are in
  `docs/artifacts/vision-floor.json`; `tools/reference/reference_math_tower.py`,
  `reference_vision_replay.py` and `reference_teacher_forced.py` reproduce
  the reference's side (commands in `docs/RELEASING.md`).
