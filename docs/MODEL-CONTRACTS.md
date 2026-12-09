# Unlimited-SVG model contract

Draft written by the scaffold from the implementation plan. The "Confirmed by"
column is filled by the integrator with the test or measurement that confirms
each row; an empty cell means not yet confirmed.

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
| Sampling | provider default greedy (temperature 0, top_k 0, top_p 1, min_p 0, repeat penalty 1); request `temperature`, `top_p`, `seed` honoured by Gufo's sampler |
| Stop | EOS id 1, not emitted as text; otherwise the client's `max_tokens` or the context end |
| Context | native 32768; `--context N` for 1061 <= N <= 32768 |
| Output | the model's raw text, unmodified; pieces are raw bytes |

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
| CLIP quick-GELU | `bf16(h * bf16(sigmoid(bf16(1.702 * h))))` | |
| CLIP residual adds | `x += float(bf16 value)` | |
| Projector input | `bf16(clip_out)` then `sam_out` | |
| Projector | `LinearBias`, [bf16] | |
| Decoder RMSNorm | `bf16(weight * bf16(x * rsqrt(mean(x^2) + eps)))`, PyTorch reduction order | |
| Decoder q, k, v, o | BF16 GEMMs, no bias | |
| RoPE | NeoX rotate-half, inverse frequencies from `rope_table.hpp`, `cos`/`sin` rounded to BF16 | |
| Attention | BF16 QK, `bf16(score * scale)`, causal mask, FP32 softmax rounded to BF16, BF16 PV; one-query contiguous value copy | |
| Dense MLP (layer 0) | packed gate/up GEMM, `bf16(bf16(silu(g)) * u)`, down GEMM | |
| Router | BF16 gate GEMM, FP32 softmax, top 6 by repeated maximum (lower id wins ties), no renormalisation | |
| Expert sum | `bf16(sum_s float(e_s) * w_s)`, FP32, association `kExpertSumOrder` (to be settled, plan 3.9) | |
| Shared experts | packed gate/up GEMM, SwiGLU, down GEMM | |
| FFN add, residual adds | [bf16] + [bf16] -> [bf16] | |
| Head | BF16 GEMM of the last normalised row, widened to FP32 | |
| Greedy selection | device argmax, first index wins ties, non-finite skipped | |

## Deviations from the reference

- The vision tower is not bit-identical: the reference's attention kernel is
  a fused library kernel, ours is hipBLASLt GEMMs plus elementwise kernels
  (gated by stage error and token agreement, see QUALITY).
- The reference skips the vision path when the normalised image sums to
  exactly zero; this extension does not replicate that.
- JPEG decoding differs from Pillow's (IDCT and chroma upsampling rounding).

## Findings

Filled by the integrator (plan 3.9): router tie at the boundary, the selected
expert-sum association, and any decoder exactness triage result.
