# Quality

What was measured for unlimited_svg 0.2.0, against what, and what was not.
Every number here comes from a retained run and is recorded in a file under
[artifacts/](artifacts/); each section names its file. The runs themselves
(probe dumps, logs, generated SVGs) stayed on the qualification machine; the
artifacts name them by path relative to its scratch directory.

0.2.0 adds `--svg-precision fp32|bf16`. `fp32`, the default, computes the
activations in FP32 from the BF16 weights; `bf16` is 0.1.0's path unchanged,
the model card's BF16 arithmetic (its decoder bit-identical to PyTorch's, its
vision tower within tolerance). Sections 1 to 6 below are 0.2.0's; the sections
after [0.1.0 measurements](#010-measurements-the-bf16-path) are 0.1.0's and
still describe the `bf16` path.

In short: in `fp32`, the default, the extension's greedy outputs on the
makers' showcase are PyTorch FP32's, token for token on the eight short
inputs, and score 1.4 dB against the input and 1.7 dB against the published
SVG above 0.1.0 on them (gate R); every decoder stage is within 1.9e-5 of
PyTorch FP32 and every vision stage within 6.3e-5 (gates D and V). `bf16`,
greedy, is 0.1.0 byte for byte. Decoding is faster than 0.1.0 at every context length
in both modes (gate S); the first token takes about 1.8 s longer in `fp32`.
A request without a temperature now samples at 0.5, which finished all four
long inputs with three seeds where greedy finished two, and the loop guard is
on by default (section 3).

This is not a match for the makers' showcase. The SVGs the makers published
still score above every run measured here on average: 20.40 dB against the
input on the short eight, 2.55 dB above `fp32` greedy (17.85) and above each
sampled seed (18.02 to 18.28); 20.90 dB on the ten inputs valid in every
column, against 18.39 dB for `fp32` (section 1).

The release commit was installed from its URL and offline, built, and its
CPU tests run, without GPU access; the GPU results above come from two
builds of the same module sources, and no generation ran from the release
commit itself. Loading can hang on a cold page cache under heavy IO (a
known limit). Both are in
[section 6](#6-the-release-commit-known-limits-and-what-was-not-verified).

## 0.2.1

0.2.1 has the source code of 0.2.0 (`src/` and `tests/` are unchanged) and adds
[benchmarks](BENCHMARKS.md). Checked on 2 January 2027 with Gufo 0.46.0
(`bfb658d`, extension API 0.3.154) on a Radeon 8060S, from the installed commit
`577900818e2362bf777ef72fd9ff62181c389d2b`:

- **Unit tests:** all 12 pass, 4 of them on the GPU.
- **Server:** all 19 checks of `tools/serving_check.py` pass in `fp32`. In
  `bf16` 17 of 18 pass. The other one, `max_tokens`, stops inside the root tag
  after 16 tokens and needs the model's raw text to compare with
  (`--expect-raw`), which was given only for `fp32`.
- **Output:** 0.2.0 and 0.2.1, both on Gufo 0.46.0, gave the same bytes for the
  two sample images (greedy) and for one seeded request, in both precisions.
  In `fp32` the diagram is also byte for byte the one in
  [example/](example/sample-diagram.svg).
- **Loading:** every load finished: about 7 seconds from a local disk, and up
  to 2 minutes from a busy NFS mount. The hang seen with 0.2.0
  ([section 6](#6-the-release-commit-known-limits-and-what-was-not-verified))
  did not come back, and the loading code is the same, so it stays a known
  limit.

The showcase, the comparison with PyTorch and the long drawings were not run
again. Everything below is 0.2.0's.

## 1. The showcase rubric

The rubric is the makers' showcase: twelve inputs from their public case
gallery and the SVGs they published for them (neither is in this repository;
the tools take their paths). An output is scored two ways with the bench's
renderer and metrics (`tools/rubric.py score`): against the input image and
against the render of the published SVG, both on the source image's area of
the padded square. Before rendering, later duplicates of an `id` are renamed
so that `url(#x)` means what a browser shows (without that, every portrait
output scored 5.6 dB). Completion counts too: the output ends with the
end-of-sequence token and parses as XML. Means are taken over the inputs where
every column has a valid SVG. `tools/rubric_table.py` makes the tables.

Columns: **published**, the makers' SVG against the input; **PyTorch BF16**,
the model card's run (the bench reference); **PyTorch FP32**, the same with
every weight widened to FP32 and autocast off
(`tools/reference/reference_run.py --vision fp32 --decoder fp32`);
**0.1.0**, the extension 0.1.0's retained free runs (probe, `prepared.png`,
model canvas); **`bf16`** and **`fp32`**, this release through the HTTP
server from the original files (`tools/rubric.py send`, model canvas,
greedy, `max_tokens` 30000). Cells: PSNR against the input / against the
published SVG (dB), then the token count; "no SVG" when the output does not
end with the end-of-sequence token and parse. SSIM is in
[rubric.json](artifacts/rubric.json).

| Input | Tier | Published | PyTorch BF16 | PyTorch FP32 | 0.1.0 | `bf16` | `fp32` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| charts-19e595f4 | small | 22.02 | 18.75 / 19.00 (806) | 17.69 / 18.11 (758) | 15.55 / 15.58 (920) | 16.20 / 16.76 (803) | 17.69 / 18.11 (758) |
| cad-9814b04d | small | 16.64 | 15.20 / 15.74 (775) | 16.73 / 17.57 (770) | 16.22 / 17.11 (802) | 16.22 / 17.11 (802) | 16.73 / 17.57 (770) |
| architecture-6e8bdc68 | small | 19.86 | 16.17 / 15.73 (868) | 20.25 / 19.32 (870) | 15.56 / 14.87 (875) | 15.56 / 14.87 (875) | 20.25 / 19.32 (870) |
| charts-19b91e6d | small | 28.17 | 19.52 / 19.28 (642) | 23.19 / 22.94 (652) | 18.78 / 18.55 (685) | 18.78 / 18.55 (685) | 23.19 / 22.94 (652) |
| charts-010e8a68 | medium | 18.00 | 16.14 / 16.57 (1397) | 17.57 / 19.10 (1525) | 16.80 / 17.34 (1460) | 16.80 / 17.34 (1460) | 17.57 / 19.10 (1525) |
| architecture-bc5b09f1 | medium | 17.56 | 11.82 / 11.30 (2486) | 14.41 / 13.71 (1961) | 15.13 / 14.01 (2187) | 15.13 / 14.01 (2187) | 14.41 / 13.71 (1961) |
| science-364cf011 | medium | 18.52 | 13.86 / 13.44 (3088) | 14.67 / 14.36 (3215) | 15.98 / 15.59 (3243) | 15.98 / 15.59 (3243) | 14.67 / 14.36 (3215) |
| cad-212c653c | medium | 22.41 | 16.83 / 17.22 (3091) | 18.27 / 18.97 (3152) | 17.33 / 17.78 (3246) | 17.33 / 17.78 (3246) | 18.27 / 18.97 (3152) |
| calligraphy-b2036e4c | hard | 25.66 | 20.37 / 19.60 (8484) | 21.15 / 20.19 (8077) | 20.81 / 19.96 (8618) | 21.37 / 20.50 (8348) | 21.20 / 20.32 (7537) |
| people-e9843df0 | hard | 20.20 | 20.15 / 22.88 (10969) | 19.78 / 23.64 (11048) | 20.12 / 23.49 (10521) | 20.13 / 22.56 (12341) | 19.90 / 23.22 (12375) |
| scenes-b889a604 | hard | 17.72 | 17.00 / 18.54 (9883) | 17.57 / 19.04 (9040) | 17.83 / 19.35 (10761) | 17.71 / 19.56 (10118) | no SVG: ends, but invalid XML (8290) |
| nature-1056d11e | hard | 17.16 | no SVG (30000) | no SVG (20000, the cap of that run) | no SVG (30000) | no SVG (30000) | no SVG (30000) |

| Mean | Inputs | Published | PyTorch BF16 | PyTorch FP32 | 0.1.0 | `bf16` | `fp32` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| short eight | 8 | 20.40 | 16.04 / 16.04 | 17.85 / 18.01 | 16.42 / 16.35 | 16.50 / 16.50 | **17.85 / 18.01** |
| the 11 with a valid SVG in the PyTorch and 0.1.0 columns | 11 | 20.61 | 16.89 / 17.21 | 18.30 / 18.81 | 17.28 / 17.60 | 17.38 / 17.69 | (10 valid) |
| the 10 with a valid SVG in every column | 10 | 20.90 | 16.88 / 17.08 | 18.37 / 18.79 | 17.23 / 17.43 | 17.35 / 17.51 | 18.39 / 18.76 |

The published SVGs score above every run on all three means: on the short
eight by 2.55 dB over `fp32` and PyTorch FP32 and by 4.36 dB over the card's
BF16 run. Per input, greedy `fp32` scores above the published drawing on two
of the short eight (`cad-9814b04d` 16.73 against 16.64, `architecture-6e8bdc68`
20.25 against 19.86) and below it on the other six and on both valid long
inputs. The sampled runs of section 3 do not close the gap either (18.02 to
18.28 dB on the short eight). The published column is the makers' SVG
scored against the input (`published_vs_input` in
[rubric.json](artifacts/rubric.json)); the means are over the same inputs as
the other columns.

Noise. Runs that are equally valid renderings of one BF16 arithmetic differ
per input by an RMS of 1.59 dB against the input and 1.69 dB against
the published SVG (the card's run, the same with PyTorch's MATH attention backend in the vision tower, and 0.1.0, on the short eight); a difference of two
8-input means therefore has a standard error of about 0.56 and
0.60 dB. The paired differences, mean ± standard error over the inputs
valid in both:

| Against PyTorch BF16 | n | PSNR vs input | PSNR vs published |
| --- | --- | --- | --- |
| PyTorch FP32, short eight | 8 | +1.81 ± 0.58 | +1.98 ± 0.52 |
| PyTorch FP32, the 11 inputs with a valid SVG | 11 | +1.41 ± 0.47 | +1.60 ± 0.42 |
| 0.1.0, short eight | 8 | +0.38 ± 0.70 | +0.32 ± 0.69 |
| 0.1.0, the 11 inputs with a valid SVG | 11 | +0.39 ± 0.50 | +0.39 ± 0.50 |
| `bf16`, short eight | 8 | +0.46 ± 0.64 | +0.47 ± 0.59 |
| `bf16`, the 11 inputs with a valid SVG | 11 | +0.49 ± 0.46 | +0.48 ± 0.43 |
| `fp32`, short eight | 8 | +1.81 ± 0.58 | +1.98 ± 0.52 |
| `fp32`, the 10 inputs with a valid SVG | 10 | +1.51 ± 0.51 | +1.69 ± 0.46 |

## 2. Gates for `fp32`

| Gate | Requirement | Result |
| --- | --- | --- |
| D decoder, FP32 PyTorch embeddings injected (`cad-9814b04d`) | every stage within 1e-4 relative L2 of the FP32 PyTorch run; router ids identical; teacher-forced >= 99.9 %; free run identical or first differing at a logit margin below 1e-4 | **pass.** Every captured stage at most 1.88e-5 (layer outputs 6.8e-6 to 1.53e-5, final norm 1.47e-5, logits of steps 0 to 7 1.3e-6 to 1.45e-5); router top-6 sets identical in 11,660 of 11,660 rows; teacher-forced 770 of 770; free run 770 ids and the end-of-sequence token identical |
| V vision (`cad-9814b04d`) | `sam_out`, `clip_out`, `projected`, `image_rows` within 1e-3 relative L2 of the FP32 PyTorch tower (target 1e-5), median row error likewise | **pass.** Pixels and both position tables bit-identical. `sam_out` 2.7e-6 (median row 2.3e-6), `clip_out` 6.3e-5 (3.7e-6), `projected` and `image_rows` 5.9e-5 (3.0e-6 and 2.9e-6). The 1e-5 target is met for `sam_out` and for every median row error, not for the relative L2 of the last three |
| R rubric, short eight | 8/8 valid; mean PSNR against the input and against the published SVG each >= 1.0 dB above 0.1.0's and no more than 0.7 dB below PyTorch FP32's | **pass.** 8/8 valid; 17.85 / 18.01 dB, +1.43 ± 0.78 / +1.66 ± 0.73 dB above 0.1.0; equal to PyTorch FP32 (the same tokens on all eight) |
| P token parity | per input: identical to PyTorch FP32, or first divergence and its margin (any margin above 1e-3 is a bug) | **no bug flag.** 8 of 8 short inputs identical; the three long photos, fed the reference's own pixels, first diverge at tokens 6900, 3312 and 1230 where the reference's margin is 6.9e-5, 1.4e-4 and 1.5e-5 |
| S speed and memory | decode rate not below 0.1.0's at 2k and 8k tokens, >= 0.9 of it at 16k and 31.5k; first token and peak memory reported | **pass** in both modes; first token is slower in `fp32` (below) |
| G6 determinism | identical ids on two runs, both modes | **pass.** `cad-9814b04d` from the image, twice per mode: `fp32` 770 ids identical (and equal to PyTorch FP32's), `bf16` 802 ids identical (and equal to 0.1.0's) |

Sources: [gates-0.2.0.json](artifacts/gates-0.2.0.json) (each gate with its
run and log), [reference-fp32.json](artifacts/reference-fp32.json) (the FP32
PyTorch reference of D, V and P: one capture of `cad-9814b04d` with every
stage, and greedy outputs for the eleven inputs that finish).

Fed by this extension's own FP32 vision tower instead of the reference's
embeddings, the decoder's router entries equal the reference's in all but 3
of 69,960 (two in layer 4, one in layer 5), and the logits of steps 0 to 7 are
within 6.1e-5 relative L2 (largest absolute difference 1.1e-3, against 2.8e-4
with the reference's embeddings); from the image, teacher-forced agreement is
770 of 770 and the free run is the reference's 770 ids.

| Gate R | PSNR vs input | PSNR vs published | Valid |
| --- | --- | --- | --- |
| 0.1.0 (retained, scored by `tools/rubric.py`) | 16.42 | 16.35 | 8/8 |
| PyTorch FP32 | 17.85 | 18.01 | 8/8 |
| `fp32` through the server | **17.85** | **18.01** | **8/8** |
| requirement for `fp32` | >= 17.42 (0.1.0 + 1.0; PyTorch FP32 - 0.7 is 17.15) | >= 17.35 (0.1.0 + 1.0; PyTorch FP32 - 0.7 is 17.31) | 8/8 |

Means over the short eight (`charts-19e595f4`, `cad-9814b04d`,
`architecture-6e8bdc68`, `charts-19b91e6d`, `charts-010e8a68`,
`architecture-bc5b09f1`, `science-364cf011`, `cad-212c653c`).

Gate P compares the served text with the decoded ids of the PyTorch FP32 run
(`nature-1056d11e` is left out: that run does not finish). The margin is the
reference's top-1 minus top-2 logit at the first token where the texts part.

| Gate P, input | Sent as | Tokens `fp32` / PyTorch FP32 | First divergence | Reference margin there |
| --- | --- | --- | --- | --- |
| the short eight | original file | the same on each (12,903 in all) | none: identical text | |
| calligraphy-b2036e4c | `prepared.png` | 8828 / 8077 | token 6900 | 6.9e-5 |
| people-e9843df0 | `prepared.png` | 11718 / 11048 | token 3312 | 1.4e-4 |
| scenes-b889a604 | `prepared.png` | 8077 / 9040 | token 1230 | 1.5e-5 |

The three long inputs are JPEG files. Sent as the original JPEG, Gufo's
decoder gives slightly different pixels from Pillow's, and they part from the
reference at tokens 131, 140 and 385 (reference margins 0.0044, 0.011 and
0.015): a different input, not a parity measure. Sent as the PNG the reference
itself was given, they first part at near-ties, all below 1e-3 and two below
1e-4. FP32 sums in a different order from PyTorch's (the GEMMs, the split-K
decode attention) move a logit by up to about 1e-3, so over thousands of
tokens a near-tie eventually flips.

| Gate S | 2k | 8k | 16k | 31.5k | First token | Peak memory |
| --- | --- | --- | --- | --- | --- | --- |
| 0.1.0 | 93.3 tok/s | 61.3 tok/s | 41.5 tok/s | 25.6 tok/s | 2.05 s | 11.64 GB |
| requirement for `fp32` | 93.3 | 61.3 | 37.4 | 23.0 | reported | reported |
| `bf16` | 103.9 | 85.6 | 65.0 | 39.8 | 2.63 s | 11.64 GB |
| `fp32` | 99.3 | 80.5 | 52.4 | 32.5 | 5.26 s | 13.62 GB |

`t11` in both modes: the sample diagram, context 32768, 31,708 tokens with the
end-of-sequence token ignored; the rate at N tokens is 500 tokens over the
time of the 500 before N. Peak memory is the process's own (amdgpu fdinfo, GTT
plus VRAM): 1.046 times the resource claim printed at load in `fp32`
(13.02 GB), 1.055 in `bf16` (11.03 GB). `fp32` holds FP32 keys and values,
twice the bytes per cached token (122,880 against 61,440). The two runs started
at a 1-minute load average of 13.1 (`fp32`) and 6.7 (`bf16`) from another
user's jobs on the machine, so their first-token times are high. On a
quiet machine (T12, section 5) `fp32` takes 3.88 s from the image file to the
first token of `cad-9814b04d` (median of three), against 2.04 s for 0.1.0.
The FP32 vision tower alone takes 3.07 s of that (steady state, three timed
repeats of the tower, load average 3.9; `bf16` 1.82 s) and the FP32 prefill
of the 1060-token prompt 0.61 s (`bf16` 0.08 s). Plan 10's fallback N3, an
FP32 decoder on the BF16 tower, was to apply if FP32 vision cost more than
4 s; at 3.07 s the tower stays FP32.

## 3. Long inputs and generation settings

The four long inputs (`calligraphy-b2036e4c`, `people-e9843df0`,
`scenes-b889a604`, `nature-1056d11e`) are photos and dense images. The makers'
demo samples at temperature 0.5; their model card advises 0.5 to 0.8 for
photos and 0 to 0.3 for CAD drawings and diagrams. Cells: PSNR against the
input / against the published SVG (tokens).

| Input | `fp32` greedy | `fp32`, temperature 0.5, seed 1 | seed 2 | seed 3 | PyTorch FP32 greedy | PyTorch BF16 greedy |
| --- | --- | --- | --- | --- | --- | --- |
| calligraphy-b2036e4c | 21.20 / 20.32 (7537) | 20.92 / 19.95 (8284) | 20.89 / 20.15 (6139) | 21.71 / 20.67 (6979) | 21.15 / 20.19 (8077) | 20.37 / 19.60 (8484) |
| people-e9843df0 | 19.90 / 23.22 (12375) | 20.14 / 22.87 (11011) | 20.02 / 23.26 (11925) | 19.38 / 21.50 (13138) | 19.78 / 23.64 (11048) | 20.15 / 22.88 (10969) |
| scenes-b889a604 | no SVG: ends, but invalid XML (8290) | 17.71 / 19.36 (9382) | 18.01 / 20.38 (10739) | 17.91 / 19.42 (10999) | 17.57 / 19.04 (9040) | 17.00 / 18.54 (9883) |
| nature-1056d11e | no SVG (30000) | 16.68 / 17.34 (11943) | 16.57 / 17.69 (18071) | 15.99 / 16.99 (15541) | no SVG (20000, the cap of that run) | no SVG (30000) |
| valid SVG | 2 of 4 | 4 of 4 | 4 of 4 | 4 of 4 | 3 of 4 | 3 of 4 |

The greedy column is the server run of section 1. The sampled columns ran
the extension's runner through `unlimited_svg_runner_probe` (the server's
code path without HTTP, Gufo's sampler, top_k 0, top_p 1, min_p 0) from the
same original files, `fp32`, 30000 tokens at most.

Sampling at 0.5 finished every long input with every seed (12 of 12 valid
SVGs, 6,139 to 18,071 tokens), where greedy decoding finished two of four: on
`scenes-b889a604` it wrote a malformed attribute, and on `nature-1056d11e` it
draws a zigzag path whose coordinates keep drifting until the limit. No greedy
run in any runtime here has finished `nature-1056d11e` (PyTorch BF16 and
FP32, 0.1.0, both modes of 0.2.0). Where greedy did finish, the sampled
drawings score at its level: on `calligraphy-b2036e4c` 21.17 / 20.26 dB over
the three seeds against 21.20 / 20.32, on `people-e9843df0` 19.85 / 22.54
against 19.90 / 23.22.

On the short eight, sampling cost nothing measurable:

| Short eight, `fp32` | PSNR vs input | PSNR vs published | Valid | Paired against greedy |
| --- | --- | --- | --- | --- |
| greedy (gate R) | 17.85 | 18.01 | 8/8 | |
| temperature 0.5, seed 1 | 18.08 | 17.91 | 8/8 | +0.23 ± 0.36 / -0.10 ± 0.37 |
| temperature 0.5, seed 2 | 18.28 | 18.40 | 8/8 | +0.43 ± 0.40 / +0.39 ± 0.35 |
| temperature 0.5, seed 3 | 18.02 | 18.16 | 8/8 | +0.17 ± 0.21 / +0.15 ± 0.31 |
| the three seeds | 18.13 | 18.16 | 24/24 | +0.28 ± 0.30 / +0.15 ± 0.29 |

(The last row pairs each input's mean over the three seeds with its greedy
score.)

**Default temperature.** Plan 10 kept greedy decoding the default unless
sampling raised the completion rate on the four long inputs without lowering
the short-eight mean by more than the noise (0.56 / 0.60 dB, section 1). It
raised the completion from 2 of 4 to 12 of 12, and the short-eight mean went
up, not down. So from 0.2.0 a request that sends no `temperature` samples at
0.5 (`kDefaultTemperature` in `src/unlimited_svg/generation.hpp`), with top_k
0, top_p 1 and min_p 0: the makers' demo setting. A request with
`"temperature": 0` gets greedy decoding, the model card's run; every other
table in this document is greedy. Without a `seed`, Gufo draws one per
request, so the same request can come back different; with a `seed` it
repeats (the `seeded` serving check).

**Loop guard default.** Plan 10 lets the guard be on by default only if it
fires on no output that finished by itself, greedy or sampled. The guard
(`unlimited_svg_generation_test --replay`) was run over 273 token sequences:
every retained `token_ids.json` of the bench, 0.1.0, the package branches,
the scouts, the PyTorch FP32 runs and this release's runs, the 36 sampled ones
included, plus the served outputs of section 1, which keep no ids, re-encoded
with the model's `tokenizer.json` (the counts reproduce the served counts).
237 of them end with the end-of-sequence token (the longest is seed 2's
`nature-1056d11e` above), and the guard fires on none. It fires on 13 of the 36 that do not end:
the bench's and 0.1.0's `nature-1056d11e` (at tokens 21,472 and 28,016),
every long-generation run that ignores the end-of-sequence token, a scout's
`cad-212c653c` variant at 2,448, and greedy `fp32` on the prepared PNG of
`nature-1056d11e` at 11,568. It does not fire on the greedy `nature-1056d11e`
runs from the original JPEG in either mode, whose drifting zigzag is not a
repeat to it. So the guard is on by default (`kLoopGuardDefault`);
`--svg-loop-guard off` turns it off. Live, with no option, the server
stopped the prepared PNG of `nature-1056d11e` (greedy) at token 11,568 with
`finish_reason: stop` and logged `[unlimited-svg] loop guard: generation
ended after 11568 tokens; the last 256 repeat with a period of 4`. Source:
[loop-guard-replay.json](artifacts/loop-guard-replay.json).

## 4. JPEG inputs

The five JPEG inputs sent as the original file and as the prepared PNG
(plan N7):

| Input | Original JPEG | Prepared PNG |
| --- | --- | --- |
| charts-19e595f4 | 17.69 / 18.11 (758) | 17.69 / 18.11 (758), the same text |
| calligraphy-b2036e4c | 21.20 / 20.32 (7537) | 21.23 / 20.25 (8828) |
| nature-1056d11e | no SVG (30000) | no SVG (30000) |
| people-e9843df0 | 19.90 / 23.22 (12375) | 19.86 / 23.52 (11718) |
| scenes-b889a604 | no SVG: ends, but invalid XML (8290) | 14.27 / 15.47 (8077) |

`fp32` through the server, greedy, model canvas; the prepared PNG is the
bench's `prepared.png`, which Pillow decoded from the same JPEG (the pixels
the PyTorch runs saw). Gufo's JPEG decoder gives pixels up to 4 levels away
from Pillow's (0.1.0's G1). On the small chart that changes nothing. On the
three long photos it changes the drawing, as any near-tie does over thousands
of tokens, but not its level: on the three inputs valid both ways the mean
difference (PNG minus JPEG) is -0.00 ± 0.02 dB against the input and
+0.08 ± 0.12 dB against the published SVG. On `scenes-b889a604` the JPEG run
wrote a malformed attribute (`<use href=" href="#foliage" ...>`, line 174) and
does not parse; the PNG run parses but draws less well than PyTorch FP32 did
from the same pixels (it diverged from that run at token 1230, a near-tie with
a margin of 1.5e-5; gate P below). So JPEG decoding stays Gufo's, and
libjpeg-turbo is not vendored (plan N7). Sources:
[gates-0.2.0.json](artifacts/gates-0.2.0.json) (`n7_jpeg`),
[rubric.json](artifacts/rubric.json).

## 5. Tests, serving and speed of 0.2.0

Two builds of the merged sources, on the machine of the 0.1.0 measurements
below, every GPU step through `tools/dev/gpu_step.sh`. Build 1 (`next/integrate`
at `084a3da`) ran everything in sections 1 to 4 and below. Build 2 (`6915a44`)
sets the two defaults of section 3 and reformats seven C++/HIP files
(whitespace, and one include moved), and ran again what those changes could
touch: the build, `ctest`, the bit-identity runs, the default server launch,
the request parameters and the live loop guard. Later commits change
documents and artifacts only. Each result with its run and log is in
[gates-0.2.0.json](artifacts/gates-0.2.0.json).

**Build and unit tests.** The 13 targets built in a Gufo 0.41.0 source tree
with no warnings in this extension's files, both builds. `ctest -L
unlimited_svg -L cpu`: 8 of 8 pass (the loop guard's `generation` test is
new); `ctest -L unlimited_svg -L gpu`: 4 of 4 pass (`native_ops`, `session`,
`vision_ops`, `text_ops`, now with the FP32 kernels and a toy FP32 decoder),
both builds. `gufo extension install` of the tree, offline (`unshare -rn`),
installed `unlimited_svg 0.2.0`, and `gufo diagnose` lists it, both builds.
Configure (T1) succeeds, and the four broken manifests of 0.1.0's negative
controls still fail with the same messages. Preprocessing (G1): the seven PNG
inputs give the reference's `prepared.png` byte for byte, the five JPEG inputs
differ by at most 2 to 4 levels (Gufo's JPEG decoder, as in 0.1.0), and a
`prepared.png` passes through unchanged. `clang-format` 21.1.8 `--dry-run
--Werror` passes over `src`, `tests` and `tools` (build 2), and
`tools/dev/check.sh lint` passes. The Gufo binary, SDK and the five model
files' checksums are those of 0.1.0's
[environment.json](artifacts/environment.json).

**`bf16` is still 0.1.0.** With `--svg-precision bf16`, from 0.1.0's own
inputs:

- vision stage dump of `cad-9814b04d`: all 115 files byte-identical to
  0.1.0's;
- decoder with the reference's embeddings injected: all 69 stage files
  byte-identical to 0.1.0's; teacher-forced 775 of 775; the free run's ids and
  text byte-identical to 0.1.0's and to the reference's;
- end-to-end teacher forcing on the eight T8 inputs: the predicted ids are
  identical to 0.1.0's on all eight, so gate G4 reads as in 0.1.0 (mean
  95.68 %);
- from the image, `cad-9814b04d` twice: identical, and equal to 0.1.0's
  output byte for byte; through the server with `--svg-canvas model`, the text
  equals 0.1.0's probe text.
- build 2, with the loop guard on by default: the decoder free run with the
  reference's embeddings and the run from the image are still 0.1.0's byte for
  byte, and the `fp32` run from the image is still build 1's (PyTorch FP32's
  ids); the guard did not fire on them.

The decode speed work of 0.2.0 kept this bit identity at every step (the
values are now read in place from the value cache, and the shared experts run
while the host waits for the routed ids).

**Serving over HTTP** (`tools/serving_check.py`, `tools/request_parameters.py`):

- No option, default canvas, context 8192, two sessions: 20 of 20 checks
  pass on build 1 (`fp32`) and again on build 2 (`fp32`, loop guard on,
  temperature 0.5 by default; the checks send temperature 0), as in 0.1.0,
  with the expected texts now the `fp32` probe's. The bench input's served
  text equals the probe's `fp32` text mapped to the source canvas.
- `--svg-precision bf16 --svg-canvas model`: basic, streaming, seeded, canvas
  and the bench input pass; the bench input's text equals 0.1.0's.
- `--svg-precision fp32 --svg-canvas model`: basic, streaming, canvas and the
  bench input pass; the text equals the probe's and PyTorch FP32's.
- `--svg-loop-guard on`: basic, canvas and the bench input pass with the same
  texts (the guard does not fire on them).
- `--svg-precision nonsense` and `--svg-loop-guard nonsense`: the server stops
  before it is ready, with `unlimited-svg: --svg-precision must be fp32 or
  bf16` and `unlimited-svg: --svg-loop-guard must be on or off`.
- `--context 2048`: a long input stops at the context with `finish_reason:
  length` and the server stays ready.
- Request parameters ([request-parameters.json](artifacts/request-parameters.json)),
  17 cases on the build 2 server: `/props` reports temperature 0.5, top_k 0,
  top_p 1 and min_p 0 as the defaults; a request with no sampling field is
  traced at temperature 0.5 with a random seed, and with `seed` 11 alone it
  gives exactly the reply of temperature 0.5 with seed 11; temperature 0 is
  greedy (481 tokens, the expected text); another seed, top_k/top_p/min_p,
  `repeat_penalty` and frequency/presence penalties each change the reply;
  vLLM's `repetition_penalty` and vLLM-only fields leave it as greedy (Gufo
  drops them before the extension sees the request); `max_completion_tokens`
  is honoured; `n` 2, `mirostat`, temperature 2.5 and `logit_bias` get HTTP
  400.

**Speed (T12).** For each of `cad-9814b04d`, `cad-212c653c` and
`calligraphy-b2036e4c`, from the original file, with build 1:
`unlimited_svg_runner_probe` (the server's runner without HTTP) in `fp32`,
the PyTorch FP32 reference, the probe twice more, then the probe three times
in `bf16`. Decode rate is tokens per second after the first; ours is the
median of the runs listed.

| Input | `fp32` | `bf16` | PyTorch FP32 | 0.1.0 | PyTorch BF16 (0.1.0's T12) |
| --- | --- | --- | --- | --- | --- |
| cad-9814b04d, decode | 133.8 tok/s (136.7, 132.2, 133.8; 770 tokens) | 115.7 (115.7, 115.8, 103.5; 802) | 51.4 (770) | 102.95 (802) | 77.78 (775) |
| cad-9814b04d, first token | 3.88 s (3.84, 4.15, 3.88) | 2.04 s (2.05, 2.04, 2.03) | 9.30 s | 2.04 s | 2.85 s |
| cad-212c653c, decode | 113.4 (95.4, 113.4, 121.7; 3152) | 109.6 (109.6, 106.4, 110.8; 3246) | 34.3 (3152) | 93.57 (3246) | 74.70 (3091) |
| cad-212c653c, first token | 4.03 s | 2.21 s | 10.11 s | 2.06 s | 2.81 s |
| calligraphy-b2036e4c, decode | 99.4 (one run; 7537) | 88.7 (one run; 8348) | 29.8 (8077) | 76.91 (8348) | 61.30 (8484) |
| calligraphy-b2036e4c, first token | 4.13 s | 2.69 s | 9.63 s | 2.05 s | 2.78 s |

The machine was not quiet throughout: the 1-minute load average was 1.5 to
5.4 before most runs, but another user's jobs raised it to 30 to 46 during
the first `fp32` run of `cad-212c653c` (95.4 tok/s) and during the PyTorch
FP32 runs of `cad-212c653c` and `calligraphy-b2036e4c`, whose rates are
therefore low. First-token time is from the request to the first token
(image decode, preprocessing, vision, prefill); loading the model took 4.0 to
6.1 s more. Through the HTTP server (build 2, no options; load average 10.4):
the sample diagram's 1060 prompt tokens took 3.90 s to the first token, then
481 tokens at 133.4 tok/s; with the prompt cached, 133.6 tok/s (0.1.0: 2.07 s
and 104.8 tok/s).

Not run: the second and third `fp32` and `bf16` runs of
`calligraphy-b2036e4c`. The two `fp32` ones never finished loading (below);
the `bf16` ones were not run because the GPU was closed for this work on the
user's order at 03:43Z.

**A load that never finished.** Two loads in a row (the second and third
`fp32` runs of `calligraphy-b2036e4c`, build 1) never got past loading the
weights: the probe printed nothing, its main thread spun at 100 % CPU for 5
to 16 minutes, the GPU was idle and 7.6 to 8.1 GB of GTT were resident. Its
stack (elfutils `eu-stack`) was a synchronous `hipMemcpy` of a decoder weight
(`CopyInto` in `src/unlimited_svg/text_internal.hpp`, from `LoadLayer`, from
`CreateRunner`) waiting in `DmaBlitManager::hsaCopyStagedOrPinned` for a DMA
completion signal that never came. The weights file is on an NFS mount, and
another user's jobs kept the host's IO pressure at 25 to 50 % and had evicted
most of the file from the page cache (1.3 of 6.2 GB resident). No kernel
message. The copy reads straight from the file's memory mapping, as in 0.1.0.
Every later GPU step read the file once first (`cat > /dev/null`), and every
load after that finished. Copying through a host staging buffer would take
the file mapping out of the DMA; that is not done in 0.2.0. The runs are in
[gates-0.2.0.json](artifacts/gates-0.2.0.json) (`t12`, `anomalies`).

## 6. The release commit, known limits and what was not verified

**Same module as build 2.** The GPU for this work was closed on the user's
order at 2026-12-10 03:43Z, before the release commit existed. Everything
in sections 1 to 5 that needs the GPU ran on builds 1 and 2. Every file that
enters the module or the manifest is the same in the release commit as in
build 2's commit `6915a44`: `git diff 6915a44 v0.2.0 -- src extension.json
extension.cmake models.lock.json LICENSE THIRD_PARTY_NOTICES.md third_party`
is empty, and so is the diff of `tests` and `tools`. The commits after
`6915a44` change `README.md` and files under `docs/` only. Build 2's own
differences from build 1 are listed in section 5.

**Installed, built and unit-tested without the GPU**
([install-verification-0.2.0.json](artifacts/install-verification-0.2.0.json)): the
commit recorded there was installed with
`gufo extension install https://github.com/mecattaf/unlimited-svg-gufo-extension@<commit>`
into an empty store and listed by `gufo diagnose`; installed again from a
fresh clone with the network switched off (`unshare -rn`); and from that
clone the 13 targets were built in a Gufo 0.41.0 source tree and
`ctest -L unlimited_svg -L cpu` was run. Every step ran under a runtime
wrapper that gave it no access to the GPU's device nodes. A file cannot name
the commit that contains it, so the file records the commit before the
release commit, which adds that file and changes nothing outside `docs/`;
the same steps on the release commit itself are recorded in the release
notes.

**Not run on the release commit:** any GPU step. No generation, no
`ctest -L gpu`, and no serving smoke test (0.1.0's T13 served the installed
module and compared its reply with the qualification run's) ran from the
release commit or from its installed module. The evidence for those is
build 2's (`ctest -L gpu` 4 of 4, the bit-identity runs, the default server
launch and its 20 checks, the request parameters, the live loop guard) and
build 1's (everything else), from the same module sources.
`gufo model install` and `gufo model verify` were not rerun for 0.2.0:
the model pin and `models.lock.json` are unchanged since 0.1.0, whose
release verified them, and the five model files used here were checked
against [model-sha256.txt](artifacts/model-sha256.txt) before the runs.

**Known limit: a load can hang.** Symptom: the process starts, prints
nothing more, and one thread spins at 100 % CPU while the GPU stays idle; it
never finishes loading (section 5 has the stack). Condition, as observed: the
weights file on an NFS mount, most of it not in the page cache (1.3 of
6.2 GB resident), and another workload holding the host's IO pressure at 25
to 50 %; seen twice in a row on one input, never with the file read first.
Workaround: read the weights file once just before the load (for example
`cat <model directory>/model-*.safetensors > /dev/null`); every one of the
loads after that finished. The loader is unchanged since 0.1.0.

**Not verified for 0.2.0, in order of weight:**

1. A generation from the release commit (the smoke run of 0.1.0's T13),
   for the reason above.
2. T12's missing repeats: the second and third runs of
   `calligraphy-b2036e4c` in `fp32` (both hung in loading) and in `bf16`
   (not run, GPU closed). Those two cells are single runs.
3. T5, the reference's self-check, was not rerun in its 0.1.0 form. The
   reference runner with its new precision switches, run without them,
   reproduced the bench's BF16 capture and ids; no repeat of the FP32
   capture is recorded
   ([reference-fp32.json](artifacts/reference-fp32.json),
   `bf16_default_unchanged`).
4. T9 in its probe form was not rerun; gates R and P through the server
   (original files and prepared PNGs, both modes) replace it.
5. PyTorch BF16's speed and the 0.1.0 columns of T12 are 0.1.0's
   measurements, not rerun. Several of this release's timing runs ran while
   another user's jobs loaded the machine (section 5).
6. Gufo's Nix pinning form was not tried with this extension.
7. Any GPU other than gfx1151, any Gufo other than 0.41.0.

## 0.1.0 measurements (the `bf16` path)

What follows was measured for 0.1.0 and is unchanged. Its end-to-end scores
were computed before the duplicated-id rename: `people-e9843df0` there scores
5.6 dB for both runtimes, against about 20 dB with the rename (section 1).

In short, for 0.1.0:

- The decoder is bit-identical to the PyTorch reference when it is given the
  reference's own image embeddings: every layer, every routing decision, the
  logits, and the 775 generated tokens with the end-of-sequence token.
- The vision tower is tolerance-checked, not bit-identical. The reference's
  attention kernel (AOTriton, PyTorch's default on this GPU) is not
  reproduced; ours computes the same attention with different rounding.
- End to end, free-running drawings therefore differ from PyTorch's on some
  inputs, sometimes for the worse and sometimes for the better. They differ
  about as much as PyTorch's own drawings change when only its attention
  backend changes. The mean raster scores are level: PSNR 15.96 against
  15.57 dB and SSIM 0.801 against 0.793 over 11 inputs.
- Gates G2 and G4 were restated after measurement (see
  [Sensitivity to the attention kernel](#sensitivity-to-the-attention-kernel)).
  Under their original wording both failed.

### Setup

[environment.json](artifacts/environment.json),
[tests.json](artifacts/tests.json),
[install-verification.json](artifacts/install-verification.json).

| Item | Value |
| --- | --- |
| Gufo | 0.41.0, commit `06aea4c2a05a199eb053e10a14ec6ee4b858673f`, extension API 0.3.76; SDK build id `34d29fdc…48ae0` (CMake 4.4.4, Ninja, GCC 16.2.0, ROCm 10.1) |
| Machine | Linux 7.3.4, x86-64, AMD Strix Halo GPU gfx1151 (PCI 1002:1586) |
| Model | `baidu/Unlimited-SVG` at `b639846504cd82058351bd2db65da17c4a848b6c`, the original BF16 safetensors; five files checked against [model-sha256.txt](artifacts/model-sha256.txt) |
| Reference | the upstream Python at the same revision, transformers 4.46.3, torch 2.13.0+rocm10.1.0, Pillow 12.3.0, on the same GPU; decoder attention eager, everything under `torch.autocast("cuda", bfloat16)`; vision attention is PyTorch's default `scaled_dot_product_attention`, which here is AOTriton's efficient attention |
| Inputs | 12 images from the makers' public case gallery (4 small, 4 medium, 4 hard). They have no stated licence, so they are not in this repository; the artifacts name them by id |
| GPU state | every GPU step waited for `gpu_busy_percent` under 20 on three samples (`tools/dev/gpu_step.sh`); 1-minute load average 0.46 to 1.85 during the benchmarks |

Which build ran what. No file under `src/`, `tests/`,
`tools/runner_probe.cpp`, `extension.json` or `extension.cmake` changed after
commit `5aacab5`; later commits changed tools, documents and artifacts only.

- The CPU and GPU unit tests and the vision stage dump ran on the sources of
  `5aacab5`.
- The end-to-end runs (teacher-forced, free-running, HTTP, long generation,
  benchmarks) ran on the sources of `553a2e9`. The only change from there to
  `5aacab5` is formatting (clang-format). The vision stage dump and the
  generated ids of `5aacab5` are bit-identical to those of `553a2e9`.
- The decoder-only runs ran on the sources of `3e60427`; the decoder has not
  changed since.
- The release commit itself was installed from its public URL, built and
  served; see [Installation](#installation).

### Gates

| Gate | Requirement | Result |
| --- | --- | --- |
| G1 preprocessing | prepared pixels identical to the reference's for PNG inputs; identical for every input given the reference's own `prepared.png` | **pass.** 7 of 7 PNG inputs identical; 12 of 12 identical from `prepared.png`. The 5 JPEG inputs differ by at most 4 levels (Gufo's JPEG decoder is not Pillow's) |
| G2 vision stages (`cad-9814b04d`) | pixels and position tables exact; `sam_out` relative L2 <= 2e-2; `clip_out`, `projected`, `image_rows`: median per-row relative error <= 2e-2 **and** relative L2 <= 7e-2, reported next to the reference's MATH-backend figures ([vision-floor.json](artifacts/vision-floor.json)). Restated 2026-12-09 (plan amendment A3); the original gate, relative L2 <= 2e-2 per stage and hard at 5e-2, failed on `clip_out`, `projected` and `image_rows` | **pass as restated.** Pixels and both position tables exact. `sam_out` 0.0070; `clip_out` 0.0627 (median row 0.0107); `projected` and `image_rows` 0.0554 (0.0085). Table below |
| G3 decoder, reference embeddings injected | bit-identical layers (target); relative L2 <= 1e-3, router ids >= 99.9 %, first 8 argmax ids, teacher-forced >= 99.0 % | **pass, target met.** Every compared stage bit-identical; router ids and weights identical in all 11 MoE layers; argmax of steps 0 to 7 equal; teacher-forced 775 of 775 |
| G3b decoder free-running, reference embeddings injected | all ids and EOS identical (target); first divergence a tie-level event | **pass, target met.** 775 of 775 ids and the end-of-sequence token identical |
| G4 end to end, teacher-forced | mean over the eight cases >= 94.0 %; each case no more than 2.0 points below the reference's own MATH-backend agreement on that case ([vision-floor.json](artifacts/vision-floor.json)); step 0 argmax 127993. Restated 2026-12-09 (plan amendment A3); the original gate, >= 94.0 % per case, failed on `charts-19b91e6d` | **pass as restated.** Mean 95.68 % (the reference with MATH attention: 96.10 %); worst case 1.38 points below the reference's own figure; first token 127993 in all 8. Table below |
| G5 end to end, free-running greedy | EOS and XML validity where the reference has them; PSNR and SSIM means within 1 dB and 0.02 | **pass.** EOS and valid XML in all 11 cases where the reference has them; means PSNR 15.96 against 15.57 dB, SSIM 0.801 against 0.793. One case is more than 3 dB worse, explained below |
| G6 determinism | identical ids on two runs | **pass.** `cad-9814b04d` twice, identical ids |

Sources: G1 [preprocessing.json](artifacts/preprocessing.json); G2
[stage-parity-vision.json](artifacts/stage-parity-vision.json); G3
[stage-parity-decoder.json](artifacts/stage-parity-decoder.json) and
[token-parity.json](artifacts/token-parity.json) (`decoder_only`); G3b
[tests.json](artifacts/tests.json) (`g3b_decoder_free_run`); G4
[token-parity.json](artifacts/token-parity.json); G5 and G6
[bench-summary.json](artifacts/bench-summary.json).

The reference is deterministic on this machine: a second capture of
`cad-9814b04d` reproduced every tensor and all 775 ids
([tests.json](artifacts/tests.json), `t5_reference_self`).

### Per-stage parity

`cad-9814b04d`, our probe from the same `prepared.png` against the reference's
captured tensors. Relative L2 is `||ours - reference|| / ||reference||` over
the tensor; "identical" is the fraction of bit-identical values.

End to end from the pixels ([stage-parity-vision.json](artifacts/stage-parity-vision.json)):

| Stage | Identical | Relative L2 |
| --- | --- | --- |
| pixels (normalised, BF16) | 100 % | 0 |
| SAM and CLIP position tables | 100 % | 0 |
| SAM patch embedding | 86.6 % | 0.0014 |
| SAM block 0 | 46.4 % | 0.0051 |
| SAM block 2 (global attention) | 20.3 % | 0.0103 |
| SAM block 11 | 29.5 % | 0.0075 |
| SAM neck | 0.003 % | 0.0108 |
| `sam_out` | 25.8 % | 0.0070 |
| CLIP layer 0 | 0.07 % | 0.0073 |
| CLIP layer 15 | 0.002 % | 0.0170 |
| CLIP layer 16 | 0.002 % | 0.0309 |
| CLIP layer 23 = `clip_out` | 0.001 % | 0.0627 |
| `projected` | 18.0 % | 0.0554 |
| `image_rows` | 20.5 % | 0.0554 |
| decoder input embeddings | 20.8 % | 0.0554 |

The vision tower is not bit-identical. After the patch embedding, the error
stays between 0.005 and 0.011 through the SAM blocks and CLIP layers 0 to 13,
then grows as a few tokens drift apart (next section). The decoder sees those embeddings, so its own stages
differ from the reference's from layer 0 on in this run.

Decoder alone, with the reference's own input embeddings injected
([stage-parity-decoder.json](artifacts/stage-parity-decoder.json)): all 48
compared entries are bit-identical. They are the input embeddings, layer 0
and 1 attention and MLP outputs, the outputs of all 12 layers, the router ids
and FP32 weights of the 11 MoE layers, the final norm, and the logits of
steps 0 to 7 (129,280 of 129,280 each). The arithmetic behind this, rounding
point by rounding point, is in [MODEL-CONTRACTS.md](MODEL-CONTRACTS.md).

### Sensitivity to the attention kernel

The vision tower is not bit-identical to PyTorch on ROCm. PyTorch's vision
attention here runs AOTriton's fused kernel; this extension computes the same
attention with hipBLASLt GEMMs and an FP32 softmax, so its rounding differs.
To judge how much that matters, the reference itself was rerun with only its
vision attention changed, to PyTorch's own MATH backend (nothing else
changed; with the backend left alone the same harness agrees at every
position). The tools are under `tools/reference/`, the commands in
[RELEASING.md](RELEASING.md#the-reference-floor-of-gates-g2-and-g4), and the
figures in [vision-floor.json](artifacts/vision-floor.json).

**Stages.** On `cad-9814b04d`, against the reference's AOTriton capture:

| Stage | Ours: relative L2 | Ours: median row error | Reference, MATH attention: relative L2 | Reference, MATH attention: median row error |
| --- | --- | --- | --- | --- |
| `sam_out` | 0.0070 | 0.0064 | 0.0066 | 0.0061 |
| `clip_out` | 0.0627 | 0.0107 | 0.0431 | 0.0101 |
| `projected` | 0.0554 | 0.0085 | not measured | not measured |
| `image_rows` | 0.0554 | 0.0085 | not measured | not measured |

The relative L2 of `clip_out` is carried by a few tokens that drift apart
under any perturbation: in ours, the top 1 % of rows (11 of 1025) carry 82 %
of the squared error, and two rows (924 and 554) are completely different
vectors (row errors 1.06 and 0.97), while the median row is at 0.0107.
Six attention arithmetics measured on the same tower, from the same pixels,
give `clip_out` between 0.041 and 0.063:

| Attention arithmetic in SAM and CLIP | `sam_out` | `clip_out` |
| --- | --- | --- |
| flash-style emulation of AOTriton (blocks of 32 keys) | 0.0063 | 0.0410 |
| PyTorch MATH backend | 0.0066 | 0.0431 |
| this extension's arithmetic, emulated in PyTorch | 0.0067 | 0.0501 |
| upstream CLIP fed this extension's `sam_out` | 0.0070 | 0.0574 |
| all-FP32 attention | 0.0066 | 0.0614 |
| this extension | 0.0070 | 0.0627 |

Layer by layer, with the reference's own input to each layer, our attention
arithmetic emulated in PyTorch differs from the capture by 0.00066 to 0.0032;
PyTorch's MATH backend differs from its default by 0.00056 to 0.0027.

**Teacher-forced agreement.** The next-token argmax at every position of the
reference's own generated ids, on the eight small and medium inputs:

| Input | Reference, MATH attention | This extension | Difference (points) |
| --- | --- | --- | --- |
| charts-19e595f4 | 786/806 (97.52 %) | 782/806 (97.02 %) | -0.50 |
| architecture-6e8bdc68 | 850/868 (97.93 %) | 838/868 (96.54 %) | -1.38 |
| cad-9814b04d | 746/775 (96.26 %) | 744/775 (96.00 %) | -0.26 |
| charts-19b91e6d | 575/642 (89.56 %) | 569/642 (88.63 %) | -0.93 |
| charts-010e8a68 | 1351/1397 (96.71 %) | 1357/1397 (97.14 %) | +0.43 |
| architecture-bc5b09f1 | 2416/2486 (97.18 %) | 2415/2486 (97.14 %) | -0.04 |
| science-364cf011 | 2990/3088 (96.83 %) | 2970/3088 (96.18 %) | -0.65 |
| cad-212c653c | 2993/3091 (96.83 %) | 2991/3091 (96.76 %) | -0.06 |
| mean | 96.10 % | 95.68 % | |

Controls on `charts-19b91e6d`: the reference with its attention unchanged
agrees at 642 of 642; with this extension's attention arithmetic emulated
inside it, at 577 of 642. On `cad-9814b04d` the emulation gives 741 of 775.

**Free running.** On `charts-19e595f4`, scored like G5:

| Run | Tokens | PSNR | SSIM | Shared prefix with the reference |
| --- | --- | --- | --- | --- |
| reference, AOTriton (the reference) | 806 | 18.75 dB | 0.910 | |
| reference, MATH attention | 766 | 16.08 dB | 0.883 | 141 |
| this extension | 920 | 15.55 dB | 0.876 | 139 |

Changing only the attention backend, PyTorch draws this input visibly
differently and 2.67 dB lower; ours lands next to that run. On other inputs
the difference goes the other way (below).

**The gates.** G2 and G4 were first set before any measurement: relative L2
<= 2e-2 per stage and hard at 5e-2, and >= 94.0 % teacher-forced agreement
per case (taken from another port's report of BF16 self-disagreement). Both
failed:
`clip_out` 0.0627, `projected` and `image_rows` 0.0554 are above 5e-2, and
`charts-19b91e6d` agrees at 88.63 %. The reference itself does not meet
those thresholds against itself when only its attention kernel changes
(`clip_out` 0.0431 is above 2e-2; `charts-19b91e6d` 89.56 %). So the gates
were restated against that spread: the median row error, which the few
drifting tokens do not dominate, at 2e-2 with relative L2 at 7e-2; and a
mean of 94.0 % with each case no more than 2.0 points below the reference's
own MATH figure. The tools that check them (`tools/compare_stages.py`,
`tools/token_parity.py`) implement the restated gates and record the original
result. The old thresholds were not relaxed any further than that.

Attention through AOTriton (the route of
[granite-gufo-extension](https://github.com/mecattaf/granite-gufo-extension))
would make the whole pipeline token-identical to PyTorch on ROCm. It is not
in 0.1.0: it adds AOTriton to the build.

### End to end, free-running (G5)

Greedy, `--max-tokens 30000`, the model's own canvas, the bench's
`prepared.png` as input; raster PSNR and SSIM of the rendered SVG against the
input's content box, as the bench's scorer computes them
([bench-summary.json](artifacts/bench-summary.json)):

| Input | Tier | Tokens (ours / reference) | Shared prefix | PSNR ours / reference (dB) | SSIM ours / reference |
| --- | --- | --- | --- | --- | --- |
| charts-19e595f4 | small | 920 / 806 | 139 | 15.55 / 18.75 (-3.20) | 0.876 / 0.910 |
| cad-9814b04d | small | 802 / 775 | 146 | 16.22 / 15.20 (+1.02) | 0.893 / 0.886 |
| architecture-6e8bdc68 | small | 875 / 868 | 39 | 15.56 / 16.17 (-0.62) | 0.789 / 0.819 |
| charts-19b91e6d | small | 685 / 642 | 92 | 18.78 / 19.53 (-0.75) | 0.957 / 0.964 |
| charts-010e8a68 | medium | 1460 / 1397 | 114 | 16.80 / 16.14 (+0.66) | 0.868 / 0.849 |
| architecture-bc5b09f1 | medium | 2187 / 2486 | 38 | 15.13 / 11.82 (+3.31) | 0.822 / 0.764 |
| science-364cf011 | medium | 3243 / 3088 | 98 | 15.94 / 13.85 (+2.09) | 0.794 / 0.787 |
| cad-212c653c | medium | 3246 / 3091 | 188 | 17.33 / 16.83 (+0.50) | 0.907 / 0.904 |
| calligraphy-b2036e4c | hard | 8618 / 8484 | 56 | 20.81 / 20.37 (+0.44) | 0.891 / 0.883 |
| nature-1056d11e | hard | 30000 / 30000 | 52 | no valid SVG in either run | |
| people-e9843df0 | hard | 10521 / 10969 | 107 | 5.65 / 5.63 (+0.02) | 0.486 / 0.438 |
| scenes-b889a604 | hard | 10761 / 9883 | 46 | 17.83 / 17.00 (+0.83) | 0.532 / 0.522 |
| mean of 11 | | | | 15.96 / 15.57 | 0.801 / 0.793 |

Every run ends with the end-of-sequence token and valid XML wherever the
reference's does. `nature-1056d11e` repeats until the 30,000-token limit in
both runtimes, a property of the model on this photo.

`charts-19e595f4` is 3.20 dB worse than the reference, the one case beyond
G5's 3 dB note. It first differs at token 139, on one digit of a path
coordinate, and the chart is drawn differently from there. This is the case where PyTorch's own
drawing loses 2.67 dB with MATH attention (previous section). The largest
difference the other way is `architecture-bc5b09f1`, 3.31 dB better than the
reference.

The bench scorer and `tools/score_svg.py` agree on `cad-212c653c` (shared
prefix 188, 17.327 dB).

### Serving over HTTP

`gufo serve llm` with the module installed offline from the staged tree,
`tools/serving_check.py` ([serving-check.json](artifacts/serving-check.json)):

- Default canvas (`source`), context 8192, two sessions: 20 of 20 checks pass.
  They cover readiness; a basic request whose content equals the probe's text
  mapped by `tools/reference/svg_canvas.py`; the accepted prompt texts; a
  repeat; streaming with byte-identical content; `max_tokens`; a transparent
  PNG; seven rejected requests, each with HTTP 400 (no image, two images, a
  system message, other text, `tools`, an undecodable image, `/v1/completions`);
  two sessions at once; cancellation; a sampled request with a seed, twice
  with the same reply; a bench input, compared with the probe's text; and a
  reply cut inside the root tag.
- `--svg-canvas model`: 5 of 5 pass, and the text equals the probe's raw text.
- `--svg-canvas nonsense`: the server stops before it is ready, with
  `unlimited-svg: --svg-canvas must be source or model`.
- `--context 2048`: a long input stops at the context with
  `finish_reason: length` (988 tokens) and the server stays ready.

In 0.1.0, [docs/example/sample-diagram.svg](example/sample-diagram.svg) was
this reply, byte for byte, for [tests/fixtures/sample-diagram.png](../tests/fixtures/sample-diagram.png)
(800x500, drawn by `tools/reference/make_sample.py`); from 0.2.0 it holds the
`fp32` greedy reply (section 5).

### Installation

[install-verification.json](artifacts/install-verification.json): the
commit recorded there was installed with
`gufo extension install https://github.com/mecattaf/unlimited-svg-gufo-extension@<commit>`
into an empty store; installed again from a fresh clone with the network
switched off (`unshare -rn`); the model was installed and verified with
`gufo model install` and `gufo model verify`; and the installed module served
the smoke checks, with the same reply as above for the sample diagram.

### Speed and memory

Back to back on the same inputs, per input: ours, the reference, ours, ours;
ours is the median of three ([bench-summary.json](artifacts/bench-summary.json),
`t12`). Decode rate is tokens per second after the first token.

| Input | Tokens (ours / reference) | Decode, ours | Decode, reference | Ratio | First token, ours / reference |
| --- | --- | --- | --- | --- | --- |
| cad-9814b04d | 802 / 775 | 102.95 tok/s | 77.78 tok/s | 1.32 | 2.04 / 2.85 s |
| cad-212c653c | 3246 / 3091 | 93.57 tok/s | 74.70 tok/s | 1.25 | 2.06 / 2.81 s |
| calligraphy-b2036e4c | 8348 / 8484 | 76.91 tok/s | 61.30 tok/s | 1.25 | 2.05 / 2.78 s |

- These runs read the original image files, so the JPEG input
  `calligraphy-b2036e4c` gives a different output here (8348 tokens) than
  from `prepared.png` in G5 (8618).
- Model load: 4.5 s for ours, 6.5 to 6.6 s for the reference.
- The reference figures are one run per input.
- Over HTTP, a 469-token reply for the sample diagram took 6.55 s with 2.07 s
  to the first token, at 104.8 tok/s.

Long generation (`t11`): the sample diagram with `--context 32768` and
`--ignore-eos` generated 31,708 tokens without error. The decode rate falls
with the context, with no step change: 93.3 tok/s around 2k tokens, 61.3 at
8k, 41.5 at 16k and 25.6 at 31.5k; 41.35 tok/s on average. The process's own
peak device memory (amdgpu fdinfo, GTT plus VRAM, sampled every 5 s) was
11.64 GB (10.84 GiB). The resource claim printed at load is 11.03 GB, so the
peak is 1.055 times the claim.

### Build and unit tests

[tests.json](artifacts/tests.json):

- The module builds from the Gufo 0.41.0 SDK with no compiler warnings.
- The test targets build in a Gufo 0.41.0 source tree with no warnings in
  this extension's files.
- `ctest -L unlimited_svg -L cpu`: 7 of 7 pass, none skipped (the model
  directory was set).
- `ctest -L unlimited_svg -L gpu`: 4 of 4 pass.
- `clang-format` 21.1.8 `--dry-run --Werror` and `tools/dev/check.sh lint`
  pass.

Configure rejects a bounded `api_version`, a newer API floor, a conditional
registration target and an unknown capability
([configure-negative.json](artifacts/configure-negative.json)).

### Limits, failed and skipped items

- **Failed, then restated:** G2 and G4 under their original thresholds (see
  above).
- **Not measured:** the reference's MATH-backend figures for `projected` and
  `image_rows` (the tool stops at `clip_out`).
- **Reproduced once:** the committed floor tools were rerun on the GPU and
  gave the retained figures exactly, but the teacher-forced tool only on
  `charts-19b91e6d`. The other seven cases rest on the same tool's scratch
  original. Its `--free` mode was not rerun from the committed copy.
- **Not measured:** how close the source-canvas output looks to the makers'
  published SVGs (A2's report-only comparison). The canvas arithmetic is
  checked against the makers' own wrapper in
  [MODEL-CONTRACTS.md](MODEL-CONTRACTS.md#output-canvas).
- **Tolerance in a unit test:** hipBLASLt's BF16 GEMMs on gfx1151 do not sum
  exactly where terms cancel. `native_ops_test` therefore checks
  `BatchedScores` against a bound, 2^-20 of the summed term magnitudes, and
  chooses `LinearBias` and `BatchedApply` inputs whose sums are exact. The
  frozen attention fixture from PyTorch is still compared bit for bit.
- JPEG decoding is not bit-identical to Pillow's (at most 4 levels on the
  five bench JPEGs).
- Dense photos can repeat until the token limit, as in the reference.
- One machine type (gfx1151) and one Gufo release (0.41.0) were tested. The
  speed figures are from one session of measurements; the reference's are
  one run per input.
- The vision tower's attention is not a fused kernel. Time to first token is
  still below the reference's on this machine (2.04 s against 2.85 s).
- Possible later work, not in 0.1.0: AOTriton attention for bit-identical
  vision; faster decode kernels; HIP graph replay.
