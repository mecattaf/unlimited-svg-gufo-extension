# Unlimited-SVG benchmarks (unlimited_svg 0.2.1)

Measured over HTTP on one Strix Halo machine. The results are in
[benchmarks.json](benchmarks.json), which the extension registry publishes.
`tools/image_bench.py` measured the image requests and memory, and Gufo's
`tools/bench/model-bench.py` recorded them and measured loading.

AMD Strix Halo (Radeon 8060S, gfx1151, 128 GB unified memory), platform
profile `balanced`, weights on a local NVMe disk. Gufo 0.46.0 (`bfb658d`)
built with Nix, and unlimited_svg 0.2.1 installed from commit
`577900818e2362bf777ef72fd9ff62181c389d2b`. Measured on 2 January 2027, with
no other job on the GPU.

## Image requests

The repository's two synthetic images, from the request to the complete SVG.
Time to first token includes decoding the image, the vision tower and the
prefill of the 1,060-token prompt. `fp32` is the default; `bf16` is
`--svg-precision bf16`.

<!-- bench:image-requests -->
| Workload | Output tokens | Time to first token (s) | Decode (tok/s) | Total (s) |
| --- | ---: | ---: | ---: | ---: |
| diagram, 800x500, bf16 | 469 | 2.16 ± 0.00 | 116.90 ± 0.01 | 5.95 ± 0.00 |
| diagram, 800x500, fp32 | 481 | 3.91 ± 0.01 | 138.72 ± 0.03 | 7.18 ± 0.01 |
| transparent logo, 256x256, bf16 | 225 | 2.17 ± 0.00 | 117.60 ± 0.04 | 3.85 ± 0.00 |
| transparent logo, 256x256, fp32 | 225 | 3.91 ± 0.02 | 140.58 ± 0.01 | 5.32 ± 0.01 |
<!-- /bench -->

These drawings are short. The decode rate falls as the output grows; see the
0.2.0 figures up to 31.5k tokens in the [README](../README.md#results).

## Loading time

From starting the server to HTTP 200 on `/ready`, three launches, with the
weights evicted from the page cache before each one. This is a local disk; a
busy network drive took up to 2 minutes ([Limits](../README.md#limits)).

<!-- bench:loading -->
| Variant | Gufo Ready (s) | llama.cpp Ready (s) | Gain |
| --- | ---: | ---: | ---: |
| BF16 weights, FP32 activations | 6.51 ± 0.00 | N/A | N/A |
<!-- /bench -->

## Memory

The most memory the GPU driver reported in use on the whole machine during the
diagram requests, with the default context of 32,768 tokens and two sessions.
The server process's own share was lower: 13.5 GiB in `fp32`, from the
driver's per-process figures (`fdinfo`). The 13.62 GB in the README is that
second kind of figure, for 0.2.0 with a drawing of 31,708 tokens, so the two
cannot be compared.

<!-- bench:memory -->
| Workload | Peak device memory (GiB) |
| --- | ---: |
| diagram, 800x500, bf16 | 17.92 |
| diagram, 800x500, fp32 | 19.74 |
<!-- /bench -->

## Text suites

Gufo's standard text-generation tables send a 2,048-token text prompt. This
model takes one image and a fixed prompt, so the server refuses those requests
with HTTP 400 and the rows are `unsupported`.

<!-- bench:single-ar -->
| Depth (tokens) | Prefill (tok/s) | Decode (tok/s) |
| ---: | ---: | ---: |
| 0 | N/A | N/A |
| 4,096 | N/A | N/A |
| 8,192 | N/A | N/A |
| 16,384 | N/A | N/A |
| 28,672 | N/A | N/A |
<!-- /bench -->

<!-- bench:multi-ar -->
| Concurrent requests | Aggregate decode (tok/s) |
| ---: | ---: |
| 1 | N/A |
| 2 | N/A |
| 4 | N/A |
| 6 | N/A |
| 8 | N/A |
<!-- /bench -->

## Not measured

- A reference engine: llama.cpp does not run this model. PyTorch on the same
  machine was measured for 0.2.0 ([README](../README.md#results)).
- Photos and other long drawings, and more than one request at a time (the
  extension runs them one after another).
- Drawing quality: 0.2.0's figures are in [QUALITY.md](QUALITY.md).
