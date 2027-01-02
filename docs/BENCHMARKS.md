# Unlimited-SVG benchmarks (unlimited_svg 0.2.1)

Measured over HTTP on one Strix Halo machine. The results are in
[benchmarks.json](benchmarks.json), which the extension registry publishes.
`tools/image_bench.py` measured the image requests and memory, and Gufo's
`tools/bench/model-bench.py` recorded them and measured loading.

@@HEAD@@

## Image requests

The repository's two synthetic images, from the request to the complete SVG.
Time to first token includes decoding the image, the vision tower and the
prefill of the 1,060-token prompt. `fp32` is the default; `bf16` is
`--svg-precision bf16`.

<!-- bench:image-requests -->
<!-- /bench -->

These drawings are short. The decode rate falls as the output grows; see the
0.2.0 figures up to 31.5k tokens in the [README](../README.md#results).

## Loading time

@@LOAD@@

<!-- bench:loading -->
<!-- /bench -->

## Memory

Peak device memory in use on the whole machine during the diagram requests,
with the default context of 32,768 tokens. The state is mapped as the output
grows, so long drawings need more (0.2.0 peaked at 13.62 GB in `fp32` with
31,708 tokens).

<!-- bench:memory -->
<!-- /bench -->

## Text suites

Gufo's standard text-generation tables send a 2,048-token text prompt. This
model takes one image and a fixed prompt, so the server refuses those requests
with HTTP 400 and the rows are `unsupported`.

<!-- bench:single-ar -->
<!-- /bench -->

<!-- bench:multi-ar -->
<!-- /bench -->

## Not measured

- A reference engine: llama.cpp does not run this model. PyTorch on the same
  machine was measured for 0.2.0 ([README](../README.md#results)).
- Photos and other long drawings, and more than one request at a time (the
  extension runs them one after another).
- Drawing quality: 0.2.0's figures are in [QUALITY.md](QUALITY.md).
