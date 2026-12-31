# Unlimited-SVG for Gufo

A [Gufo](https://github.com/gufo-org/gufo) extension that runs
[Baidu Unlimited-SVG](https://huggingface.co/baidu/Unlimited-SVG), a 3.3B
image-to-SVG model (DeepEncoder vision tower and a 12-layer mixture-of-experts
decoder), on the GPU of AMD Strix Halo. It serves the original BF16 weights
through Gufo's OpenAI-compatible chat endpoint: send one image, get the
model's SVG text back.

> **Status.** Version 0.2.0, validated on 2026-12-10 against the upstream
> PyTorch model on the same machine: Linux x86-64, gfx1151 (Strix Halo),
> Gufo 0.41.0 (`06aea4c`, extension API 0.3.76). No other GPU, operating
> system or Gufo release was tested. The GPU measurements ran on two builds
> of the same module sources as the release; the release commit itself was
> installed, built and unit-tested on the CPU, but no generation was run
> from it ([docs/QUALITY.md](docs/QUALITY.md#6-the-release-commit-known-limits-and-what-was-not-verified)).

**What changed in 0.2.0 for you**

- **Better drawings by default.** The extension now computes the model in
  FP32 activations over the original BF16 weights (`--svg-precision fp32`,
  the default), which is PyTorch's `model.float()`. On the makers' own
  showcase this draws better than the BF16 arithmetic of the model card:
  +1.81 ± 0.58 dB PSNR against the input on the eight short inputs, and
  1.43 dB above 0.1.0. Greedy, the served outputs are token for token those
  of PyTorch in FP32 on all eight. The makers' published SVGs still score
  higher: 20.40 dB against the input on the same eight, against 17.85 dB for
  `fp32` (Results).
- **The model card's arithmetic** is `--svg-precision bf16` with
  `"temperature": 0` in the request: that gives 0.1.0's output byte for byte.
  It reaches the first token faster (2.0 s against 3.9 s).
- **Photos finish.** A request that sends no `temperature` now samples at
  0.5, the makers' demo setting. On the showcase's four long inputs (photos
  and dense images) that finished every drawing with each of three seeds,
  where greedy decoding finished two of four, at no measurable cost on the
  eight short ones. For a photo, keep the default, send a `seed` to make a
  reply repeatable, and if one comes back unfinished, send it again with
  another seed. Send `"temperature": 0` for the card's greedy run.
- **A loop guard**, on by default, stops a generation stuck in a tight
  repeat instead of letting it run to `max_tokens`.
- **Faster decoding** in both modes (133.8 tok/s against 0.1.0's 103.0 on
  the first CAD input in `fp32`); the first token takes longer in `fp32`.
- **Images.** JPEG stays on Gufo's decoder: on the three showcase JPEGs
  that gave a valid SVG both ways, sending the Pillow-decoded PNG instead
  changed the mean score by -0.00 ± 0.02 dB. A WebP with an alpha channel
  or an EXIF orientation is refused with a clear error instead of being
  drawn wrongly.
- **Known limit:** loading can hang when the weights file is not in the page
  cache and the disk is under heavy IO from other work; read the weights file
  once before starting the server (Limits). A fix is planned for 0.2.1.

## Results

The makers' showcase: twelve images from their public gallery and the SVGs
they published for them. Each output is rendered and scored against the input
image and against the published SVG (mean PSNR, dB); "valid" means it ends by
itself and parses as XML. Greedy, through the HTTP server, from the original
files ([docs/QUALITY.md](docs/QUALITY.md#1-the-showcase-rubric)).

| Eight short inputs | PSNR vs input | PSNR vs published | Valid |
| --- | --- | --- | --- |
| **0.2.0, `fp32` (default)** | **17.85** | **18.01** | 8/8 |
| 0.2.0, `bf16` | 16.50 | 16.50 | 8/8 |
| 0.1.0 | 16.42 | 16.35 | 8/8 |
| PyTorch, FP32 (`model.float()`) | 17.85 | 18.01 | 8/8 |
| PyTorch, BF16 as the model card runs it | 16.04 | 16.04 | 8/8 |
| the makers' published SVGs, against the input | 20.40 | | |

This does not match the makers' showcase. Their published SVGs score above
every run here on average: 20.40 dB against the input on these eight
(2.55 dB above `fp32`), and 20.90 dB on the ten inputs where every run
above ended with a valid SVG, against 18.39 dB for `fp32`. Per input, greedy
`fp32` scores above the published drawing on two of the eight short inputs
(`cad-9814b04d`, `architecture-6e8bdc68`) and below it on the other six.
Sampling at 0.5, the eight average 18.02 to 18.28 dB with each of three
seeds, still below 20.40
([docs/QUALITY.md](docs/QUALITY.md#1-the-showcase-rubric)).

Speed on the same machine, from the image file to the end of the SVG
(`unlimited_svg_runner_probe`, the server's code path without HTTP; decode
rate is tokens per second after the first, median of three runs where three
ran):

| Measure | 0.2.0 `fp32` | 0.2.0 `bf16` | 0.1.0 | PyTorch FP32 | PyTorch BF16 |
| --- | --- | --- | --- | --- | --- |
| Decode rate, `cad-9814b04d` | 133.8 tok/s (770 tokens) | 115.7 (802) | 103.0 (802) | 51.4 (770) | 77.8 (775) |
| Decode rate, `cad-212c653c` | 113.4 (3152) | 109.6 (3246) | 93.6 (3246) | 34.3 (3152) | 74.7 (3091) |
| Decode rate, `calligraphy-b2036e4c` | 99.4 (7537, one run) | 88.7 (8348, one run) | 76.9 (8348) | 29.8 (8077) | 61.3 (8484) |
| Time to first token, `cad-9814b04d` | 3.88 s | 2.04 s | 2.04 s | 9.30 s | 2.85 s |
| Decode rate at 2k / 8k / 16k / 31.5k tokens | 99.3 / 80.5 / 52.4 / 32.5 | 103.9 / 85.6 / 65.0 / 39.8 | 93.3 / 61.3 / 41.5 / 25.6 | | |
| Peak device memory, 31,708 tokens at context 32768 | 13.62 GB | 11.64 GB | 11.64 GB | | |

Another user's jobs shared the machine during some of these runs (most of
all the two longer PyTorch FP32 runs, under a load average of up to 46), so
treat single numbers as rough; the 0.1.0 and PyTorch BF16 columns are 0.1.0's
measurements on a quiet machine
([docs/QUALITY.md](docs/QUALITY.md#5-tests-serving-and-speed-of-020)).

Method, every gate and every raw number: [docs/QUALITY.md](docs/QUALITY.md)
and [docs/artifacts/](docs/artifacts/).

## Install

With Gufo 0.41.0, the release it was tested on:

```sh
gufo extension install https://github.com/mecattaf/unlimited-svg-gufo-extension@v0.2.0
```

To build it into Gufo instead, follow Gufo's
[build guide](https://github.com/gufo-org/gufo/blob/main/docs/install/source.md) and
pass `-DGUFO_EXTENSION_DIRS=/absolute/path/to/unlimited-svg-gufo-extension`.
Gufo also documents
[pinning modules with Nix](https://github.com/gufo-org/gufo/blob/main/docs/extensions.md#pinning-modules-with-nix);
that form was not tried with this extension.

The module builds in seconds on the machine above; the build needs no
network ([install-verification-0.2.0.json](docs/artifacts/install-verification-0.2.0.json)).

### Build requirements

- ROCm HIP, hipBLAS and hipBLASLt, as the imported CMake targets `hip::host`,
  `roc::hipblas` and `roc::hipblaslt` that the Gufo SDK's HIP build finds.

Configure checks that the three ROCm targets exist and stops with a message
naming what is missing. Gufo's manifest has no field for them (its `packages`
field resolves only pkg-config modules), so `extension.json` does not list
them. No Rust, MIOpen or AOTriton is needed, and the build downloads nothing.

## Use

```sh
gufo model install unlimited-svg
gufo model verify unlimited-svg
gufo serve --port 8080 llm --model unlimited-svg
```

`gufo model install` fetches `baidu/Unlimited-SVG` at revision
`b639846504cd82058351bd2db65da17c4a848b6c` (6.7 GB) and checks every file
against `models.lock.json`.

### Send an image over HTTP

```sh
base64 -w0 drawing.png | jq -Rs '. as $png | {
  model: "unlimited-svg",
  messages: [{role: "user", content: [
    {type: "image_url", image_url: {url: ("data:image/png;base64," + $png)}},
    {type: "text", text: "SVG:"}
  ]}],
  max_tokens: 30000
}' | curl -sS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' --data-binary @-
```

- **One image per request**, in exactly one `user` message. The text may be
  empty, `SVG:`, `<image>SVG:` or `<image> SVG:`; anything else, a second
  image, a system message or `tools` is rejected. The extension always builds
  the model's fixed 1060-token prompt itself.
- **Any PNG, JPEG or WebP.** The extension applies EXIF orientation,
  flattens PNG transparency on white, resizes the long side to 2048 with
  Pillow's bicubic and pads to 2048x2048 with gray 127, exactly as the model
  was trained. An already padded 2048x2048 PNG passes through unchanged.
  A WebP that has an alpha channel or an EXIF orientation is refused with an
  error that says so (Gufo's WebP decoder would drop the alpha and ignore the
  orientation); send such an image as PNG. A JPEG is decoded by Gufo's
  decoder, whose pixels differ from Pillow's by up to 4 levels. On a long
  photo that changes the drawing (as any small change does over thousands
  of tokens) but not its score on average: on the three showcase JPEGs that
  gave a valid SVG both ways, the Pillow-decoded PNG minus the JPEG is
  -0.00 ± 0.02 dB against the input and +0.08 ± 0.12 dB against the
  published SVG ([docs/QUALITY.md](docs/QUALITY.md#4-jpeg-inputs)).
- **Send `max_tokens`.** Without it Gufo generates until the end-of-sequence
  token or the context (32768) is full. The model card uses 30000.
- **Temperature 0.5 by default**, the setting of the makers' demo, with
  top_k 0, top_p 1 and min_p 0. Send `"temperature": 0` for greedy decoding,
  the model card's run (every table in Results is greedy). Without a `seed`,
  each request draws its own, so the same image can come back as a different
  drawing; with a `seed` the reply repeats. The model card advises 0.5 to 0.8
  for photos and 0 to 0.3 for CAD drawings and diagrams; the makers' demo
  uses 0.5 with an optional seed. If a photo comes back unfinished, send it
  again with another seed. Measured in `fp32` on the showcase, temperature
  0.5 finished the four long inputs in 12 of 12 runs (three seeds), greedy in
  2 of 4, and scored +0.28 ± 0.30 dB against greedy on the short eight
  ([docs/QUALITY.md](docs/QUALITY.md#3-long-inputs-and-generation-settings)).
- **Request fields.** A request may set `temperature`, `top_p`, `top_k`,
  `min_p`, `seed`, and penalties under Gufo's names (`repeat_penalty`,
  `repeat_last_n`, `frequency_penalty`, `presence_penalty`); a request that
  sets only `temperature` keeps top_k 0, top_p 1 and min_p 0. Gufo's server
  ignores fields it does not know before the extension sees the request, so
  vLLM's `repetition_penalty` (and `no_repeat_ngram_size`, `min_tokens`, ...)
  has no effect: use `repeat_penalty`. `n` other than 1, `logit_bias` and
  llama.cpp samplers such as `mirostat` are refused with HTTP 400. Checked
  through the server:
  [docs/artifacts/request-parameters.json](docs/artifacts/request-parameters.json).
- **A loop guard, on by default**, ends a generation whose last 256 tokens
  repeat with a period of at most 8 tokens (Limn's detector, checked every 16
  tokens), instead of letting it run to `max_tokens`. It only stops: no token
  is changed, and the reply ends with `finish_reason` `stop` like any other,
  so a client cannot tell it from the end-of-sequence token except by the
  unclosed SVG; the server log says `[unlimited-svg] loop guard: ...`. It
  fired on none of the 237 retained outputs that ended by themselves, greedy
  and sampled. `--svg-loop-guard off` turns it off.
- **Output is in the input image's own size.** The model always draws on a
  1024x1024 canvas, the padded 2048 square at half scale. By default the
  extension rewrites only the root `<svg>` tag: `viewBox` becomes the image's
  box on that canvas and `width` and `height` the input's pixel size, so a
  480x307 input comes back as
  `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 184.5 1024 655" width="480" height="307">`.
  Every byte after the tag is the model's. For an input of W x H pixels with
  W >= H the box is `(x0/2, y0/2, w/2, h/2)` with `w = 2048`,
  `h = round_half_even(H * 2048 / W)`, `x0 = round_half_even((2048 - w) / 2)`
  and `y0 = round_half_even((2048 - h) / 2)` (swap the roles of width and height
  when H > W), the placement of Pillow's `ImageOps.pad`.
- **The model's own canvas**, byte for byte, with `--svg-canvas model`:
  `gufo serve --port 8080 llm --model unlimited-svg --svg-canvas model` returns
  `<svg ... viewBox="0 0 1024 1024">...</svg>`, drawn over the whole padded
  square.
- **FP32 by default.** `--svg-precision fp32` (the default) computes every
  activation in FP32 over the BF16 weights, the vision tower, the decoder and
  its key/value cache included: the reference model widened to FP32
  (`model.float()`). The weights stay BF16 in memory. `--svg-precision bf16`
  is the model card's BF16 arithmetic and, greedy, 0.1.0's output byte for
  byte. FP32 draws better (Results), doubles the key/value cache (122,880
  bytes per token instead of 61,440) and takes longer to the first token
  (Limits).

`--context N` accepts 1061 to 32768; `--sessions N` gives each session its own
KV state, and execution is serialized.

[docs/example/sample-diagram.svg](docs/example/sample-diagram.svg) is the
greedy reply (`"temperature": 0`, default options), byte for byte, for the
synthetic [tests/fixtures/sample-diagram.png](tests/fixtures/sample-diagram.png).

## How it works

The extension is C++ and HIP over Gufo's public extension API. Gufo does
the serving, scheduling, sampling and prompt caching; the extension prepares
the image, runs the vision tower once per image, and runs the decoder.

- **Preprocessing** on the host, byte-identical to Pillow for PNG input.
- **Vision**: SAM ViT-B at 2048x2048 and CLIP-L on SAM features, as hipBLASLt
  GEMMs and small elementwise kernels; the 16,384-token global attention is
  computed in row chunks with an additive relative-position bias. In `fp32`
  each weight is widened exactly to FP32 just before its GEMM.
- **Decoder**: the DeepSeek-V2 MoE (12 layers, 64 routed and 2 shared
  experts, 6 per token). In `bf16`, kernels that reproduce PyTorch-ROCm's BF16
  arithmetic, adapted from
  [hy-memory-gufo-extension](https://github.com/mecattaf/hy-memory-gufo-extension).
  In `fp32`, FP32 activations throughout: wide GEMMs split each FP32 input
  exactly into three BF16 parts for hipBLASLt, decode steps use a one-row FP32
  kernel that reads the BF16 weights once, and decode attention is a split-K
  FP32 kernel over the FP32 key/value cache.
- **Text** is decoded from token ids with the ByteLevel table of
  `tokenizer.json`; no tokenizer runs on user text.
- The rounding points of every stage are listed in
  [docs/MODEL-CONTRACTS.md](docs/MODEL-CONTRACTS.md).

## Limits

- One image and the fixed prompt only: no free-text prompts, multi-turn chat,
  tools or structured output.
- The source-size output rewrites the root `<svg>` tag only. If that tag is not
  the model's usual `viewBox="0 0 1024 1024"` tag, or does not end within the
  first 2048 bytes, the text is returned unchanged. Shapes drawn outside the
  image box are clipped by the new viewport, not removed. A root `viewBox`
  scales uniformly, so a non-square box can be off by up to half a source
  pixel.
- No SVG validation or repair: dense images and photos can still run to the
  token limit or end with an SVG that does not parse, as in every runtime of
  this model, greedy most of all (greedy `fp32` finished two of the four long
  showcase inputs). The loop guard stops tight repeats early, but the SVG it
  returns is not closed, and a slow drift (a zigzag path whose coordinates
  keep changing) is not a repeat to it. Sampling, the default, or another
  seed is the makers' remedy.
- **Known limit: loading can hang.** Loading copies each weight to the GPU
  with a synchronous `hipMemcpy` straight from the model file's memory
  mapping. During qualification, with the weights on an NFS mount, most of
  the file evicted from the page cache (1.3 of 6.2 GB resident) and another
  job holding the host's IO pressure at 25 to 50 %, two loads in a row never
  finished: the process printed nothing after start, one thread spun at
  100 % CPU with the GPU idle, and the copy's DMA never signalled completion
  (stack in [docs/QUALITY.md](docs/QUALITY.md#5-tests-serving-and-speed-of-020)).
  Workaround: read the weights file once just before starting the server,
  for example `cat <model directory>/model-*.safetensors > /dev/null`;
  every load after that finished. 0.1.0 loads the same way. A fix (upload
  through a host staging buffer, so the DMA never reads the file mapping)
  is planned for 0.2.1; it is not in 0.2.0 because it could not be tested
  on the GPU before this release.
- Linux and gfx1151 only; no other GPU, no NPU, no quantized weights.
- WebP with an alpha channel or an EXIF orientation other than 1 is refused
  (Gufo's decoder drops WebP alpha and ignores its orientation), as is a
  transparent PNG that also carries an `eXIf` chunk. The alpha test reads what
  the file declares, so a WebP with an all-opaque alpha channel is refused too.
- JPEG decoding is not bit-identical to Pillow's.
- `fp32` is not bit-identical to PyTorch's FP32 either: its sums run in
  another order. Measured stage by stage (the vision tower from the image, the
  decoder from PyTorch's embeddings), every stage is within 6.3e-5 of
  PyTorch's (relative L2), and
  on the eight short showcase inputs the output is PyTorch's token for token;
  over thousands of tokens a near-tie eventually flips (on the three long
  photos at tokens 1230 to 6900, where PyTorch's own top two logits were within
  1.4e-4), and the drawing goes its own way from there.
- In `bf16` the vision tower is not bit-identical to PyTorch's BF16 on ROCm
  (0.1.0's limit, unchanged): the drawing differs from PyTorch's on some
  inputs about as much as PyTorch's own changes when only its attention
  backend changes; the mean raster scores are level.
- The first token takes longer in `fp32`: 3.9 s from the image file for
  `cad-9814b04d` on a quiet machine, against 2.0 s in 0.1.0. The FP32 vision
  tower takes 3.1 s of it (1.8 s in `bf16`) and the FP32 prefill of the
  1060-token prompt 0.6 s (0.08 s). In `bf16` the first token takes 2.0 s,
  as in 0.1.0.
- The decode rate falls with the context. Measured over one 31,708-token
  generation: `fp32` 99.3 tok/s around 2k tokens, 80.5 at 8k, 52.4 at 16k and
  32.5 at 31.5k; `bf16` 103.9, 85.6, 65.0 and 39.8 (0.1.0: 93.3, 61.3, 41.5,
  25.6). No HIP graph replay or batched decoding across sessions yet.
- One session generating 31,708 tokens at context 32768 peaked at 13.62 GB of
  device memory in `fp32` and 11.64 GB in `bf16`, 1.046 and 1.055 times the
  resource claim the module reports at load.

## Gufo compatibility

The `api_version` `>= 0.3.76` in `extension.json` is a floor only
([gufo-org/gufo-extension#56](https://github.com/gufo-org/gufo-extension/issues/56)):
the 0.3 minor must match the host's, and later 0.3 revisions only add promised
API. The promise is source compatibility; rebuild the module for each Gufo.
These included headers are outside that promise and may change without a
record:

| Header | Used for | Sources |
| --- | --- | --- |
| `<gufo/ext/experimental/state_memory.hpp>` | `gufo::mem::SessionState`, the session-state allocation Gufo's `docs/extension-api.md` prescribes | `src/unlimited_svg/session.hpp`, `session.cpp` |
| `<gufo/ext/experimental/admission_query.hpp>` | `gufo::hip::QueryAdmissionMemory`, without which the host skips the state-capacity admission check | `src/unlimited_svg/runner.cpp` |

No promised equivalent exists in Gufo 0.41.0. `roc::hipblas` and
`roc::hipblaslt` are SDK-found imported targets outside the API table.

Known to build:

| Gufo | Commit | API | Date |
| --- | --- | --- | --- |
| 0.41.0 | `06aea4c2a05a199eb053e10a14ec6ee4b858673f` | 0.3.76 | 2026-12-09 (0.1.0) and 2026-12-10 (0.2.0): built, tested and served ([QUALITY.md](docs/QUALITY.md)) |

Check these headers when updating Gufo.

## Tests

The tests are declared in `extension.json` and build with a Gufo checkout
(the extension SDK builds no tests).

The tests for 0.2.0 (as for 0.1.0) were built in a Gufo source tree at the tested commit,
inside its `checked` development shell, and run like this:

```sh
nix develop github:gufo-org/gufo/06aea4c2a05a199eb053e10a14ec6ee4b858673f#checked
cmake -S <gufo checkout> -B build $cmakeFlags \
  "-DCMAKE_HIP_STANDARD_LIBRARIES=-lstdc++ -lm" \
  -DGUFO_EXTENSION_DIRS=/absolute/path/to/unlimited-svg-gufo-extension
cmake --build build --target unlimited_svg_runner_probe \
  unlimited_svg_model_contract_test unlimited_svg_prompt_test ...  # every target in extension.json
GUFO_UNLIMITED_SVG_MODEL=<model directory> ctest --test-dir build -L unlimited_svg -L cpu
GUFO_UNLIMITED_SVG_MODEL=<model directory> ctest --test-dir build -L unlimited_svg -L gpu
```

The `checked` derivation's configure step also points Cargo at its vendored
crates, and the test binaries ran with its patched ROCm runtime first on
`LD_LIBRARY_PATH`.

The development tools compare with the upstream PyTorch model:

- `unlimited_svg_runner_probe` (built with the tests) generates for one image,
  teacher-forces a reference's ids, injects reference embeddings and dumps
  every stage;
- `tools/reference/reference_run.py` runs the upstream model from a
  hash-checked local snapshot and captures the reference's tensors;
- `tools/compare_stages.py` and `tools/token_parity.py` check gates G2 to G4,
  `tools/score_svg.py` scores drawings (G5);
- `tools/serving_check.py` checks a running or launched `gufo serve` over HTTP
  on the loopback interface.

[docs/RELEASING.md](docs/RELEASING.md) has the reference-side commands and
[docs/QUALITY.md](docs/QUALITY.md) the results.

Tests that need the model read its directory from `GUFO_UNLIMITED_SVG_MODEL`
and are skipped without it. GPU tests carry the `gpu` label.

## License and maintainer

MIT (SPDX `MIT AND BSD-3-Clause`: the kernels adapted from
hymemory incorporate PyTorch BSD-3-Clause material; see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)). Maintained by
[mecattaf](https://github.com/mecattaf). The weights are Baidu's, under MIT,
and are not part of this repository. This is an independent project, not
affiliated with Baidu or AMD. Written with Claude Code.
