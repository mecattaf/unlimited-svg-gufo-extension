# Unlimited-SVG for Gufo

A [Gufo](https://github.com/gufo-org/gufo) extension that runs
[Baidu Unlimited-SVG](https://huggingface.co/baidu/Unlimited-SVG), a 3.3B
image-to-SVG model (DeepEncoder vision tower and a 12-layer mixture-of-experts
decoder), on the GPU of AMD Strix Halo. It serves the original BF16 weights
through Gufo's OpenAI-compatible chat endpoint: send one image, get the
model's SVG text back.

> **Status.** Version 0.1.0, validated on 2026-12-09 against the upstream
> PyTorch model on the same machine: Linux x86-64, gfx1151 (Strix Halo),
> Gufo 0.41.0 (`06aea4c`, extension API 0.3.76). The decoder is
> bit-identical to the reference when given the reference's image
> embeddings. The vision tower is tolerance-checked, not bit-identical, so
> end-to-end drawings differ from PyTorch's on some inputs; the mean raster
> scores are level. No other GPU, operating system or Gufo release was tested
> ([docs/QUALITY.md](docs/QUALITY.md)).

## Results

| Measure | This extension | PyTorch reference, same machine |
| --- | --- | --- |
| Decode rate, `cad-9814b04d` (802 / 775 tokens) | 102.95 tok/s | 77.78 tok/s |
| Decode rate, `cad-212c653c` (3246 / 3091 tokens) | 93.57 tok/s | 74.70 tok/s |
| Decode rate, `calligraphy-b2036e4c` (8348 / 8484 tokens) | 76.91 tok/s | 61.30 tok/s |
| Time to first token, `cad-9814b04d` (image decode, preprocessing, vision, prefill) | 2.04 s | 2.85 s |
| Decoder alone, reference embeddings injected | all stages bit-identical; 775 of 775 tokens and EOS | |
| Teacher-forced agreement with the reference's ids, mean of 8 inputs | 95.68 % | 96.10 % with its attention on PyTorch's MATH backend |
| Raster PSNR / SSIM against the input, mean of 11 inputs | 15.96 dB / 0.801 | 15.57 dB / 0.793 |
| Peak device memory, one session, 31,708 tokens at context 32768 | 11.64 GB | |

Decode rates are tokens per second after the first, ours the median of three
runs back to back with one reference run. The 12th input repeats until the
30,000-token limit in both runtimes and has no score.

Method, per-stage parity and every raw number: [docs/QUALITY.md](docs/QUALITY.md)
and [docs/artifacts/](docs/artifacts/).

## Install

With Gufo 0.41.0, the release it was tested on:

```sh
gufo extension install https://github.com/mecattaf/unlimited-svg-gufo-extension@v0.1.0
```

To build it into Gufo instead, follow Gufo's
[build guide](https://github.com/gufo-org/gufo/blob/main/docs/install.md) and
pass `-DGUFO_EXTENSION_DIRS=/absolute/path/to/unlimited-svg-gufo-extension`.
Gufo also documents
[pinning modules with Nix](https://github.com/gufo-org/gufo/blob/main/docs/extensions.md#pinning-modules-with-nix);
that form was not tried with this extension.

The module builds in seconds on the machine above; the build needs no
network ([install-verification.json](docs/artifacts/install-verification.json)).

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
  orientation); send such an image as PNG.
- **Send `max_tokens`.** Without it Gufo generates until the end-of-sequence
  token or the context (32768) is full. The model card uses 30000.
- **Greedy by default** (temperature 0). A request may set `temperature`,
  `top_p`, `top_k`, `min_p`, `seed`, and penalties under Gufo's names
  (`repeat_penalty`, `repeat_last_n`, `frequency_penalty`,
  `presence_penalty`); a request that sets only `temperature` keeps top_k 0,
  top_p 1 and min_p 0. Gufo's server ignores fields it does not know before
  the extension sees the request, so vLLM's `repetition_penalty` (and
  `no_repeat_ngram_size`, `min_tokens`, ...) has no effect: use
  `repeat_penalty`. `n` other than 1, `logit_bias` and llama.cpp samplers
  such as `mirostat` are refused with HTTP 400. Checked through the server:
  [docs/artifacts/request-parameters.json](docs/artifacts/request-parameters.json).
- **`--svg-loop-guard on`** ends a generation whose last 256 tokens repeat
  with a period of at most 8 tokens (Limn's detector, checked every 16
  tokens), instead of letting it run to `max_tokens`. It only stops: no token
  is changed, and the reply ends with `finish_reason` `stop` like any other,
  so a client cannot tell it from the end-of-sequence token except by the
  unclosed SVG; the server log says `[unlimited-svg] loop guard: ...`. Off by
  default.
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
- **FP32 decoder by default.** `--svg-precision fp32` (the default) keeps
  every decoder activation, the KV cache included, in FP32 over the BF16
  weights, the arithmetic of the reference model widened to FP32
  (`model.float()`). `--svg-precision bf16` is 0.1.0's decoder, bit-identical
  to the reference under BF16 autocast. FP32 doubles the KV cache.

`--context N` accepts 1061 to 32768; `--sessions N` gives each session its own
KV state, and execution is serialized.

[docs/example/sample-diagram.svg](docs/example/sample-diagram.svg) is the
reply, byte for byte, for the synthetic
[tests/fixtures/sample-diagram.png](tests/fixtures/sample-diagram.png).

## How it works

The extension is C++ and HIP over Gufo's public extension API. Gufo does
the serving, scheduling, sampling and prompt caching; the extension prepares
the image, runs the vision tower once per image, and runs the decoder.

- **Preprocessing** on the host, byte-identical to Pillow for PNG input.
- **Vision**: SAM ViT-B at 2048x2048 and CLIP-L on SAM features, as hipBLASLt
  GEMMs and small elementwise kernels; the 16,384-token global attention is
  computed in row chunks with an additive relative-position bias.
- **Decoder**: the DeepSeek-V2 MoE (12 layers, 64 routed and 2 shared
  experts, 6 per token) with kernels that reproduce PyTorch-ROCm arithmetic,
  adapted from [hy-memory-gufo-extension](https://github.com/mecattaf/hy-memory-gufo-extension).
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
- No SVG validation or repair: dense images and photos can repeat until the
  token limit, as in every runtime of this model. `--svg-loop-guard on` stops
  the tight repeats early, but the SVG it returns is not closed.
- Linux and gfx1151 only; no other GPU, no NPU, no quantized weights.
- WebP with an alpha channel or an EXIF orientation other than 1 is refused
  (Gufo's decoder drops WebP alpha and ignores its orientation), as is a
  transparent PNG that also carries an `eXIf` chunk. The alpha test reads what
  the file declares, so a WebP with an all-opaque alpha channel is refused too.
- JPEG decoding is not bit-identical to Pillow's.
- The vision tower is not bit-identical to PyTorch on ROCm. Free running, the
  drawing differs from PyTorch's on some inputs, sometimes for the worse and
  sometimes for the better, about as much as PyTorch's own drawing changes
  when only its attention backend changes; the mean raster scores are level
  (PSNR 15.96 against 15.57 dB, SSIM 0.801 against 0.793 over 11 inputs).
- No fast decode kernels, HIP graph replay or batched decoding across sessions
  yet. The decode rate falls with the context: 93.3 tok/s around 2k tokens,
  41.5 at 16k, 25.6 at 31.5k.
- One session generating 31,708 tokens at context 32768 peaked at 11.64 GB of
  device memory, 1.055 times the resource claim the module reports at load.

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
| 0.41.0 | `06aea4c2a05a199eb053e10a14ec6ee4b858673f` | 0.3.76 | 2026-12-09: built, tested and served ([QUALITY.md](docs/QUALITY.md)) |

Check these headers when updating Gufo.

## Tests

The tests are declared in `extension.json` and build with a Gufo checkout
(the extension SDK builds no tests).

The tests for 0.1.0 were built in a Gufo source tree at the tested commit,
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
