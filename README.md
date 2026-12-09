# Unlimited-SVG for Gufo

A [Gufo](https://github.com/gufo-org/gufo) extension that runs
[Baidu Unlimited-SVG](https://huggingface.co/baidu/Unlimited-SVG), a 3.3B
image-to-SVG model (DeepEncoder vision tower and a 12-layer mixture-of-experts
decoder), on the GPU of AMD Strix Halo. It serves the original BF16 weights
through Gufo's OpenAI-compatible chat endpoint: send one image, get the
model's SVG text back.

> **Status.** TODO(release): what is validated, on which Gufo commit and
> GPU, and what is not. Tested on Linux x86-64 with gfx1151 (Strix Halo)
> only. The decoder reproduces the reference's arithmetic; the vision tower is
> not bit-identical to the PyTorch reference and is gated by stage error and
> token agreement ([docs/QUALITY.md](docs/QUALITY.md)).

## Results

| Measure | This extension | PyTorch reference, same host |
| --- | --- | --- |
| Decode rate, 775-token output | TODO(release) | TODO(release) |
| Decode rate, about 3k tokens | TODO(release) | TODO(release) |
| Decode rate, about 8.5k tokens | TODO(release) | TODO(release) |
| Time to first token, warm | TODO(release) | TODO(release) |
| Teacher-forced next-token agreement (8 cases) | TODO(release) | (reference ids) |
| Raster PSNR / SSIM, mean of 12 cases | TODO(release) | TODO(release) |
| Device memory, one session, context 32768 | TODO(release) | |

Method, per-stage parity and every raw number: [docs/QUALITY.md](docs/QUALITY.md)
and [docs/artifacts/](docs/artifacts/).

## Install

With Gufo 0.41.0 or newer:

```sh
gufo extension install https://github.com/mecattaf/unlimited-svg-gufo-extension@v0.1.0
```

To build it into Gufo instead, follow Gufo's
[build guide](https://github.com/gufo-org/gufo/blob/main/docs/install.md) and
pass `-DGUFO_EXTENSION_DIRS=/absolute/path/to/unlimited-svg-gufo-extension`.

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
- **Send `max_tokens`.** Without it Gufo generates until the end-of-sequence
  token or the context (32768) is full. The model card uses 30000.
- **Greedy by default** (temperature 0). A request's `temperature`, `top_p`
  and `seed` are honoured.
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

`--context N` accepts 1061 to 32768; `--sessions N` gives each session its own
KV state, and execution is serialized.

## How it works

TODO(release): a short description, after the implementation is final.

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
- No SVG validation or repair, and no loop detection: dense images can repeat
  until the token limit, as in every runtime of this model.
- Linux and gfx1151 only; no other GPU, no NPU, no quantized weights.
- Transparent WebP is not supported (Gufo's decoder drops WebP alpha), and a
  transparent PNG that also carries an `eXIf` chunk is rejected.
- JPEG decoding is not bit-identical to Pillow's.
- No fast decode kernels, HIP graph replay or batched decoding across sessions
  yet.
- TODO(release): measured limits (time to first token relative to the
  reference, memory).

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

Check these headers when updating Gufo.

## Tests

The tests are declared in `extension.json` and build with a Gufo checkout
(the extension SDK builds no tests).

TODO(release): the exact build and `ctest` commands that were run, and the
tools under `tools/` (`runner_probe`, `compare_stages.py`, `score_svg.py`,
`serving_check.py`).

Tests that need the model read its directory from `GUFO_UNLIMITED_SVG_MODEL`
and are skipped without it. GPU tests carry the `gpu` label.

## License and maintainer

MIT (SPDX `MIT AND BSD-3-Clause`: the kernels adapted from
hymemory incorporate PyTorch BSD-3-Clause material; see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)). Maintained by
[mecattaf](https://github.com/mecattaf). The weights are Baidu's, under MIT,
and are not part of this repository. This is an independent project, not
affiliated with Baidu or AMD. Written with Claude Code.
