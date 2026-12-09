# Third-party notices

This extension is licensed under Apache-2.0. Some kernels incorporate
PyTorch BSD-3-Clause material, so the SPDX expression for the extension is
`Apache-2.0 AND BSD-3-Clause`. The repository contains no model weights.

| Project | Used for | License | Revision | Source |
| --- | --- | --- | --- | --- |
| PyTorch | Reduction order of the RMSNorm and LayerNorm kernels in `src/unlimited_svg/native_ops.hip` (inherited from hy-memory-gufo-extension); the antialiased bicubic weights that `src/unlimited_svg/position_tables.cpp` ports from ATen | `BSD-3-Clause` | `a8ec1f47c5b233927bf23f5cd8f68db3475af226` | [pytorch/pytorch](https://github.com/pytorch/pytorch) |
| Pillow | `src/unlimited_svg/image.cpp` reimplements the documented behaviour of `Image.resize(BICUBIC)`, `ImageOps.pad` and alpha compositing; no code copied | `MIT-CMU` | `12.3.0` | [python-pillow/Pillow](https://github.com/python-pillow/Pillow) |
| Hugging Face tokenizers | `src/unlimited_svg/detokenizer.cpp` reimplements the ByteLevel decode rule; no code copied | `Apache-2.0` | `0.20.3` | [huggingface/tokenizers](https://github.com/huggingface/tokenizers) |
| hy-memory-gufo-extension | Own work by the same author: the BF16 kernels and `Blas` (`native_ops.*`), `launch_geometry.hpp`, the session adapter (`session.*`), the safetensors loader, runner and provider structure, `tests/launch_geometry_test.cpp`, `tests/native_ops_test.cpp`, `tests/session_test.cpp`, the attention fixture and `tools/reference/capture_attention_fixture.py` | `Apache-2.0` | `ee41e9269991b8c0d68a93f1c3c551538854786c` | [mecattaf/hy-memory-gufo-extension](https://github.com/mecattaf/hy-memory-gufo-extension) |
| granite-gufo-extension | Own work by the same author: the Pillow-exact bicubic resize (`image.cpp`) and the image prompt context of the runner | `Apache-2.0` | `6d0d70f947c5818a4b1bce1c41980e0148932a5b` | [mecattaf/granite-gufo-extension](https://github.com/mecattaf/granite-gufo-extension) |
| Unlimited-SVG model code | The upstream Python (`modeling_unlimitedsvg.py`, `modeling_deepseekv2.py`, `deepencoder.py`) is the specification the C++ follows; no code copied | `MIT` | `b639846504cd82058351bd2db65da17c4a848b6c` | [baidu/Unlimited-SVG](https://huggingface.co/baidu/Unlimited-SVG) |
| ROCm HIP, hipBLAS, hipBLASLt | Linked from the Gufo SDK's ROCm; not vendored | `MIT` | the SDK's | [ROCm](https://github.com/ROCm) |

| License text | Projects |
| --- | --- |
| [LICENSE](LICENSE) | this extension, hy-memory-gufo-extension, granite-gufo-extension (Apache-2.0) |
| [third_party/pytorch-LICENSE](third_party/pytorch-LICENSE) | PyTorch |

`LICENSE` and `third_party/pytorch-LICENSE` are installed with the module.
Gufo is distributed separately under its own MIT license. HIP, hipBLAS and
hipBLASLt are supplied by the host ROCm installation and found by the Gufo
SDK's HIP build; `extension.cmake` stops at configure if `hip::host`,
`roc::hipblas` or `roc::hipblaslt` is missing.

Model license check: at the pinned revision
`b639846504cd82058351bd2db65da17c4a848b6c`, `baidu/Unlimited-SVG/LICENSE`
(1,060 bytes, SHA-256
`574897fbc28338fab9e68c92e2ee17b5a011e0e7dca3dab94974a1db80863c56`, pinned in
`models.lock.json` and installed with the weights) begins "MIT License /
Copyright (c) 2026 Baidu", and the model card front matter declares
`license: mit`, so `extension.json` lists `mit`. Checked 2026-12-09.

Test fixtures: `tests/fixtures/config.json` is the model's own `config.json`
(2,898 bytes, MIT, Baidu) at the pinned revision.
`tests/fixtures/eager_attention_gfx1151.bf16` is generated: the output of
unmodified PyTorch on small synthetic inputs, made by
`tools/reference/capture_attention_fixture.py`. `sample-diagram.png` and
`sample-logo-rgba.png` are drawn by `tools/reference/make_sample.py` and
contain no third-party material. None of the fixtures contains weights.
[tests/fixtures/PROVENANCE.md](tests/fixtures/PROVENANCE.md) gives the
command for each.
