# Fixture provenance

| File | Origin | Command |
| --- | --- | --- |
| `config.json` | The model's own `config.json` at revision `b639846504cd82058351bd2db65da17c4a848b6c` (2,898 bytes, SHA-256 `3e2add1fd92fdb163f02be3af1ae9b765f3e1bf3cd018ea0b6fbce9207ca3f7f`, MIT, Baidu) | copied unchanged from the model repository |
| `eager_attention_gfx1151.bf16`, `eager_attention_gfx1151.json` | Output of unmodified PyTorch attention (torch 2.13.0+rocm10.1.0, git `a8ec1f47c5b233927bf23f5cd8f68db3475af226`, gfx1151) on synthetic inputs; copied unchanged from hy-memory-gufo-extension at `ee41e9269991b8c0d68a93f1c3c551538854786c`. The JSON's `generator_sha256` is the SHA-256 of `tools/reference/capture_attention_fixture.py` | `python3 tools/reference/capture_attention_fixture.py OUTPUT.bf16` on the GPU host (writes OUTPUT.bf16 and its JSON) |
| `sample-diagram.png`, `sample-logo-rgba.png` | Drawn by this repository's script with Pillow 12.3.0; own work, no third-party content | `python3 tools/reference/make_sample.py tests/fixtures` |

Fixtures added by the image and text packages (`preprocess_cases.json`,
`position_tables.json`, `detokenizer_cases.json`) get their rows here when
they are merged.
