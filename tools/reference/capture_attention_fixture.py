#!/usr/bin/env python3
"""Freeze an independent Torch eager-attention result for the model-free test.

Run only in the pinned ROCm reference closure on the qualification GPU. This
script does not import extension code and uses ordinary, unmodified Torch ops.
The tiny input formulas use exactly representable BF16 values.
"""

import argparse
import hashlib
import json
from pathlib import Path

import torch


def raw_bf16(tensor):
    return tensor.detach().cpu().contiguous().view(torch.uint16).numpy().astype("<u2").tobytes()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    metadata_path = args.output.with_suffix(".json")
    if args.output.exists() or metadata_path.exists():
        raise SystemExit("refusing an existing fixture or provenance file")
    rows, heads, kv_heads, dim = 3, 4, 2, 128
    dtype, device = torch.bfloat16, "cuda"
    q = torch.tensor([(i % 23 - 11) / 16 for i in range(rows * heads * dim)],
                     dtype=dtype, device=device).reshape(rows, heads, dim)
    k = torch.tensor([(i % 19 - 9) / 16 for i in range(rows * kv_heads * dim)],
                     dtype=dtype, device=device).reshape(rows, kv_heads, dim)
    v = torch.tensor([(i % 17 - 8) / 16 for i in range(rows * kv_heads * dim)],
                     dtype=dtype, device=device).reshape(rows, kv_heads, dim)
    with torch.inference_mode():
        query = q.transpose(0, 1).unsqueeze(0)
        key = k.transpose(0, 1).unsqueeze(0)
        value = v.transpose(0, 1).unsqueeze(0)
        key = key[:, :, None].expand(1, kv_heads, heads // kv_heads, rows, dim).reshape(1, heads, rows, dim)
        value = value[:, :, None].expand(1, kv_heads, heads // kv_heads, rows, dim).reshape(1, heads, rows, dim)
        scores = torch.matmul(query, key.transpose(2, 3)) * (dim ** -0.5)
        mask = torch.full((rows, rows), torch.finfo(dtype).min, dtype=dtype, device=device).triu(diagonal=1)
        probabilities = torch.nn.functional.softmax(scores + mask, dim=-1, dtype=torch.float32).to(dtype)
        output = torch.matmul(probabilities, value).transpose(1, 2).contiguous().reshape(rows, heads * dim)
        torch.cuda.synchronize()
    payload = raw_bf16(output)
    metadata = {
        "schema": "hymemory.independent-attention-fixture.v1",
        "reference": "Unmodified Torch matmul, causal BF16 mask, FP32 softmax, BF16 probabilities, matmul",
        "torch": torch.__version__,
        "torch_git_version": torch.version.git_version,
        "gpu": torch.cuda.get_device_name(0),
        "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "shape": {"queries": rows, "keys": rows, "query_heads": heads, "kv_heads": kv_heads, "head_dim": dim},
        "inputs_sha256": {name: hashlib.sha256(raw_bf16(tensor)).hexdigest()
                          for name, tensor in [("query_token_major", q), ("key_token_major", k), ("value_token_major", v)]},
        "output_dtype": "BF16 little-endian uint16 representation",
        "output_bytes": len(payload),
        "output_sha256": hashlib.sha256(payload).hexdigest(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as handle:
        handle.write(payload)
    with metadata_path.open("x") as handle:
        json.dump(metadata, handle, indent=2)
        handle.write("\n")
    print(json.dumps(metadata))


if __name__ == "__main__":
    main()
