#!/usr/bin/env python3
"""Replay single SAM blocks and CLIP layers of the reference from its own captured inputs.

  reference_vision_replay.py --snapshot DIR --tensors EXT_TENSORS_DIR --out OUT.json
                             [--clip-layers 1,8,15,16,20] [--sam-blocks 1,2]

What it measures: how much one vision layer moves when only its attention arithmetic changes,
with the exact input (plan 12, amendment A3, the per-layer replay range). For each listed
layer N the upstream module (checkpoint weights, the reference's BF16 autocast) runs on the
captured output of layer N - 1, and is compared with the captured output of layer N:

  default_vs_capture         the module as is; must be 0 (proves the replay is exact)
  <BACKEND>_vs_default       scaled_dot_product_attention forced to MATH,
                             EFFICIENT_ATTENTION or FLASH_ATTENTION, against the default
                             (shows which kernel the default dispatch uses)
  emulated_ours_vs_capture   SDPA replaced by this extension's arithmetic: FP32 scores
                             (plus the BF16 bias), FP32 softmax rounded to BF16, BF16 PV
  emulated_fp32_vs_capture   the same scores, FP32 softmax, FP32 P @ FP32 V, one rounding

Each comparison gives rel_l2, the fraction of bit-identical elements (exact), and the maximum
and median per-row relative error. It also records the SDPA flags and checks whether the
jit-scripted quick_gelu, warmed up without autocast, equals the eager BF16 form or the
one-rounding FP32 form. DIR is the model snapshot that reference_run.py (beside this file)
loads; EXT_TENSORS_DIR is the tensors/ directory of a reference_run.py --capture-extended run.
Run it with the reference interpreter inside runtime-test with the GPU allowed.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from pathlib import Path

QUERY_BLOCK = 2048


def load_reference_run():
    path = Path(__file__).resolve().with_name("reference_run.py")
    spec = importlib.util.spec_from_file_location("reference_run", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def layer_list(text: str) -> list[int]:
    layers = [int(item) for item in text.split(",") if item]
    if not layers or min(layers) < 1:
        raise argparse.ArgumentTypeError("a comma-separated list of layer numbers >= 1")
    return layers


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--snapshot", required=True, type=Path, help="local snapshot of the model")
    parser.add_argument("--tensors", required=True, type=Path,
                        help="tensors/ of a reference_run.py --capture-extended run")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--clip-layers", type=layer_list, default=[1, 8, 15, 16, 20])
    parser.add_argument("--sam-blocks", type=layer_list, default=[1, 2])
    args = parser.parse_args()
    snapshot, ext = args.snapshot, args.tensors

    rr = load_reference_run()

    import numpy as np
    import torch
    import torch.nn.functional as F
    from safetensors import safe_open
    from torch.nn.attention import SDPBackend, sdpa_kernel

    rr.load_upstream(snapshot)
    de = sys.modules[f"{rr.PACKAGE}.deepencoder"]
    dev = "cuda"
    bf16 = torch.bfloat16
    report = {"flags": {}}
    cuda_backends = torch.backends.cuda
    for name in ("flash_sdp_enabled", "mem_efficient_sdp_enabled", "math_sdp_enabled",
                 "fp16_bf16_reduction_math_sdp_allowed"):
        fn = getattr(cuda_backends, name, None)
        report["flags"][name] = fn() if fn else "absent"
    print("flags", report["flags"], flush=True)

    def load_prefix(module, prefix):
        state = {}
        with safe_open(str(snapshot / rr.SHARD), "pt", device="cpu") as f:
            for name in f.keys():
                if name.startswith(prefix):
                    state[name[len(prefix):]] = f.get_tensor(name)
        missing, unexpected = module.load_state_dict(state, strict=False)
        print(prefix, "missing", missing, "unexpected", unexpected, flush=True)
        return module.to(dev, bf16).eval()

    def ref(name):
        return torch.from_numpy(np.load(ext / f"{name}.npy")).to(dev)

    def compare(a, b):
        a, b = a.float(), b.float()
        d = (a - b).double()
        rel = float(d.norm() / b.double().norm())
        exact = float((a == b).float().mean())
        rows = a.reshape(-1, a.shape[-1]), b.reshape(-1, b.shape[-1])
        row_rel = ((rows[0] - rows[1]).double().norm(dim=1) / rows[1].double().norm(dim=1).clamp_min(1e-30))
        return {"rel_l2": round(rel, 6), "exact": round(exact, 6), "max_row_rel": round(float(row_rel.max()), 5),
                "median_row_rel": round(float(row_rel.median()), 6)}

    original_sdpa = F.scaled_dot_product_attention

    def emulate(kind):
        def sdpa(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, **_):
            with torch.autocast("cuda", enabled=False):
                factor = scale if scale is not None else 1.0 / math.sqrt(q.shape[-1])
                outputs = []
                for start in range(0, q.shape[-2], QUERY_BLOCK):
                    qs = q[..., start:start + QUERY_BLOCK, :]
                    s = torch.matmul(qs.float(), k.float().transpose(-1, -2)) * factor
                    if attn_mask is not None:
                        s = s + attn_mask[..., start:start + QUERY_BLOCK, :].float()
                    p = torch.softmax(s, dim=-1)
                    if kind == "ours":
                        o = torch.matmul(p.to(bf16), v)
                    else:
                        o = torch.matmul(p, v.float()).to(bf16)
                    outputs.append(o)
                    del s, p
                return torch.cat(outputs, dim=-2)
        return sdpa

    def variants(run, target, label):
        result = {}
        with torch.autocast("cuda", dtype=bf16), torch.no_grad():
            default = run()
            result["default_vs_capture"] = compare(default, target)
            for backend in (SDPBackend.MATH, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.FLASH_ATTENTION):
                try:
                    with sdpa_kernel([backend]):
                        out = run()
                    result[f"{backend.name}_vs_default"] = compare(out, default)
                except Exception as error:  # noqa: BLE001 (a backend without a kernel is a result)
                    result[f"{backend.name}_vs_default"] = f"error: {type(error).__name__}: {str(error)[:120]}"
            for kind in ("ours", "fp32"):
                F.scaled_dot_product_attention = emulate(kind)
                try:
                    out = run()
                finally:
                    F.scaled_dot_product_attention = original_sdpa
                result[f"emulated_{kind}_vs_capture"] = compare(out, target)
        print(label, json.dumps(result), flush=True)
        return result

    # quick_gelu fusion: warm the scripted function, then compare with the eager forms.
    with torch.no_grad():
        t = (torch.randn(4096, 4096, device=dev) * 3).to(bf16)
        for _ in range(6):
            scripted = de.quick_gelu(t)
        eager = t * torch.sigmoid(1.702 * t)
        single = (t.float() * torch.sigmoid(1.702 * t.float())).to(bf16)
        report["quick_gelu"] = {"scripted_equals_eager_bf16": bool(torch.equal(scripted, eager)),
                                "scripted_equals_fp32_once": bool(torch.equal(scripted, single)),
                                "scripted_vs_eager_differing": int((scripted != eager).sum()),
                                "scripted_vs_fp32_once_differing": int((scripted != single).sum())}
        print("quick_gelu", report["quick_gelu"], flush=True)

    clip = load_prefix(de.build_clip_l(), "model.vision_model.")
    report["clip"] = {}
    for layer in args.clip_layers:
        x = ref(f"clip.layer.{layer - 1}")
        target = ref(f"clip.layer.{layer}")
        report["clip"][str(layer)] = variants(lambda: clip.transformer.layers[layer](x), target,
                                              f"clip.layer.{layer}")
    del clip
    torch.cuda.empty_cache()

    sam = load_prefix(de.build_sam_vit_b(), "model.sam_model.")
    report["sam"] = {}
    for block in args.sam_blocks:
        x = ref(f"sam.block.{block - 1}").to(bf16)
        target = ref(f"sam.block.{block}")
        report["sam"][str(block)] = variants(lambda: sam.blocks[block](x), target, f"sam.block.{block}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1))
    print("done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
