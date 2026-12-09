#!/usr/bin/env python3
"""The reference's own vision tower with PyTorch's MATH attention, against its captured stages.

  reference_math_tower.py --snapshot DIR --tensors EXT_TENSORS_DIR --out OUT.json

What it measures: the floor of gate G2 (plan 12, amendment A3). The upstream SAM and CLIP
modules (checkpoint weights, the reference's BF16 autocast) run from the captured
pixel_values_global, with scaled_dot_product_attention forced to PyTorch's MATH backend
instead of the default kernel (AOTriton's EFFICIENT_ATTENTION on gfx1151), in SAM only, in
CLIP only and in both. Each result is compared with the captured sam_out and clip_out:

  rel_l2          ||ours - capture|| / ||capture|| over the whole tensor
  median_row_rel  the median over tokens of ||row error|| / ||capture row|| (torch.median:
                  the lower of the two middle values for an even count)
  worst_rows      the four tokens with the largest row error, [row, error]

The variant "ref" runs the default kernel and must give 0 (it proves the replay). sam_out
rows are its spatial positions (NCHW moved to NHWC). DIR is the model snapshot that
reference_run.py (beside this file) loads; EXT_TENSORS_DIR is the tensors/ directory of a
reference_run.py --capture-extended run of the same image. Run it with the reference
interpreter inside runtime-test with the GPU allowed. Prints one line per variant and writes
all of them to OUT.json.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

VARIANTS = (("ref", None, None), ("math_sam", "math", None), ("math_clip", None, "math"),
            ("math_both", "math", "math"))


def load_reference_run():
    path = Path(__file__).resolve().with_name("reference_run.py")
    spec = importlib.util.spec_from_file_location("reference_run", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--snapshot", required=True, type=Path, help="local snapshot of the model")
    parser.add_argument("--tensors", required=True, type=Path,
                        help="tensors/ of a reference_run.py --capture-extended run")
    parser.add_argument("--out", required=True, type=Path)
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
    dev, bf16 = "cuda", torch.bfloat16

    def load_prefix(module, prefix):
        state = {}
        with safe_open(str(snapshot / rr.SHARD), "pt", device="cpu") as f:
            for name in f.keys():
                if name.startswith(prefix):
                    state[name[len(prefix):]] = f.get_tensor(name)
        module.load_state_dict(state, strict=False)
        return module.to(dev, bf16).eval()

    def compare(a, b):
        a, b = a.float().reshape(-1, a.shape[-1]), b.float().reshape(-1, b.shape[-1])
        d = (a - b).double()
        row = d.norm(dim=1) / b.double().norm(dim=1).clamp_min(1e-30)
        order = torch.argsort(row, descending=True)[:4]
        return {"rel_l2": round(float(d.norm() / b.double().norm()), 6),
                "median_row_rel": round(float(row.median()), 6),
                "worst_rows": [[int(r), round(float(row[r]), 4)] for r in order]}

    original = F.scaled_dot_product_attention

    def math_backend(*positional, **keywords):
        with sdpa_kernel([SDPBackend.MATH]):
            return original(*positional, **keywords)

    sam = load_prefix(de.build_sam_vit_b(), "model.sam_model.")
    clip = load_prefix(de.build_clip_l(), "model.vision_model.")
    pixels = torch.from_numpy(np.load(ext / "pixel_values_global.npy")).to(dev).to(bf16)
    ref_sam = torch.from_numpy(np.load(ext / "sam_out.npy")).to(dev)
    ref_clip = torch.from_numpy(np.load(ext / "clip_out.npy")).to(dev)
    dummy = torch.zeros(1, device=dev)
    report = {}
    for name, sam_kind, clip_kind in VARIANTS:
        with torch.autocast("cuda", dtype=bf16), torch.no_grad():
            F.scaled_dot_product_attention = math_backend if sam_kind else original
            try:
                s = sam(pixels)
            finally:
                F.scaled_dot_product_attention = original
            F.scaled_dot_product_attention = math_backend if clip_kind else original
            try:
                c = clip(dummy, s)
            finally:
                F.scaled_dot_product_attention = original
        report[name] = {"sam_out": compare(s.permute(0, 2, 3, 1), ref_sam.permute(0, 2, 3, 1)),
                        "clip_out": compare(c, ref_clip)}
        print(name, json.dumps(report[name]), flush=True)
        del s, c
        torch.cuda.empty_cache()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
