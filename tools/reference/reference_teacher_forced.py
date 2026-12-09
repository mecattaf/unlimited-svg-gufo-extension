#!/usr/bin/env python3
"""Teacher-forced agreement of the reference with its own tokens under another vision attention.

  reference_teacher_forced.py --variant {none,math,ours} --reference-ids TOKEN_IDS.json [--free]
                              -- REFERENCE_RUN_ARGS...

What it measures: the floor of gate G4 (plan 12, amendment A3). The upstream model is loaded
and run exactly as reference_run.py (beside this file) runs it, through its own incremental
generate(), with only the vision tower's scaled_dot_product_attention changed:

  none  unchanged; a control that must agree at every position
  math  SDPA forced to PyTorch's MATH backend instead of the default kernel (AOTriton's
        EFFICIENT_ATTENTION on gfx1151)
  ours  this extension's attention arithmetic, emulated: FP32 scores (plus the BF16 bias),
        FP32 softmax rounded to BF16, BF16 PV, in blocks of 2048 query rows

The decoder uses eager attention, so only SAM and CLIP call SDPA. At every step a logits
processor records whether argmax(scores) equals the reference id, then forces the reference
id (teacher forcing). With --free nothing is forced: the run is free-running greedy (up to
30000 new tokens) and the agreement compares its argmaxes with the reference ids position by
position.

REFERENCE_RUN_ARGS are reference_run.py's own (--snapshot, --image, --out, ...); this tool
sets --max-new-tokens (the reference length, or 30000 with --free). reference_run.py writes
its usual output directory. This tool prints one JSON line last: variant, positions, steps,
agree, agreement (four decimals), first_disagreement, first_token. Run it with the reference
interpreter inside runtime-test with the GPU allowed, as reference_run.py.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from pathlib import Path

VARIANTS = ("none", "math", "ours")
QUERY_BLOCK = 2048
FREE_RUNNING_TOKENS = 30000


def load_reference_run():
    path = Path(__file__).resolve().with_name("reference_run.py")
    spec = importlib.util.spec_from_file_location("reference_run", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, path


def main() -> int:
    argv = sys.argv[1:]
    if "--" not in argv:
        raise SystemExit("usage: reference_teacher_forced.py --variant V --reference-ids FILE [--free] "
                         "-- REFERENCE_RUN_ARGS...")
    split = argv.index("--")
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--variant", required=True, choices=VARIANTS)
    parser.add_argument("--reference-ids", required=True, type=Path,
                        help="the reference's token_ids.json (a list, or an object with 'ids')")
    parser.add_argument("--free", action="store_true",
                        help="free-running greedy: compare argmaxes, force nothing")
    args = parser.parse_args(argv[:split])
    passthrough = argv[split + 1:]

    reference = json.loads(args.reference_ids.read_text())
    reference = reference["ids"] if isinstance(reference, dict) else reference
    rr, script = load_reference_run()

    import torch
    import torch.nn.functional as F
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from transformers import LogitsProcessor, LogitsProcessorList

    bf16 = torch.bfloat16
    original_sdpa = F.scaled_dot_product_attention

    def ours(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, **_):
        with torch.autocast("cuda", enabled=False):
            factor = scale if scale is not None else 1.0 / math.sqrt(q.shape[-1])
            outs = []
            for start in range(0, q.shape[-2], QUERY_BLOCK):
                s = torch.matmul(q[..., start:start + QUERY_BLOCK, :].float(), k.float().transpose(-1, -2)) * factor
                if attn_mask is not None:
                    s = s + attn_mask[..., start:start + QUERY_BLOCK, :].float()
                outs.append(torch.matmul(torch.softmax(s, dim=-1).to(bf16), v))
                del s
            return torch.cat(outs, dim=-2)

    def math_backend(*positional, **keywords):
        with sdpa_kernel([SDPBackend.MATH]):
            return original_sdpa(*positional, **keywords)

    class Force(LogitsProcessor):
        def __init__(self, free: bool):
            self.free = free
            self.step, self.agree, self.first_disagreement, self.first_token = 0, 0, None, None

        def __call__(self, input_ids, scores):
            top = int(scores[0].argmax())
            if self.step == 0:
                self.first_token = top
            if self.step < len(reference):
                if top == reference[self.step]:
                    self.agree += 1
                elif self.first_disagreement is None:
                    self.first_disagreement = self.step
                if not self.free:
                    forced = torch.full_like(scores, -math.inf)
                    forced[:, reference[self.step]] = 0
                    scores = forced
            self.step += 1
            return scores

    force = Force(args.free)
    original_load = rr.load_upstream

    def load_upstream(snapshot):
        modeling, hashes = original_load(snapshot)
        cls = modeling.UnlimitedSVGForCausalLM
        base = cls.generate

        def generate(self, *positional, **keywords):
            keywords["logits_processor"] = LogitsProcessorList([force])
            return base(self, *positional, **keywords)

        cls.generate = generate
        return modeling, hashes

    if args.variant == "ours":
        F.scaled_dot_product_attention = ours
    elif args.variant == "math":
        F.scaled_dot_product_attention = math_backend
    rr.load_upstream = load_upstream
    limit = FREE_RUNNING_TOKENS if args.free else len(reference)
    sys.argv = [str(script)] + passthrough + ["--max-new-tokens", str(limit)]
    try:
        status = rr.main()
    finally:
        F.scaled_dot_product_attention = original_sdpa
    print(json.dumps({"variant": args.variant, "positions": len(reference), "steps": force.step,
                      "agree": force.agree, "agreement": round(force.agree / len(reference), 4),
                      "first_disagreement": force.first_disagreement, "first_token": force.first_token}),
          flush=True)
    return status


if __name__ == "__main__":
    sys.exit(main())
