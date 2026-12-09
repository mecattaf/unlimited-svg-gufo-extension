#!/usr/bin/env python3
"""Markdown tables from tools/rubric.py's scores.json (plan 10, N8).

  rubric_table.py scores.json --ids a,b,... --labels L1,L2,... [--noise L1,L2,...] [--base LABEL]

Prints, in this order:
  1. per input and label: tokens [noEOS] [badXML] / PSNR dB, SSIM against the input /
     PSNR dB, SSIM against the published render, with the published SVG's own score
     against the input in the second column ("not run" for a missing output);
  2. means per label over the inputs where every listed label has a valid SVG, with the
     token sum and the EOS and valid-XML counts over all listed inputs;
  3. the noise estimate: the RMS of the per-input differences between every pair of the
     --noise labels (runs that are equally valid renderings of one arithmetic, e.g. the
     card's BF16 run, another attention backend and 0.1.0), and the standard error of a
     difference of two n-input means that implies (RMS / sqrt(n));
  4. paired differences against --base (default: the first label): per label, the mean
     over the inputs valid in both, +- the standard error of the per-input differences.
Labels absent from scores.json are dropped silently, as are noise labels.
"""
import argparse
import itertools
import json
import math

import numpy as np

MET = [("in_psnr", "raster", "vs_input", "psnr_db"), ("in_ssim", "raster", "vs_input", "ssim_gray"),
       ("pub_psnr", "raster", "vs_published", "psnr_db"), ("pub_ssim", "raster", "vs_published", "ssim_gray")]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scores")
    ap.add_argument("--ids", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--noise", default="")
    ap.add_argument("--base", default=None)
    a = ap.parse_args(argv)
    with open(a.scores) as f:
        S = json.load(f)
    ids = a.ids.split(",")
    labels = [label for label in a.labels.split(",") if label in S]
    noise = [label for label in a.noise.split(",") if label in S]
    base = a.base or (labels[0] if labels else None)

    def get(label, i, m):
        r = S.get(label, {}).get(i)
        if not r or r.get("missing"):
            return None
        _, k, sub, f = m
        return r.get(k, {}).get(sub, {}).get(f)

    def cell(label, i):
        r = S.get(label, {}).get(i)
        if not r or r.get("missing"):
            return "not run"
        t = f"{r['tokens']}{'' if r['eos'] else ' noEOS'}{'' if r['xml_valid'] else ' badXML'}"
        v = [get(label, i, m) for m in MET]
        if v[0] is None:
            return t
        return f"{t} / {v[0]:.2f} {v[1]:.3f} / {v[2]:.2f} {v[3]:.3f}"

    print("| input | published vs input | " + " | ".join(labels) + " |")
    print("|---|---|" + "---|" * len(labels))
    for i in ids:
        pr = next((S[label][i] for label in labels if i in S[label] and not S[label][i].get("missing")), None)
        pv = pr["published_vs_input"] if pr else None
        print(f"| {i} | " + (f"{pv['psnr_db']:.2f} {pv['ssim_gray']:.3f}" if pv else "") + " | "
              + " | ".join(cell(label, i) for label in labels) + " |")
    print()
    print("Cell: tokens [noEOS] [badXML] / PSNR dB, SSIM vs input / PSNR dB, SSIM vs published render.")
    print()
    valid = [i for i in ids if all(get(label, i, MET[0]) is not None for label in labels)]
    print(f"Means over the {len(valid)} inputs where every listed variant has a valid SVG: {', '.join(valid)}")
    print()
    print("| variant | in PSNR | in SSIM | pub PSNR | pub SSIM | tokens (sum) | EOS | valid XML |")
    print("|---|---|---|---|---|---|---|---|")
    for label in labels:
        vals = [np.mean([get(label, i, m) for i in valid]) for m in MET] if valid else [float("nan")] * 4
        rs = [S[label][i] for i in ids if i in S[label] and not S[label][i].get("missing")]
        print(f"| {label} | {vals[0]:.3f} | {vals[1]:.4f} | {vals[2]:.3f} | {vals[3]:.4f} | "
              f"{sum(r['tokens'] or 0 for r in rs)} | {sum(r['eos'] for r in rs)}/{len(rs)} | "
              f"{sum(r['xml_valid'] for r in rs)}/{len(rs)} |")
    print()
    if len(noise) >= 2 and valid:
        print(f"Noise group (equally valid BF16 runs): {', '.join(noise)}")
        for m in MET:
            diffs = []
            for x, y in itertools.combinations(noise, 2):
                for i in valid:
                    vx, vy = get(x, i, m), get(y, i, m)
                    if vx is not None and vy is not None:
                        diffs.append(vx - vy)
            sd = float(np.sqrt(np.mean(np.square(diffs)))) if diffs else float("nan")
            n = len(valid)
            print(f"- {m[0]}: RMS per-input difference between noise-group runs {sd:.4f}; "
                  f"standard error of a difference of two {n}-input means ~ {sd / math.sqrt(n):.4f}")
    print()
    if base in S:
        print(f"Paired differences against {base} (mean over inputs valid in both, +- standard error from the "
              "per-input differences):")
        print()
        print("| variant | n | in PSNR diff | in SSIM diff | pub PSNR diff | pub SSIM diff |")
        print("|---|---|---|---|---|---|")
        for label in labels:
            if label == base:
                continue
            cells = []
            both = [i for i in ids if get(label, i, MET[0]) is not None and get(base, i, MET[0]) is not None]
            for m in MET:
                d = np.array([get(label, i, m) - get(base, i, m) for i in both])
                se = d.std(ddof=1) / math.sqrt(len(d)) if len(d) > 1 else float("nan")
                cells.append(f"{d.mean():+.3f} +- {se:.3f}" if len(d) else "")
            print(f"| {label} | {len(both)} | " + " | ".join(cells) + " |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
