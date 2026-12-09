#!/usr/bin/env python3
"""Gate G4 (end to end, teacher-forced) over unlimited_svg_runner_probe runs.

  token_parity.py --runs DIR --reference DIR --floor docs/artifacts/vision-floor.json
                  [--cases ID,ID,...] [--decoder-only CASE=DIR] [--earlier LABEL=DIR ...] [--out FILE]

--runs holds one probe output directory per case (<id>/teacher_forced.json, written by
`unlimited_svg_runner_probe --teacher-forced`); --reference holds the reference runs
(<id>/token_ids.json). For each case the agreement is recomputed from the probe's
predicted_ids and the reference ids (position i agrees when our argmax, fed the reference
prefix, equals reference id i) and must equal what the probe recorded.

Gate G4 as restated by plan 12 A3:
  - the mean agreement over the cases is >= 94.0 %;
  - each case is no more than 2.0 points below the reference's own agreement on that case
    with its vision attention on PyTorch's MATH backend (vision-floor.json, teacher_forced,
    measured by tools/reference/reference_teacher_forced.py);
  - the step-0 argmax is 127993 in every case.
(The original G4, >= 94.0 % in every case, failed on charts-19b91e6d; the reference itself
reaches 89.56 % there when only its attention kernel changes. docs/QUALITY.md records it.)

--cases defaults to the cases of vision-floor.json. --decoder-only adds the decoder-only
teacher-forced run of T7 (reference embeddings injected) with gate G3's >= 99.0 %.
--earlier records, for information only, the agreement of an earlier set of runs.

Exit status: 0 pass, 1 fail, 2 usage.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

G4_MEAN = 0.94
G4_BELOW_REFERENCE_MATH = 0.02
G4_FIRST_TOKEN = 127993
G3_TEACHER = 0.99


class Failure(Exception):
    """A run that cannot be evaluated."""


def reference_ids(path: Path) -> list[int]:
    value = json.loads(path.read_text())
    ids = value["ids"] if isinstance(value, dict) else value
    return [int(token) for token in ids]


def agreement(run: Path, reference: Path) -> dict[str, Any]:
    """Recompute a teacher-forced run's agreement and check it against the probe's record."""
    forced_path = run / "teacher_forced.json"
    if not forced_path.is_file():
        raise Failure(f"{forced_path} is missing")
    forced = json.loads(forced_path.read_text())
    expected = reference_ids(reference / "token_ids.json")
    predicted = [int(token) for token in forced["predicted_ids"]]
    if len(predicted) < len(expected):
        raise Failure(f"{forced_path}: {len(predicted)} predictions for {len(expected)} reference ids")
    agree = sum(1 for ours, theirs in zip(predicted, expected) if ours == theirs)
    first = next((i for i, (ours, theirs) in enumerate(zip(predicted, expected)) if ours != theirs), None)
    row = {"agree": agree, "positions": len(expected), "agreement": agree / len(expected),
           "first_disagreement": first, "first_token": predicted[0] if predicted else None}
    recorded = {key: forced.get(key) for key in ("agree", "positions", "first_disagreement", "first_token")}
    mismatch = {key: [recorded[key], row[key]] for key in recorded if recorded[key] != row[key]}
    if mismatch:
        raise Failure(f"{forced_path}: recorded values differ from the recomputed ones {mismatch}")
    return row


def floor_cases(floor: dict[str, Any]) -> dict[str, dict[str, Any]]:
    cases = floor["teacher_forced"]["cases"]
    result = {}
    for case, entry in cases.items():
        math_run = entry["reference_math"]
        result[case] = {"agree": int(math_run["agree"]), "positions": int(math_run["positions"]),
                        "agreement": int(math_run["agree"]) / int(math_run["positions"])}
    return result


def labelled(text: str) -> tuple[str, Path]:
    label, separator, directory = text.partition("=")
    if not separator or not label or not directory:
        raise argparse.ArgumentTypeError("expected NAME=DIR")
    return label, Path(directory)


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--runs", required=True, type=Path, help="probe runs, one directory per case")
    parser.add_argument("--reference", required=True, type=Path, help="reference runs, one directory per case")
    parser.add_argument("--floor", required=True, type=Path, help="docs/artifacts/vision-floor.json")
    parser.add_argument("--cases", help="comma-separated case ids (default: the floor's cases)")
    parser.add_argument("--decoder-only", type=labelled,
                        help="CASE=DIR: T7's teacher-forced run with the reference embeddings injected")
    parser.add_argument("--earlier", type=labelled, action="append", default=[],
                        help="LABEL=DIR: agreement of earlier runs, for information")
    parser.add_argument("--tested", help="what the runs are (build, commit, logs), recorded as given")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)

    floor = json.loads(args.floor.read_text())
    reference_math = floor_cases(floor)
    cases = args.cases.split(",") if args.cases else list(reference_math)
    missing = [case for case in cases if case not in reference_math]
    if missing:
        parser.error(f"no reference MATH agreement in {args.floor} for {', '.join(missing)}")

    report: dict[str, Any] = {
        "schema": "unlimited_svg.token-parity.v2",
        "gate": "G4 as restated by plan 12 A3",
        "generated": datetime.now(timezone.utc).date().isoformat(),
        "tested": args.tested,
        "runs": str(args.runs), "reference": str(args.reference), "floor": str(args.floor),
        "requirement": {"mean_at_least": G4_MEAN,
                        "each_case_at_least_reference_math_minus": G4_BELOW_REFERENCE_MATH,
                        "first_token": G4_FIRST_TOKEN},
        "original_gate": {"requirement": "agreement >= 0.94 in every case and first token 127993",
                          "replaced_by": "plan 12 A3 (2026-12-09)"},
        "cases": {},
    }
    failures = []
    for case in cases:
        row = agreement(args.runs / case, args.reference / case)
        floor_row = reference_math[case]
        row["reference_math"] = floor_row
        row["minus_reference_math_points"] = round(100 * (row["agreement"] - floor_row["agreement"]), 4)
        row["case_ok"] = row["agreement"] >= floor_row["agreement"] - G4_BELOW_REFERENCE_MATH
        row["first_token_ok"] = row["first_token"] == G4_FIRST_TOKEN
        row["original_gate_ok"] = row["agreement"] >= G4_MEAN and row["first_token_ok"]
        for label, directory in args.earlier:
            row.setdefault("earlier", {})[label] = agreement(directory / case, args.reference / case)["agreement"]
        report["cases"][case] = row
        if not row["case_ok"]:
            failures.append(f"{case}: {row['agreement']:.4f} < reference MATH {floor_row['agreement']:.4f} - "
                            f"{G4_BELOW_REFERENCE_MATH}")
        if not row["first_token_ok"]:
            failures.append(f"{case}: first token {row['first_token']}")
        print(f"{case:<24} {row['agree']:>5}/{row['positions']:<5} {row['agreement']:.4f}  "
              f"reference MATH {floor_row['agreement']:.4f}  {row['minus_reference_math_points']:+.2f} points  "
              f"first {row['first_disagreement']}  token0 {row['first_token']}")
    mean = sum(report["cases"][case]["agreement"] for case in cases) / len(cases)
    reference_mean = sum(reference_math[case]["agreement"] for case in cases) / len(cases)
    report["mean_agreement"] = mean
    report["mean_reference_math"] = reference_mean
    report["worst_minus_reference_math_points"] = min(row["minus_reference_math_points"]
                                                      for row in report["cases"].values())
    if mean < G4_MEAN:
        failures.append(f"mean {mean:.4f} < {G4_MEAN}")
    report["original_gate"]["result"] = (
        "pass" if all(row["original_gate_ok"] for row in report["cases"].values()) else "fail")
    report["result"] = "pass" if not failures else "fail"
    report["failures"] = failures
    print(f"mean {mean:.4f} (reference MATH {reference_mean:.4f}); worst "
          f"{report['worst_minus_reference_math_points']:+.2f} points against the reference MATH")
    print(f"original gate (>= 0.94 per case): {report['original_gate']['result']}")

    if args.decoder_only:
        case, run = args.decoder_only
        row = agreement(run, args.reference / case)
        row["gate"] = f"G3 teacher-forced >= {G3_TEACHER}"
        row["result"] = "pass" if row["agreement"] >= G3_TEACHER else "fail"
        report["decoder_only"] = {"case": case, "run": str(run), **row}
        print(f"decoder only {row['agree']}/{row['positions']} {row['agreement']:.4f}: {row['result']}")
        if row["result"] != "pass":
            failures.append("decoder-only teacher-forced agreement")
            report["result"] = "fail"

    print(f"G4: {report['result']}" + ("" if not failures else " (" + "; ".join(failures) + ")"))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=1) + "\n")
    return 0 if report["result"] == "pass" else 1


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except (OSError, ValueError, KeyError, Failure) as error:
        print(f"token_parity: {error}", file=sys.stderr)
        sys.exit(1)
