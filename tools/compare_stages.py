#!/usr/bin/env python3
"""Compare an unlimited_svg_runner_probe stage dump with reference tensors.

Adapted from mecattaf/hy-memory-gufo-extension's tools/compare_forward.py by
its author; MIT in this repository. Every metric uses float64 arithmetic on the recorded values.

Modes (plan 3.10, T5 and T6; gate G2 as restated by plan 12 A3):

  vision   gate G2: pixels exact after the 256-entry table; the SAM and CLIP
           position tables exact when the extended capture provides them;
           sam_out relative L2 <= 2e-2; clip_out, projected and image_rows
           each with a median per-row relative error <= 2e-2 and a relative
           L2 <= 7e-2. With --floor (docs/artifacts/vision-floor.json) the
           reference's own MATH-attention figures are reported beside ours;
           they do not change the verdict. (The original G2, relative L2
           <= 2e-2 per stage and hard at 5e-2, failed on clip_out, projected
           and image_rows; docs/QUALITY.md records it.)
           With --gate v (plan 10 section 4, the fp32 vision mode against the
           FP32 PyTorch tower): pixels exact; sam_out, clip_out, projected and
           image_rows each with relative L2 <= 1e-3 and median per-row
           relative error <= 1e-3 (target 1e-5, reported); the position
           tables are reported (FP32 sums), not gated.
  decoder  gate G3 for a run with the reference embeddings injected:
           input_embeds exact, every layer.N.out relative L2 <= 1e-3, router
           ids identical in >= 99.9 % of entries, argmax of logits steps 0..7
           equal to the first reference ids, and teacher-forced agreement
           >= 99.0 % when the run wrote teacher_forced.json.
  decoder-fp32
           gate D of plan 10 for an --svg-precision fp32 run with the FP32
           PyTorch reference's embeddings injected: input_embeds exact, every
           decoder stage the run dumped (attention and MLP outputs, layer
           outputs, final norm, logits) within 1e-4 relative L2, router ids
           identical, argmax of logits steps 0..7 equal to the reference ids,
           teacher-forced agreement >= 99.9 % (teacher_forced.json beside the
           stages), and with --free RUN the free run's ids identical to the
           reference or first differing where our two logits are within 1e-4
           (the margin is read from teacher_forced.json at that step, whose
           context is the same; reported).
  all      every stage reported, vision gates only (decoder stages of an image
           run follow our own embeddings, so G3 does not apply to them).
  self     two reference-format run directories (token_ids.json and
           tensors/*.npy): ids and every common tensor must be bit-identical.

--ours is the probe's stages directory (index.json plus <name>.bin), or a run
directory in mode self. --reference may be given twice: names missing from the
first directory are taken from the second.

The per-row relative error of a stage is ||row error|| / ||reference row||
per token; its median is the lower of the two middle values for an even count
(torch.median's rule, so it compares with tools/reference/reference_math_tower.py).

Exit status: 0 pass, 1 fail, 2 usage. --report-only always exits 0.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np

EXIT_PASS, EXIT_FAIL, EXIT_USAGE = 0, 1, 2

# Gate G2 (plan 12 A3): sam_out by relative L2; the later stages, where a few
# tokens that bifurcate under any change of attention arithmetic carry most of
# the relative L2, by median per-row error and a relative L2 bound.
G2_SAM_L2 = 2e-2
G2_ROW_MEDIAN = 2e-2
G2_L2 = 7e-2
G2_SAM = "sam_out"
G2_LATER = ("clip_out", "projected", "image_rows")
# Gate V (plan 10 section 4): fp32 vision against the FP32 PyTorch tower.
V_BOUND = 1e-3
V_TARGET = 1e-5
G3_LAYER = 1e-3
G3_ROUTER = 0.999
G3_STEPS = 8
G3_TEACHER = 0.99
# Gate D (plan 10 section 4): --svg-precision fp32 against the FP32 PyTorch run.
D_STAGE = 1e-4
D_TEACHER = 0.999
D_MARGIN = 1e-4
DECODER_STAGE = re.compile(r"(input_embeds|final_norm|logits(_step\d+)?|layer\.\d+\.(attn_out|mlp_out|out))")
VISION_GATED = (G2_SAM,) + G2_LATER
TOP_ROWS = 0.01  # share of rows whose part of the squared error is reported
IMAGE_ROWS = (1, 1058)  # rows of input_embeds holding the image
CHUNK = 1 << 22

STORAGE = {"bf16": np.uint16, "float32": np.float32, "uint32": np.uint32, "uint8": np.uint8}
LAYER_OUT = re.compile(r"layer\.(\d+)\.out")
ROUTER = re.compile(r"layer\.(\d+)\.router\.(experts|weights)")
REFERENCE_LAYER = re.compile(r"layer_(\d+)_out")
REFERENCE_ROUTER = re.compile(r"layer_(\d+)_router_topk_idx")


class Failure(Exception):
    """A stage that cannot be compared (missing file, layout, size)."""


# ---------------------------------------------------------------- bf16 helpers


def bf16_bits(values: np.ndarray) -> np.ndarray:
    """float32 -> bf16 bits, round to nearest even; NaN stays a quiet NaN."""
    values = np.ascontiguousarray(values, dtype=np.float32)
    bits = values.view(np.uint32)
    rounded = bits + np.uint32(0x7FFF) + ((bits >> np.uint32(16)) & np.uint32(1))
    result = (rounded >> np.uint32(16)).astype(np.uint16)
    nan = np.isnan(values)
    if nan.any():
        result[nan] = ((bits[nan] >> np.uint32(16)) | np.uint32(0x40)).astype(np.uint16)
    return result


def bf16_values(bits: np.ndarray) -> np.ndarray:
    return (bits.astype(np.uint32) << np.uint32(16)).view(np.float32)


def ordered(bits: np.ndarray) -> np.ndarray:
    """bf16 bits on a line where adjacent representable values differ by 1."""
    value = bits.astype(np.int32)
    return np.where(value & 0x8000, -(value & 0x7FFF), value)


def pixel_table() -> np.ndarray:
    """ToTensor then Normalize(0.5, 0.5) in float32, then .to(bfloat16)."""
    levels = np.arange(256, dtype=np.float32)
    scaled = (levels / np.float32(255)).astype(np.float32)
    normalized = ((scaled - np.float32(0.5)).astype(np.float32) / np.float32(0.5)).astype(np.float32)
    return bf16_bits(normalized)


# ---------------------------------------------------------------- inputs


class Ours:
    def __init__(self, directory: Path):
        self.directory = directory
        index = json.loads((directory / "index.json").read_text())
        self.entries = {entry["name"]: entry for entry in index["stages"]}

    def names(self) -> list[str]:
        return list(self.entries)

    def has(self, name: str) -> bool:
        return name in self.entries

    def load(self, name: str) -> tuple[np.ndarray, str]:
        entry = self.entries.get(name)
        if entry is None:
            raise Failure(f"our dump has no stage {name}")
        dtype = entry["dtype"]
        if dtype not in STORAGE:
            raise Failure(f"{name}: unknown dtype {dtype}")
        rows, width = int(entry["rows"]), int(entry["width"])
        path = self.directory / entry["file"]
        if path.name != entry["file"] or not path.is_file():
            raise Failure(f"{name}: missing file {entry['file']}")
        data = np.fromfile(path, dtype=np.dtype(STORAGE[dtype]).newbyteorder("<"))
        if data.size != rows * width:
            raise Failure(f"{name}: {data.size} elements, index says {rows} x {width}")
        return data.reshape(rows, width), dtype


class References:
    def __init__(self, directories: list[Path]):
        self.directories = directories

    def path(self, name: str) -> Path | None:
        for directory in self.directories:
            candidate = directory / f"{name}.npy"
            if candidate.is_file():
                return candidate
        return None

    def load(self, name: str) -> np.ndarray:
        path = self.path(name)
        if path is None:
            raise Failure(f"no reference {name}.npy")
        return np.load(path, allow_pickle=False)

    def names(self, pattern: re.Pattern[str]) -> list[int]:
        found = set()
        for directory in self.directories:
            for path in directory.glob("*.npy"):
                match = pattern.fullmatch(path.stem)
                if match:
                    found.add(int(match.group(1)))
        return sorted(found)

    def token_ids(self) -> list[int] | None:
        for directory in self.directories:
            for candidate in (directory / "token_ids.json", directory.parent / "token_ids.json"):
                if candidate.is_file():
                    value = json.loads(candidate.read_text())
                    ids = value["ids"] if isinstance(value, dict) else value
                    return [int(token) for token in ids]
        return None


def as_rows(array: np.ndarray, width: int, name: str) -> np.ndarray:
    """A reference tensor as [tokens][width]; NCHW maps are moved to NHWC."""
    if array.ndim == 4 and array.shape[1] == width and array.shape[3] != width:
        array = array.transpose(0, 2, 3, 1)
    if array.ndim == 0 or array.shape[-1] != width:
        raise Failure(f"{name}: reference shape {list(array.shape)} has no width {width}")
    return np.ascontiguousarray(array.reshape(-1, width))


# ---------------------------------------------------------------- metrics


def finite(value: float) -> float | None:
    return value if math.isfinite(value) else None


def metrics(ours: np.ndarray, reference: np.ndarray, ours_bits: np.ndarray | None = None,
            reference_bits: np.ndarray | None = None) -> dict[str, Any]:
    """Exact count, max abs, relative L2, cosine, >1 ulp count, first mismatch."""
    if ours.shape != reference.shape:
        raise Failure(f"shape {list(ours.shape)} vs reference {list(reference.shape)}")
    width = ours.shape[-1] if ours.ndim else 1
    flat_ours, flat_reference = ours.reshape(-1), reference.reshape(-1)
    count = flat_ours.size
    exact = 0
    first = None
    max_abs = 0.0
    sums = {"dd": 0.0, "rr": 0.0, "oo": 0.0, "or": 0.0}
    nonfinite_ours = nonfinite_reference = 0
    over_ulp, worst_ulp = 0, 0
    for start in range(0, count, CHUNK):
        a = flat_ours[start:start + CHUNK].astype(np.float64)
        b = flat_reference[start:start + CHUNK].astype(np.float64)
        same = (a == b) | (np.isnan(a) & np.isnan(b))
        exact += int(same.sum())
        if first is None and not same.all():
            first = start + int(np.argmin(same))
        nonfinite_ours += int((~np.isfinite(a)).sum())
        nonfinite_reference += int((~np.isfinite(b)).sum())
        difference = a - b
        if difference.size:
            max_abs = max(max_abs, float(np.max(np.abs(difference))))
        sums["dd"] += float(np.dot(difference, difference))
        sums["rr"] += float(np.dot(b, b))
        sums["oo"] += float(np.dot(a, a))
        sums["or"] += float(np.dot(a, b))
        if ours_bits is not None and reference_bits is not None:
            ulp = np.abs(ordered(ours_bits.reshape(-1)[start:start + CHUNK]) -
                         ordered(reference_bits.reshape(-1)[start:start + CHUNK]))
            over_ulp += int((ulp > 1).sum())
            if ulp.size:
                worst_ulp = max(worst_ulp, int(ulp.max()))
    reference_norm, difference_norm = math.sqrt(sums["rr"]), math.sqrt(sums["dd"])
    if reference_norm > 0:
        relative = difference_norm / reference_norm
    else:
        relative = 0.0 if difference_norm == 0 else math.inf
    denominator = math.sqrt(sums["oo"]) * reference_norm
    cosine = sums["or"] / denominator if denominator > 0 else (1.0 if sums["oo"] == sums["rr"] == 0 else 0.0)
    result: dict[str, Any] = {
        "shape": list(ours.shape),
        "elements": count,
        "exact_equal": exact,
        "exact_fraction": exact / count if count else 1.0,
        "max_abs": finite(max_abs),
        "relative_l2": finite(relative),
        "cosine": finite(cosine),
        "nonfinite_ours": nonfinite_ours,
        "nonfinite_reference": nonfinite_reference,
        "first_mismatch": None,
    }
    if nonfinite_ours or nonfinite_reference:
        result["max_abs"] = result["relative_l2"] = result["cosine"] = None
    if ours_bits is not None:
        result["over_1_ulp"] = over_ulp
        result["max_ulp"] = worst_ulp
    if first is not None:
        result["first_mismatch"] = {
            "row": first // width, "column": first % width,
            "ours": finite(float(flat_ours[first])),
            "reference": finite(float(flat_reference[first])),
        }
    return result


def bf16_metrics(ours_bits: np.ndarray, reference: np.ndarray) -> dict[str, Any]:
    reference_bits = bf16_bits(reference)
    return metrics(bf16_values(ours_bits), reference.astype(np.float32), ours_bits, reference_bits)


def row_metrics(ours: np.ndarray, reference: np.ndarray) -> dict[str, Any]:
    """Per-row (per-token) relative error: median, maximum, worst rows, top-1 % share."""
    if ours.ndim != 2 or ours.shape != reference.shape or ours.shape[0] == 0:
        raise Failure(f"row metrics need equal 2-D shapes, got {list(ours.shape)} and {list(reference.shape)}")
    rows = ours.shape[0]
    error_squares = np.empty(rows, dtype=np.float64)
    reference_squares = np.empty(rows, dtype=np.float64)
    step = max(1, CHUNK // ours.shape[1])
    for start in range(0, rows, step):
        a = ours[start:start + step].astype(np.float64)
        b = reference[start:start + step].astype(np.float64)
        error_squares[start:start + step] = np.einsum("ij,ij->i", a - b, a - b)
        reference_squares[start:start + step] = np.einsum("ij,ij->i", b, b)
    if not (np.isfinite(error_squares).all() and np.isfinite(reference_squares).all()):
        return {"rows": rows, "median_row_relative": None, "max_row_relative": None,
                "worst_rows": [], "top_rows_error_share": None}
    relative = np.sqrt(error_squares) / np.maximum(np.sqrt(reference_squares), 1e-30)
    ranked = np.argsort(-relative, kind="stable")
    by_error = np.sort(error_squares)[::-1]
    top = max(1, int(math.ceil(rows * TOP_ROWS)))
    total = float(error_squares.sum())
    return {
        "rows": rows,
        "median_row_relative": float(np.sort(relative)[(rows - 1) // 2]),
        "max_row_relative": float(relative.max()),
        "worst_rows": [[int(row), float(relative[row])] for row in ranked[:4]],
        "top_rows": top,
        "top_rows_error_share": float(by_error[:top].sum() / total) if total > 0 else 0.0,
    }


def router_ids(ours: np.ndarray, reference: np.ndarray) -> dict[str, Any]:
    """top-k ids compared as per-row sets (upstream uses topk(sorted=False))."""
    if ours.shape != reference.shape:
        raise Failure(f"shape {list(ours.shape)} vs reference {list(reference.shape)}")
    mine = np.sort(ours.astype(np.int64), axis=1)
    theirs = np.sort(reference.astype(np.int64), axis=1)
    member = (mine[:, :, None] == theirs[:, None, :]).any(axis=2)
    rows_identical = (mine == theirs).all(axis=1)
    entries = int(mine.size)
    first = None if rows_identical.all() else int(np.argmin(rows_identical))
    return {
        "shape": list(ours.shape),
        "elements": entries,
        "exact_equal": int((mine == theirs).sum()),
        "exact_fraction": int((mine == theirs).sum()) / entries if entries else 1.0,
        "ids_matched": int(member.sum()),
        "id_fraction": int(member.sum()) / entries if entries else 1.0,
        "rows_identical": int(rows_identical.sum()),
        "first_mismatch": None if first is None else {
            "row": first, "ours": mine[first].tolist(), "reference": theirs[first].tolist()},
    }


def sort_by_ids(weights: np.ndarray, ids: np.ndarray) -> np.ndarray:
    order = np.argsort(ids.astype(np.int64), axis=1, kind="stable")
    return np.take_along_axis(weights, order, axis=1)


def argmax(values: np.ndarray) -> int:
    row = np.where(np.isfinite(values), values, -np.inf).reshape(-1)
    return -1 if not np.isfinite(row).any() else int(np.argmax(row))


# ---------------------------------------------------------------- stages


def reference_name(name: str) -> tuple[str, str]:
    """Our stage name -> (reference file stem, layout rule)."""
    if name == "pixels":
        return "pixel_values_global", "pixels"
    if name == "image_rows":
        return "input_embeds", "image_rows"
    if name == "final_norm":
        return "final_norm_out", "tail"
    if name == "logits":
        return "logits_step0", "rows"
    match = LAYER_OUT.fullmatch(name)
    if match:
        return f"layer_{int(match.group(1)):02d}_out", "rows"
    match = ROUTER.fullmatch(name)
    if match:
        suffix = "idx" if match.group(2) == "experts" else "weight"
        return f"layer_{int(match.group(1)):02d}_router_topk_{suffix}", match.group(2)
    return name, "rows"


def compare_stage(name: str, ours: Ours, references: References) -> dict[str, Any]:
    stem, rule = reference_name(name)
    record: dict[str, Any] = {"name": name, "reference": stem}
    try:
        values, dtype = ours.load(name)
        record["dtype"] = dtype
        if references.path(stem) is None:
            record["status"] = "no_reference"
            record["missing"] = [f"reference {stem}.npy"]
            return record
        reference = references.load(stem)
        record["reference_shape"] = list(reference.shape)
        rows, width = values.shape
        if rule == "pixels":
            if dtype != "uint8":
                raise Failure("pixels must be uint8")
            record.update(bf16_metrics(pixel_table()[values], as_rows(reference, width, stem)))
        elif rule == "experts":
            record.update(router_ids(values, as_rows(reference, width, stem)))
        elif rule == "weights":
            table = as_rows(reference, width, stem)
            ids_name = name.replace(".weights", ".experts")
            reference_ids = references.path(stem.replace("_weight", "_idx"))
            if ours.has(ids_name) and reference_ids is not None:
                ours_ids, _ = ours.load(ids_name)
                theirs_ids = as_rows(references.load(stem.replace("_weight", "_idx")), width, stem)
                if ours_ids.shape == values.shape and theirs_ids.shape == table.shape:
                    values = sort_by_ids(values, ours_ids)
                    table = sort_by_ids(table, theirs_ids)
                    record["note"] = "weights ordered by expert id on both sides"
            record.update(metrics(values.astype(np.float32), table.astype(np.float32)))
        else:
            table = as_rows(reference, width, stem)
            if rule == "image_rows":
                table = table[IMAGE_ROWS[0]:IMAGE_ROWS[1]]
            elif rule == "tail" and rows < table.shape[0]:
                table = table[-rows:]
                record["note"] = f"aligned on the reference's last {rows} rows"
            if dtype == "bf16":
                record.update(bf16_metrics(values, table))
            elif dtype == "float32":
                record.update(metrics(values, table.astype(np.float32)))
            else:
                record.update(metrics(values.astype(np.float64), table.astype(np.float64)))
            if name in VISION_GATED:
                widened = bf16_values(values) if dtype == "bf16" else values.astype(np.float64)
                record.update(row_metrics(widened, table.astype(np.float32)))
        record["status"] = "compared"
    except Failure as error:
        record["status"] = "error"
        record["error"] = str(error)
    return record


def position_check(name: str, ours: Ours, references: References, base: str, total: str,
                   table_name: str, skip_rows: int) -> dict[str, Any]:
    """Our total stage vs bf16(our base stage + the reference's resized table)."""
    record: dict[str, Any] = {"name": name, "reference": table_name,
                              "rule": f"{total} == bf16({base} + {table_name})"}
    missing = [stage for stage in (base, total) if not ours.has(stage)]
    if references.path(table_name) is None:
        missing.append(f"reference {table_name}")
    if missing:
        record["status"] = "not_evaluated"
        record["missing"] = missing
        return record
    try:
        base_bits, base_dtype = ours.load(base)
        total_bits, total_dtype = ours.load(total)
        if base_dtype == total_dtype == "float32":
            # fp32 mode: total == float32(base + table), no rounding to bf16.
            record["rule"] = f"{total} == float32({base} + {table_name})"
            width = total_bits.shape[1]
            table = as_rows(references.load(table_name), width, table_name)[skip_rows:]
            total_bits = total_bits[total_bits.shape[0] - table.shape[0]:] if skip_rows else total_bits
            if base_bits.shape != table.shape or total_bits.shape != table.shape:
                raise Failure(f"shapes {list(base_bits.shape)}, {list(total_bits.shape)}, "
                              f"table {list(table.shape)}")
            expected = (base_bits.astype(np.float32) + table.astype(np.float32)).astype(np.float32)
            record.update(metrics(total_bits, expected))
            record["status"] = "compared"
            return record
        if base_dtype != "bf16" or total_dtype != "bf16":
            raise Failure("position checks need bf16 stages")
        width = total_bits.shape[1]
        table = as_rows(references.load(table_name), width, table_name)[skip_rows:]
        total_bits = total_bits[total_bits.shape[0] - table.shape[0]:] if skip_rows else total_bits
        if base_bits.shape != table.shape or total_bits.shape != table.shape:
            raise Failure(f"shapes {list(base_bits.shape)}, {list(total_bits.shape)}, "
                          f"table {list(table.shape)}")
        expected = bf16_bits(bf16_values(base_bits) + table.astype(np.float32))
        record.update(metrics(bf16_values(total_bits), bf16_values(expected), total_bits, expected))
        record["status"] = "compared"
    except Failure as error:
        record["status"] = "error"
        record["error"] = str(error)
    return record


# ---------------------------------------------------------------- gates


def gate(name: str, status: str, requirement: str, value: Any = None) -> dict[str, Any]:
    return {"gate": name, "status": status, "requirement": requirement, "value": value}


def by_name(records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {record["name"]: record for record in records}


def exact_gate(stages: dict[str, dict[str, Any]], name: str) -> dict[str, Any]:
    record = stages.get(name)
    if not record or record.get("status") != "compared":
        return gate(f"{name} exact", "fail", "bit-identical", (record or {}).get("error", "missing"))
    same = record["exact_equal"] == record["elements"]
    return gate(f"{name} exact", "pass" if same else "fail", "bit-identical",
                f"{record['exact_equal']}/{record['elements']}")


def reference_math(floor: dict[str, Any] | None, name: str) -> dict[str, Any] | None:
    """The reference's own MATH-attention figures for a stage, from vision-floor.json."""
    if floor is None:
        return None
    figures = floor["stages"]["reference_math"].get(name)
    if not isinstance(figures, dict):
        return None
    return {"relative_l2": figures.get("relative_l2"), "median_row_relative": figures.get("median_row_relative")}


def vision_gates(stages: dict[str, dict[str, Any]], derived: list[dict[str, Any]],
                 floor: dict[str, Any] | None) -> list[dict[str, Any]]:
    gates = [exact_gate(stages, "pixels")]
    for name in VISION_GATED:
        record = stages.get(name)
        compared = bool(record) and record.get("status") == "compared"
        relative = record.get("relative_l2") if compared else None
        median = record.get("median_row_relative") if compared else None
        if name == G2_SAM:
            requirement = f"relative L2 <= {G2_SAM_L2}"
            good = relative is not None and relative <= G2_SAM_L2
        else:
            requirement = f"median row relative error <= {G2_ROW_MEDIAN} and relative L2 <= {G2_L2}"
            good = (relative is not None and median is not None
                    and median <= G2_ROW_MEDIAN and relative <= G2_L2)
        if compared:
            value: Any = {"relative_l2": relative, "median_row_relative": median,
                          "reference_math": reference_math(floor, name)}
        else:
            value = (record or {}).get("error", "missing")
        gates.append(gate(f"G2 {name}", "pass" if good else "fail", requirement, value))
    for record in derived:
        requirement = "bit-identical"
        if record["status"] == "not_evaluated":
            gates.append(gate(record["name"], "not_evaluated", requirement,
                              "missing " + ", ".join(record["missing"])))
            continue
        if record["status"] != "compared":
            gates.append(gate(record["name"], "fail", requirement, record.get("error")))
            continue
        good = record["exact_equal"] == record["elements"]
        gates.append(gate(record["name"], "pass" if good else "fail", requirement,
                          {"max_ulp": record["max_ulp"], "identical": record["exact_fraction"]}))
    return gates


def vision_gates_v(stages: dict[str, dict[str, Any]],
                   derived: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Gate V: the fp32 tower against the FP32 PyTorch tower."""
    gates = [exact_gate(stages, "pixels")]
    for name in VISION_GATED:
        record = stages.get(name)
        compared = bool(record) and record.get("status") == "compared"
        relative = record.get("relative_l2") if compared else None
        median = record.get("median_row_relative") if compared else None
        good = (relative is not None and median is not None
                and relative <= V_BOUND and median <= V_BOUND)
        if compared:
            value: Any = {"relative_l2": relative, "median_row_relative": median,
                          "max_row_relative": record.get("max_row_relative"),
                          "target_1e-5_met": bool(good and relative <= V_TARGET
                                                  and median <= V_TARGET)}
        else:
            value = (record or {}).get("error", "missing")
        gates.append(gate(f"V {name}", "pass" if good else "fail",
                          f"relative L2 <= {V_BOUND} and median row relative error <= {V_BOUND}",
                          value))
    for record in derived:
        if record["status"] != "compared":
            gates.append(gate(record["name"], "reported", "FP32 sum, not gated",
                              record.get("error") or ", ".join(record.get("missing", []))))
            continue
        gates.append(gate(record["name"], "reported", "FP32 sum, not gated",
                          {"identical": record["exact_fraction"], "max_abs": record["max_abs"],
                           "relative_l2": record["relative_l2"]}))
    return gates


def decoder_gates(stages: dict[str, dict[str, Any]], references: References,
                  ours_directory: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    gates = [exact_gate(stages, "input_embeds")]
    layers = references.names(REFERENCE_LAYER) or list(range(12))
    for layer in layers:
        record = stages.get(f"layer.{layer}.out")
        value = record.get("relative_l2") if record and record.get("status") == "compared" else None
        gates.append(gate(f"G3 layer.{layer}.out relative L2",
                          "pass" if value is not None and value <= G3_LAYER else "fail",
                          f"<= {G3_LAYER}", value if value is not None else "missing or non-finite"))
    matched = entries = 0
    missing = []
    for layer in references.names(REFERENCE_ROUTER):
        record = stages.get(f"layer.{layer}.router.experts")
        if not record or record.get("status") != "compared":
            missing.append(layer)
            continue
        matched += record["ids_matched"]
        entries += record["elements"]
    fraction = matched / entries if entries else None
    router_ok = not missing and fraction is not None and fraction >= G3_ROUTER
    gates.append(gate("G3 router ids identical", "pass" if router_ok else "fail",
                      f">= {G3_ROUTER:.1%} of entries",
                      {"fraction": fraction, "missing_layers": missing}))
    ids = references.token_ids()
    steps = min(G3_STEPS, len(ids)) if ids is not None else G3_STEPS
    for step in range(steps):
        name = "logits" if step == 0 else f"logits_step{step}"
        record = stages.get(name)
        expected = ids[step] if ids is not None else record.get("reference_argmax") if record else None
        got = record.get("ours_argmax") if record else None
        ok = got is not None and expected is not None and got == expected
        gates.append(gate(f"G3 argmax step {step}", "pass" if ok else "fail",
                          "reference id" if ids is not None else "reference logits argmax",
                          {"ours": got, "expected": expected}))
    forced = ours_directory.parent / "teacher_forced.json"
    if forced.is_file():
        agreement = json.loads(forced.read_text()).get("agreement")
        ok = agreement is not None and agreement >= G3_TEACHER
        gates.append(gate("G3 teacher-forced agreement", "pass" if ok else "fail",
                          f">= {G3_TEACHER:.1%}", agreement))
    else:
        gates.append(gate("G3 teacher-forced agreement", "not_evaluated", f">= {G3_TEACHER:.1%}",
                          "no teacher_forced.json next to the stages"))
    target_names = [f"layer.{layer}.out" for layer in layers] + ["final_norm", "logits"]
    not_identical = [name for name in target_names
                     if stages.get(name, {}).get("status") != "compared"
                     or stages[name]["exact_equal"] != stages[name]["elements"]]
    target = {"requirement": "layer outputs, final_norm and logits_step0 bit-identical",
              "met": not not_identical, "not_identical": not_identical}
    return gates, target


def decoder_fp32_gates(stages: dict[str, dict[str, Any]], references: References,
                       ours_directory: Path, free: Path | None) -> list[dict[str, Any]]:
    gates = [exact_gate(stages, "input_embeds")]
    for name, record in stages.items():
        if name == "input_embeds" or not DECODER_STAGE.fullmatch(name):
            continue
        compared = record.get("status") == "compared"
        if record.get("status") == "no_reference":
            gates.append(gate(f"D {name} relative L2", "not_evaluated", f"<= {D_STAGE}",
                              "the reference has no such tensor"))
            continue
        value = record.get("relative_l2") if compared else None
        gates.append(gate(f"D {name} relative L2",
                          "pass" if value is not None and value <= D_STAGE else "fail",
                          f"<= {D_STAGE}",
                          value if compared else record.get("error") or record.get("status")))
    layers = references.names(REFERENCE_LAYER) or list(range(12))
    absent = [f"layer.{layer}.out" for layer in layers if f"layer.{layer}.out" not in stages]
    if absent:
        gates.append(gate("D layer outputs present", "fail", "every reference layer", absent))
    identical = rows = 0
    missing = []
    for layer in references.names(REFERENCE_ROUTER):
        record = stages.get(f"layer.{layer}.router.experts")
        if not record or record.get("status") != "compared":
            missing.append(layer)
            continue
        identical += record["rows_identical"]
        rows += record["shape"][0]
    router_ok = not missing and rows > 0 and identical == rows
    gates.append(gate("D router ids identical", "pass" if router_ok else "fail",
                      "every row's top-k set", {"rows_identical": identical, "rows": rows,
                                                "missing_layers": missing}))
    ids = references.token_ids()
    steps = min(G3_STEPS, len(ids)) if ids is not None else G3_STEPS
    for step in range(steps):
        name = "logits" if step == 0 else f"logits_step{step}"
        record = stages.get(name)
        expected = ids[step] if ids is not None else None
        got = record.get("ours_argmax") if record else None
        ok = got is not None and expected is not None and got == expected
        gates.append(gate(f"D argmax step {step}", "pass" if ok else "fail", "reference id",
                          {"ours": got, "expected": expected}))
    forced_path = ours_directory.parent / "teacher_forced.json"
    forced = json.loads(forced_path.read_text()) if forced_path.is_file() else None
    if forced is not None:
        agreement = forced.get("agreement")
        ok = agreement is not None and agreement >= D_TEACHER
        gates.append(gate("D teacher-forced agreement", "pass" if ok else "fail",
                          f">= {D_TEACHER:.1%}", {"agreement": agreement,
                                                  "first_disagreement": forced.get("first_disagreement")}))
    else:
        gates.append(gate("D teacher-forced agreement", "fail", f">= {D_TEACHER:.1%}",
                          "no teacher_forced.json next to the stages"))
    if free is None:
        gates.append(gate("D free run", "not_evaluated", "identical or margin < 1e-4", "no --free"))
        return gates
    mine = json.loads((free / "token_ids.json").read_text())["ids"]
    theirs = ids or []
    first = next((i for i, (a, b) in enumerate(zip(mine, theirs)) if a != b),
                 None if len(mine) == len(theirs) else min(len(mine), len(theirs)))
    value: dict[str, Any] = {"ours": len(mine), "reference": len(theirs), "first_difference": first}
    if first is None:
        ok = True
    else:
        item = None
        if forced is not None:
            item = next((d for d in forced.get("disagreements", []) if d.get("step") == first), None)
        margin = (abs(item["ours_logit"] - item["reference_logit"])
                  if item and item.get("ours_logit") is not None else None)
        value["margin"] = margin
        value["at"] = item
        ok = margin is not None and margin < D_MARGIN
    gates.append(gate("D free run", "pass" if ok else "fail",
                      f"identical, or first difference at a logit margin < {D_MARGIN}", value))
    return gates


def add_argmax(stages: dict[str, dict[str, Any]], ours: Ours, references: References) -> None:
    for name, record in stages.items():
        if not (name == "logits" or name.startswith("logits_step")) or record.get("status") != "compared":
            continue
        values, _ = ours.load(name)
        record["ours_argmax"] = argmax(values)
        record["reference_argmax"] = argmax(references.load(record["reference"]).astype(np.float32))


# ---------------------------------------------------------------- self mode


def run_self(ours: Path, reference: Path) -> tuple[dict[str, Any], bool]:
    report: dict[str, Any] = {"mode": "self", "ours": str(ours), "reference": str(reference)}
    ok = True
    pair = [directory / "token_ids.json" for directory in (ours, reference)]
    if all(path.is_file() for path in pair):
        mine, theirs = (json.loads(path.read_text()) for path in pair)
        first = next((i for i, (a, b) in enumerate(zip(mine["ids"], theirs["ids"])) if a != b),
                     None if len(mine["ids"]) == len(theirs["ids"]) else min(len(mine["ids"]), len(theirs["ids"])))
        same = first is None and mine.get("ends_with_eos") == theirs.get("ends_with_eos")
        report["token_ids"] = {"identical": same, "ours": len(mine["ids"]),
                               "reference": len(theirs["ids"]), "first_difference": first}
        print(f"token_ids: {'identical' if same else 'DIFFER'} ({len(mine['ids'])} vs "
              f"{len(theirs['ids'])} ids, first difference {first})")
        ok &= same
    else:
        report["token_ids"] = {"identical": False, "error": "token_ids.json missing"}
        print("token_ids: missing")
        ok = False
    names = [{path.stem for path in (directory / "tensors").glob("*.npy")} for directory in (ours, reference)]
    common = sorted(names[0] & names[1])
    report["only_ours"], report["only_reference"] = sorted(names[0] - names[1]), sorted(names[1] - names[0])
    tensors = []
    for name in common:
        a = np.load(ours / "tensors" / f"{name}.npy", allow_pickle=False)
        b = np.load(reference / "tensors" / f"{name}.npy", allow_pickle=False)
        same = a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()
        record: dict[str, Any] = {"name": name, "identical": same, "shape": list(a.shape),
                                  "reference_shape": list(b.shape), "dtype": str(a.dtype)}
        if not same and a.shape == b.shape and a.dtype.kind in "fiub" and b.dtype.kind in "fiub":
            record.update(metrics(a.astype(np.float64).reshape(-1, a.shape[-1] if a.ndim else 1),
                                  b.astype(np.float64).reshape(-1, b.shape[-1] if b.ndim else 1)))
        tensors.append(record)
        print(f"{name:<36} {'identical' if same else 'DIFFER'} {list(a.shape)} {a.dtype}")
        ok &= same
    if not common:
        print("no common tensors")
        ok = False
    report["tensors"] = tensors
    report["status"] = "pass" if ok else "fail"
    return report, ok


# ---------------------------------------------------------------- output


def jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(float(value)) else None
    return value


def number(value: Any) -> str:
    return "-" if value is None else f"{value:.3g}"


def summary(record: dict[str, Any]) -> str:
    name = record["name"]
    if record.get("status") != "compared":
        detail = record.get("error") or ", ".join(record.get("missing", [])) or record.get("status")
        return f"{name:<28} {record.get('status')}: {detail}"
    line = (f"{name:<28} {'x'.join(map(str, record['shape'])):<12} "
            f"exact={record['exact_equal']}/{record['elements']}")
    if "id_fraction" in record:
        return line + f" ids={record['id_fraction']:.5f}"
    line += (f" max_abs={number(record['max_abs'])} rel_l2={number(record['relative_l2'])}"
             f" cos={'-' if record['cosine'] is None else format(record['cosine'], '.6f')}")
    if "over_1_ulp" in record:
        line += f" >1ulp={record['over_1_ulp']} max_ulp={record['max_ulp']}"
    if "median_row_relative" in record:
        line += (f" row_median={number(record['median_row_relative'])}"
                 f" row_max={number(record['max_row_relative'])}"
                 f" top{record.get('top_rows', '-')}rows_share={number(record['top_rows_error_share'])}")
    if "ours_argmax" in record:
        line += f" argmax={record['ours_argmax']}/{record['reference_argmax']}"
    return line


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--ours", required=True, type=Path)
    parser.add_argument("--reference", required=True, type=Path, action="append")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--mode", choices=("vision", "decoder", "decoder-fp32", "all", "self"),
                        default="all")
    parser.add_argument("--free", type=Path,
                        help="decoder-fp32: our free run's directory (token_ids.json)")
    parser.add_argument("--floor", type=Path,
                        help="docs/artifacts/vision-floor.json: report the reference's MATH-attention "
                             "figures beside ours (vision and all modes; the verdict does not use them)")
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--gate", choices=("g2", "v"), default="g2",
                        help="vision and all modes: g2 for the bf16 tower against the card's run "
                             "(default), v for the fp32 tower against the FP32 PyTorch tower")
    args = parser.parse_args(argv)
    floor = json.loads(args.floor.read_text()) if args.floor else None

    if args.mode == "self":
        if len(args.reference) != 1:
            parser.error("--mode self takes one --reference run directory")
        report, ok = run_self(args.ours, args.reference[0])
        code = EXIT_PASS if ok else EXIT_FAIL
    else:
        ours = Ours(args.ours)
        references = References(args.reference)
        records = [compare_stage(name, ours, references) for name in ours.names()]
        stages = by_name(records)
        add_argmax(stages, ours, references)
        derived = [
            position_check("SAM position table", ours, references, "sam.patch_embed",
                           "sam.pos_added", "sam.pos_embed_resized", 0),
            position_check("CLIP position table", ours, references, "sam_out",
                           "clip.embeddings", "clip.pos_resized", 1),
        ]
        for record in records + derived:
            print(summary(record))
        report = {"mode": args.mode, "ours": str(args.ours),
                  "references": [str(path) for path in args.reference],
                  "stages": records, "derived": derived}
        if args.mode == "decoder-fp32":
            gates = decoder_fp32_gates(stages, references, args.ours, args.free)
        elif args.mode == "decoder":
            gates, target = decoder_gates(stages, references, args.ours)
            report["target"] = target
            print(f"target bit-identical: {'met' if target['met'] else 'missed'}"
                  + ("" if target["met"] else f" ({', '.join(target['not_identical'])})"))
        elif args.gate == "v":
            gates = vision_gates_v(stages, derived)
            report["gate_set"] = "V"
        else:
            gates = vision_gates(stages, derived, floor)
            if args.floor:
                report["floor"] = str(args.floor)
        report["gates"] = gates
        for item in gates:
            print(f"gate {item['gate']}: {item['status']} ({item['requirement']}; "
                  f"{json.dumps(jsonable(item['value']))})")
        statuses = {item["status"] for item in gates}
        if "fail" in statuses:
            report["status"], code = "fail", EXIT_FAIL
        else:
            report["status"], code = "pass", EXIT_PASS
    print(f"result: {report['status']}")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(jsonable(report), indent=1, allow_nan=False) + "\n")
    return EXIT_PASS if args.report_only else code


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except (OSError, ValueError, KeyError, Failure) as error:
        print(f"compare_stages: {error}", file=sys.stderr)
        sys.exit(EXIT_FAIL)
