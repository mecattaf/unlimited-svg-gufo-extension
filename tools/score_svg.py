#!/usr/bin/env python3
"""Score generated SVG against a reference run (plan section 7, T7 and T9).

  score_svg.py --ref REFDIR --ids CANDIDATE/token_ids.json --out score.json
               [--raw CANDIDATE/raw.txt] [--tokenizer tokenizer.json]

REFDIR is a reference run directory (prepared.png, token_ids.json, meta.json,
output.svg), as written by tools/reference/reference_run.py or the bench's
ref_run.py. The candidate is a run directory in the same layout (the probe's).

Reports, in the bench's score.py layout so the two can be compared:
  candidate / reference: XML validity (xml.etree) and element counts of the
      first <svg ...>...</svg> in the text;
  tokens: lengths, shared prefix, first divergence and the ids there, and the
      decoded text around it when a tokenizer is available;
  raster: MSE, PSNR and SSIM (grayscale) of the rendered SVGs against
      prepared.png, and of the candidate against the reference's render, all
      cropped to meta.json's prepared_content_box (the gray padding is not
      drawn by the model). Rendering uses resvg_py with the metric-compatible
      fonts the bench uses (Arimo, Tinos, Cousine found with fc-match, or
      UNLIMITED_SVG_FONT_FILES=sans:serif:mono); SSIM is skimage's when
      importable, else the bench's numpy equivalent.

Candidate text: --raw, else raw.txt beside the ids file, else the ids decoded
with the detokenizer's Python twin (tools/reference/fixtures_text.py) over
--tokenizer, or over tokenizer.json in the reference meta's model_dir.

Exit status: 0 scored; 3 when resvg_py is not importable ("raster skipped",
every other field still written); 1 on any error, including a render that
fails for an SVG that parses.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree

SKIPPED = 3


def extract_svg(text: str | None) -> str | None:
    match = re.search(r"<svg\b.*?</svg>", text, re.DOTALL) if text is not None else None
    return match.group() if match else None


def xml_stats(svg: str | None) -> dict:
    out = {"svg_found": svg is not None, "xml_valid": False, "xml_error": None, "elements": 0, "by_tag": {}}
    if svg is None:
        return out
    try:
        root = ElementTree.fromstring(svg)
    except ElementTree.ParseError as error:
        out["xml_error"] = repr(error)
        return out
    tags = Counter(element.tag.split("}")[-1] for element in root.iter())
    out.update(xml_valid=True, elements=sum(tags.values()), by_tag=dict(tags.most_common()),
               svg_chars=len(svg), viewBox=root.get("viewBox"), width=root.get("width"),
               height=root.get("height"))
    return out


def load_ids(path: Path) -> tuple[list[int], dict]:
    document = json.loads(path.read_text())
    if isinstance(document, list):
        return document, {}
    return document["ids"], document


def common_prefix(a: list[int], b: list[int]) -> int:
    n, i = min(len(a), len(b)), 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


class Text:
    """Decodes ids with the twin of the C++ detokenizer, lossy like Hugging Face's decode."""

    def __init__(self, tokenizer: Path):
        sys.path.insert(0, str(Path(__file__).resolve().parent / "reference"))
        import fixtures_text
        self.path = tokenizer
        self.table = fixtures_text.pieces(json.loads(tokenizer.read_text(encoding="utf-8")))

    def __call__(self, ids: list[int]) -> str:
        return b"".join(self.table[i] if 0 <= i < len(self.table) else b"" for i in ids).decode("utf-8", "replace")


def fonts() -> dict:
    variable = os.environ.get("UNLIMITED_SVG_FONT_FILES")
    if variable:
        return dict(zip(("sans", "serif", "mono"), variable.split(":")))
    found = {}
    for key, family in (("sans", "Arimo"), ("serif", "Tinos"), ("mono", "Cousine")):
        try:
            path = subprocess.run(["fc-match", "-f", "%{file}", family], capture_output=True, text=True,
                                  timeout=20).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            path = ""
        found[key] = path or None
    return found


def render(resvg_py, svg: str, size: int):
    """RGB image of the SVG at size x size, transparent areas composited on white (as the bench)."""
    from PIL import Image
    files = fonts()
    keywords = dict(font_files=[p for p in files.values() if p], skip_system_fonts=True,
                    sans_serif_family="Arimo", serif_family="Tinos", monospace_family="Cousine",
                    font_family="Arimo") if any(files.values()) else {}
    png = bytes(resvg_py.svg_to_bytes(svg_string=svg, width=size, height=size, **keywords))
    image = Image.open(io.BytesIO(png)).convert("RGBA")
    white = Image.new("RGB", image.size, (255, 255, 255))
    white.paste(image, mask=image.getchannel("A"))
    return white, "resvg_py" + ("+fonts" if keywords else "(no fonts: <text> will not render)")


def ssim_numpy(a, b, window=7, peak=255.0):
    import numpy as np

    def box(x):
        c = np.cumsum(np.cumsum(np.pad(x, ((1, 0), (1, 0))), 0), 1)
        return (c[window:, window:] - c[:-window, window:] - c[window:, :-window] + c[:-window, :-window]) / (window * window)
    a, b, n = a.astype(np.float64), b.astype(np.float64), window * window
    ua, ub = box(a), box(b)
    vaa = (box(a * a) - ua * ua) * n / (n - 1)
    vbb = (box(b * b) - ub * ub) * n / (n - 1)
    vab = (box(a * b) - ua * ub) * n / (n - 1)
    c1, c2 = (0.01 * peak) ** 2, (0.03 * peak) ** 2
    return float(np.mean(((2 * ua * ub + c1) * (2 * vab + c2)) / ((ua ** 2 + ub ** 2 + c1) * (vaa + vbb + c2))))


def raster_metrics(image_a, image_b, box) -> dict:
    import numpy as np
    if box:
        image_a, image_b = image_a.crop(box), image_b.crop(box)
    a = np.asarray(image_a.convert("RGB"), dtype=np.float64)
    b = np.asarray(image_b.convert("RGB"), dtype=np.float64)
    mse = float(np.mean((a - b) ** 2))
    psnr = None if mse == 0 else float(10 * np.log10(255.0 ** 2 / mse))  # None: identical images
    gray_a = np.asarray(image_a.convert("L"), dtype=np.float64)
    gray_b = np.asarray(image_b.convert("L"), dtype=np.float64)
    try:
        from skimage.metrics import structural_similarity
        ssim, implementation = float(structural_similarity(gray_a, gray_b, data_range=255)), "skimage"
    except ImportError:
        ssim, implementation = ssim_numpy(gray_a, gray_b), "numpy-uniform7"
    return {"mse": round(mse, 3), "psnr_db": None if psnr is None else round(psnr, 3),
            "ssim_gray": round(ssim, 5), "ssim_impl": implementation}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ref", required=True, type=Path, help="reference run directory")
    parser.add_argument("--ids", required=True, type=Path, help="candidate token_ids.json")
    parser.add_argument("--out", required=True, type=Path, help="score.json to write")
    parser.add_argument("--raw", type=Path, help="candidate text (default: raw.txt beside --ids)")
    parser.add_argument("--tokenizer", type=Path, help="tokenizer.json for decoding ids")
    args = parser.parse_args()

    result: dict = {"ref": str(args.ref), "candidate_ids": str(args.ids)}
    status = 0
    try:
        ref_ids, _ = load_ids(args.ref / "token_ids.json")
        ref_meta = json.loads((args.ref / "meta.json").read_text())
        ref_svg_path = args.ref / "output.svg"
        ref_svg = ref_svg_path.read_text(encoding="utf-8") if ref_svg_path.exists() else None
        cand_ids, cand_document = load_ids(args.ids)

        text = None
        tokenizer = args.tokenizer
        if tokenizer is None and ref_meta.get("model_dir"):
            tokenizer = Path(ref_meta["model_dir"]) / "tokenizer.json"
        if tokenizer is not None and tokenizer.is_file():
            text = Text(tokenizer)
            result["tokenizer"] = str(tokenizer)
        raw = args.raw or args.ids.parent / "raw.txt"
        if raw.is_file():
            cand_text, result["candidate_text_from"] = raw.read_text(encoding="utf-8"), str(raw)
        elif text is not None:
            cand_text, result["candidate_text_from"] = text(cand_ids), "ids decoded with " + str(tokenizer)
        else:
            raise SystemExit(f"no candidate text: {raw} is missing and no tokenizer.json was found "
                             "(pass --raw or --tokenizer)")
        svg = extract_svg(cand_text)

        eos = ref_meta.get("eos_token_id", 1)
        result["reference"] = {"new_tokens": len(ref_ids), "ends_with_eos": ref_meta.get("ends_with_eos"),
                               **{k: v for k, v in xml_stats(ref_svg).items() if k in ("xml_valid", "elements")}}
        result["candidate"] = {**xml_stats(svg), "new_tokens": len(cand_ids),
                               "ends_with_eos": cand_document.get("ends_with_eos",
                                                                  bool(cand_ids) and cand_ids[-1] == eos)}
        p = common_prefix(cand_ids, ref_ids)
        tokens = {"candidate": len(cand_ids), "reference": len(ref_ids), "shared_prefix": p,
                  "identical": cand_ids == ref_ids,
                  "first_divergence_index": None if cand_ids == ref_ids else p,
                  "candidate_token_at_divergence": cand_ids[p] if p < len(cand_ids) else None,
                  "reference_token_at_divergence": ref_ids[p] if p < len(ref_ids) else None,
                  "prefix_fraction_of_reference": round(p / max(1, len(ref_ids)), 5)}
        if text is not None and p < min(len(cand_ids), len(ref_ids)):
            tokens["context_before_divergence"] = text(ref_ids[max(0, p - 12):p])
            tokens["candidate_text_at_divergence"] = text(cand_ids[p:p + 6])
            tokens["reference_text_at_divergence"] = text(ref_ids[p:p + 6])
        result["tokens"] = tokens

        box = ref_meta.get("prepared_content_box")
        box = tuple(box) if box else None
        result["content_box"] = box
        try:
            import resvg_py
        except ImportError:
            resvg_py = None
        if resvg_py is None:
            result["raster"] = "raster skipped: resvg_py is not importable"
            status = SKIPPED
        else:
            from PIL import Image
            with Image.open(args.ref / "prepared.png") as opened:
                prepared = opened.convert("RGB")
            size = prepared.size[0]
            raster: dict = {}
            result["raster"] = raster
            candidate_image = reference_image = None
            if svg and result["candidate"]["xml_valid"]:
                candidate_image, raster["renderer"] = render(resvg_py, svg, size)
                raster["candidate_vs_input"] = raster_metrics(candidate_image, prepared, box)
            if ref_svg:
                reference_image, raster["renderer"] = render(resvg_py, ref_svg, size)
                raster["reference_vs_input"] = raster_metrics(reference_image, prepared, box)
            if candidate_image is not None and reference_image is not None:
                raster["candidate_vs_reference_render"] = raster_metrics(candidate_image, reference_image, box)
    except SystemExit:
        raise
    except Exception as error:  # recorded in the report, never a silent pass
        result["error"] = f"{type(error).__name__}: {error}"
        status = 1
    result["status"] = {0: "scored", SKIPPED: "raster skipped", 1: "error"}[status]
    document = json.dumps(result, indent=1, ensure_ascii=False)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(document + "\n", encoding="utf-8")
    print(document)
    if status == SKIPPED:
        print("raster skipped: resvg_py is not importable", file=sys.stderr)
    return status


if __name__ == "__main__":
    sys.exit(main())
