#!/usr/bin/env python3
"""The showcase rubric (plan 10, section 1 and N8): send the makers' gallery inputs to a
running server, and score outputs against the input and against the makers' published SVG.

  rubric.py send  --base-url http://127.0.0.1:PORT --inputs DIR --out RUNDIR
                  [--ids a,b,...] [--model NAME] [--max-tokens 30000]
                  [--temperature 0] [--seed S] [--timeout 3600]
  rubric.py score --inputs DIR --out scores.json LABEL=RUNDIR [LABEL=RUNDIR ...]
                  [--ids a,b,...] [--published DIR] [--workers 8]

DIR holds the original gallery files and manifest.json (the bench's inputs/:
`inputs[].id`, `.file`, `.published_svg`); without a manifest, <id>.png/.jpg/.jpeg/.webp
and published/<id>.svg are looked up. Neither the images nor the published SVGs are in
this repository. --ids defaults to every manifest entry, in manifest order.

send: one request per input, sequentially, from the original file bytes (a data: URL
with the file's own MIME type; no preparation on the client), the image as the only
content part, temperature 0 unless given. It refuses port 8731 (the resident server) and
any host but 127.0.0.1. RUNDIR/<id>/ gets raw.txt (the message content, unchanged),
response.json (status, finish_reason, usage, wall time, the request without the image)
and nothing else; an existing RUNDIR/<id>/raw.txt is skipped, so a run can be resumed.
The server must serve the model canvas (`--svg-canvas model`): scoring reads the SVG in
the model's 1024 x 1024 frame of the padded square, as the PyTorch runs write it.

score: a run directory holds <id>/raw.txt and, for completion, either <id>/token_ids.json
(PyTorch runs, the probe: EOS = last id equals its eos_token_id, default 1) or
<id>/response.json (send: EOS = finish_reason "stop"). Token counts include the
end-of-sequence token in both cases: the server's usage.completion_tokens leaves it out
(a 0.1.0 server returned the probe's text byte for byte with completion_tokens 801 where
the probe wrote 802 ids), so one is added when finish_reason is "stop". Each output is scored two ways
with the bench's renderer and metrics (resvg_py with Arimo/Tinos/Cousine, transparent
areas on white; MSE and PSNR on RGB; SSIM on gray, skimage's when importable, else the
bench's uniform 7x7 numpy twin):
  vs_input      the output rendered at 2048 x 2048 (the model's 1024 viewBox at 2x),
                cropped to the content box (the source image's area inside the padded
                square), against the prepared 2048 square cropped the same way;
  vs_published  the published SVG, which is on the source canvas (W x H), rendered at the
                content box's size (CW x CH; resized with Lanczos when resvg's size is a
                pixel off, noted per input) against the same crop of the output's render.
The prepared square and the content box are computed here from the original file with
the model card's preparation (tools/reference/reference_run.py prepare_file and
content_box: EXIF orientation, alpha on white, ImageOps.pad to 2048 with BICUBIC and
gray 127), so the scores depend only on the original files and the outputs.

Duplicated ids (first_id_wins). Before rendering, every SVG, ours and the published
ones, has later duplicates of an `id` renamed. Browsers resolve url(#x) and href="#x" to
the FIRST element with id x (getElementById); resvg does not. The portrait
(people-e9843df0) defines <linearGradient id="background"> and later <g id="background">:
resvg rendered fill="url(#background)" as no fill, a light background instead of a dark
one, and every output, the makers' own included, scored 5.6 dB against the input. With
the rename it scores as a browser shows it (20.15 dB for the bench reference). Scout C
found it (notes/09-rubric-experiments.md); it also changes science-364cf011 (id `water`)
and nature-1056d11e (id `rainbow`) outputs. Without the fix the rubric measures resvg's
id resolution, not the drawing.

An output without a valid SVG has no rubric number ("no valid SVG"). For information it
is also scored "salvaged" (cut at the last complete tag, open elements closed), reported
under raster_salvaged and never used by the table.

scores.json is {label: {id: result}}; existing labels are kept and the scored ones
replaced, so scores accumulate. tools/rubric_table.py makes the tables.

Standard library + numpy + Pillow + resvg_py (scoring); standard library only (send).
"""
from __future__ import annotations

import argparse
import base64
import http.client
import io
import json
import re
import sys
import time
import urllib.parse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from xml.etree import ElementTree

HERE = Path(__file__).resolve().parent
LIVE_PORT = 8731
MIME = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}
EOS_DEFAULT = 1


# Inputs -----------------------------------------------------------------------------
def load_inputs(inputs: Path, published: Path | None) -> dict[str, dict]:
    """id -> {"file": Path, "published": Path}, in manifest order when a manifest exists."""
    published_dir = published or inputs / "published"
    manifest = inputs / "manifest.json"
    out: dict[str, dict] = {}
    if manifest.is_file():
        for entry in json.loads(manifest.read_text())["inputs"]:
            pub = entry.get("published_svg")
            out[entry["id"]] = {"file": inputs / entry["file"],
                                "published": (published_dir / Path(pub).name) if pub else published_dir / f"{entry['id']}.svg"}
        return out
    for path in sorted(inputs.iterdir()):
        if path.suffix.lower() in MIME:
            out[path.stem] = {"file": path, "published": published_dir / f"{path.stem}.svg"}
    return out


def select(table: dict[str, dict], ids: str | None) -> list[str]:
    if not ids:
        return list(table)
    chosen = [i for i in ids.split(",") if i]
    missing = [i for i in chosen if i not in table]
    if missing:
        raise SystemExit(f"unknown input ids: {', '.join(missing)}")
    return chosen


# send -------------------------------------------------------------------------------
def send(args) -> int:
    url = urllib.parse.urlsplit(args.base_url)
    if url.scheme != "http" or url.hostname != "127.0.0.1" or not url.port:
        raise SystemExit("--base-url must be http://127.0.0.1:PORT")
    if url.port == LIVE_PORT:
        raise SystemExit(f"refusing port {LIVE_PORT}: that is the resident server")
    table = load_inputs(args.inputs, None)
    ids = select(table, args.ids)

    def call(method, path, payload=None):
        connection = http.client.HTTPConnection("127.0.0.1", url.port, timeout=args.timeout)
        try:
            body = None if payload is None else json.dumps(payload).encode()
            connection.request(method, path, body=body,
                               headers={"Content-Type": "application/json"} if body is not None else {})
            response = connection.getresponse()
            return response.status, response.read()
        finally:
            connection.close()

    model = args.model
    if model is None:
        status, body = call("GET", "/v1/models")
        if status != 200:
            raise SystemExit(f"/v1/models answered {status}")
        names = [m["id"] for m in json.loads(body).get("data", [])]
        if len(names) != 1:
            raise SystemExit(f"pass --model: the server lists {names}")
        model = names[0]
    failures = 0
    for bid in ids:
        out = args.out / bid
        if (out / "raw.txt").exists():
            print(f"skip {bid}: {out / 'raw.txt'} exists", flush=True)
            continue
        source = table[bid]["file"]
        data = source.read_bytes()
        part = {"type": "image_url", "image_url": {
            "url": f"data:{MIME.get(source.suffix.lower(), 'application/octet-stream')};base64,"
                   f"{base64.b64encode(data).decode()}"}}
        request = {"model": model, "messages": [{"role": "user", "content": [part]}],
                   "max_tokens": args.max_tokens, "temperature": args.temperature}
        if args.seed is not None:
            request["seed"] = args.seed
        started = time.time()
        status, body = call("POST", "/v1/chat/completions", request)
        wall = time.time() - started
        record = {"id": bid, "input": str(source), "input_bytes": len(data), "status": status,
                  "wall_seconds": round(wall, 3), "base_url": args.base_url,
                  "request": {**request, "messages": [{"role": "user", "content": [
                      {"type": "image_url", "image_url": {"url": f"<{source.name}, {len(data)} bytes>"}}]}]},
                  "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
        out.mkdir(parents=True, exist_ok=True)
        if status == 200:
            document = json.loads(body)
            choice = document["choices"][0]
            content = choice["message"].get("content") or ""
            record.update(finish_reason=choice.get("finish_reason"), usage=document.get("usage") or {},
                          **{k: v for k, v in document.items() if k not in ("choices", "usage", "object")})
            (out / "response.json").write_text(json.dumps(record, indent=1))
            (out / "raw.txt").write_text(content, encoding="utf-8")
        else:
            failures += 1
            record["body"] = body.decode("utf-8", "replace")[:2000]
            (out / "response.json").write_text(json.dumps(record, indent=1))
        usage = record.get("usage") or {}
        print(json.dumps({"id": bid, "status": status, "finish_reason": record.get("finish_reason"),
                          "completion_tokens": usage.get("completion_tokens"), "wall_seconds": record["wall_seconds"]}),
              flush=True)
    return 1 if failures else 0


# score ------------------------------------------------------------------------------
ID_ATTR = re.compile(r'(\sid=")([^"]+)(")')


def first_id_wins(svg: str) -> tuple[str, int]:
    """Renames later duplicates of an id (see the module docstring); returns (svg, number renamed)."""
    seen: dict[str, int] = {}
    renamed = 0

    def sub(match):
        nonlocal renamed
        key = match.group(2)
        if key in seen:
            seen[key] += 1
            renamed += 1
            return f"{match.group(1)}{key}__dup{seen[key]}{match.group(3)}"
        seen[key] = 0
        return match.group(0)
    return ID_ATTR.sub(sub, svg), renamed


TAG = re.compile(r"<(/?)([A-Za-z][\w:.-]*)((?:[^>\"']|\"[^\"]*\"|'[^']*')*?)(/?)>")


def salvage(raw: str) -> str | None:
    """Cut at the last complete tag and close every open element; None without an <svg> root."""
    start = raw.find("<svg")
    if start < 0:
        return None
    text, stack, last, snapshot = raw[start:], [], 0, []
    for match in TAG.finditer(text):
        close, name, self_closing = match.group(1), match.group(2), match.group(4)
        if close:
            if stack and stack[-1] == name:
                stack.pop()
            else:
                break
        elif not self_closing:
            stack.append(name)
        last, snapshot = match.end(), list(stack)
        if not stack:
            return text[:last]
    if last == 0:
        return None
    return text[:last] + "".join(f"</{name}>" for name in reversed(snapshot))


def _modules():
    sys.path.insert(0, str(HERE))
    sys.path.insert(0, str(HERE / "reference"))
    import score_svg  # noqa: E402  (the bench's renderer and metrics, as committed for T7/T9)
    import reference_run  # noqa: E402  (the model card's preparation)
    return score_svg, reference_run


def render_at(svg: str, width: int, height: int):
    """RGB render of svg (duplicated ids renamed) at width x height, transparent areas on white."""
    import resvg_py
    from PIL import Image
    score_svg, _ = _modules()
    files = score_svg.fonts()
    keywords = dict(font_files=[p for p in files.values() if p], skip_system_fonts=True,
                    sans_serif_family="Arimo", serif_family="Tinos", monospace_family="Cousine",
                    font_family="Arimo") if any(files.values()) else {}
    png = bytes(resvg_py.svg_to_bytes(svg_string=first_id_wins(svg)[0], width=width, height=height, **keywords))
    image = Image.open(io.BytesIO(png)).convert("RGBA")
    white = Image.new("RGB", image.size, (255, 255, 255))
    white.paste(image, mask=image.getchannel("A"))
    return white, "resvg_py" + ("+fonts" if keywords else "(no fonts: <text> will not render)")


def prepared_square(source: Path):
    """(prepared 2048 RGB image, content box) from the original file, as the model card prepares it."""
    from PIL import Image, ImageOps
    _, reference_run = _modules()
    with Image.open(source) as image:
        prepared = ImageOps.pad(reference_run.flatten_alpha(ImageOps.exif_transpose(image)),
                                (reference_run.SIZE, reference_run.SIZE),
                                method=Image.Resampling.BICUBIC, color=reference_run.GRAY)
    return prepared.convert("RGB"), tuple(reference_run.content_box(source))


def completion(run: Path) -> dict:
    """tokens, eos and where they came from, for a PyTorch/probe run or a send run."""
    ids_path, response_path = run / "token_ids.json", run / "response.json"
    if ids_path.is_file():
        document = json.loads(ids_path.read_text())
        ids = document["ids"] if isinstance(document, dict) else document
        eos = document.get("eos_token_id", EOS_DEFAULT) if isinstance(document, dict) else EOS_DEFAULT
        return {"tokens": len(ids), "eos": bool(ids) and ids[-1] == eos, "completion_from": "token_ids.json"}
    if response_path.is_file():
        response = json.loads(response_path.read_text())
        usage = response.get("usage") or {}
        stop = response.get("finish_reason") == "stop"
        tokens = usage.get("completion_tokens")
        if tokens is not None and stop:
            tokens += 1  # usage leaves the end-of-sequence token out; token_ids.json counts it
        ttft = (usage.get("gufo") or {}).get("ttft_ms")
        return {"tokens": tokens, "eos": stop, "finish_reason": response.get("finish_reason"),
                "completion_from": "response.json", "wall_seconds": response.get("wall_seconds"),
                "server_ttft_seconds": None if ttft is None else round(ttft / 1000, 4),
                "server_decode_tps": usage.get("completion_tokens_per_second")}
    return {"tokens": None, "eos": False, "completion_from": None}


def score_one(job) -> dict:
    label, directory, bid, source, published = job
    from PIL import Image
    score_svg, _ = _modules()
    run = Path(directory) / bid
    result = {"label": label, "id": bid, "dir": str(run)}
    raw_path = run / "raw.txt"
    if not raw_path.is_file():
        result["missing"] = True
        return result
    raw = raw_path.read_text(encoding="utf-8")
    result.update(completion(run))
    meta_path, timing_path = run / "meta.json", run / "timing.json"
    meta = json.loads(meta_path.read_text()) if meta_path.is_file() else {}
    timing = json.loads(timing_path.read_text()) if timing_path.is_file() else {}
    result["generate_seconds"] = meta.get("generate_seconds")
    result["ttft_seconds"] = meta.get("ttft_seconds", (timing.get("ttft_ms") or 0) / 1000 or None)
    result["decode_tps"] = meta.get("decode_tokens_per_second_after_first", timing.get("decode_tokens_per_second"))
    svg = score_svg.extract_svg(raw)
    stats = score_svg.xml_stats(svg)
    result.update(svg_found=stats["svg_found"], xml_valid=stats["xml_valid"], elements=stats.get("elements"))

    prepared, box = prepared_square(Path(source))
    result["content_box"] = list(box)
    reference = prepared.crop(box)
    width, height = box[2] - box[0], box[3] - box[1]
    pub, result["published_renderer"] = render_at(Path(published).read_text(encoding="utf-8"), width, height)
    if pub.size != (width, height):
        result["published_render_note"] = f"rendered {pub.size}, resized to {(width, height)}"
        pub = pub.resize((width, height), Image.Resampling.LANCZOS)
    result["published_vs_input"] = score_svg.raster_metrics(pub, reference, None)

    def metrics(text: str, key: str):
        image, renderer = render_at(text, 2048, 2048)
        crop = image.crop(box)
        result[key] = {"vs_input": score_svg.raster_metrics(crop, reference, None),
                       "vs_published": score_svg.raster_metrics(crop, pub, None), "renderer": renderer,
                       "dup_ids_renamed": first_id_wins(text)[1]}
    if stats["xml_valid"]:
        metrics(svg, "raster")
    else:
        salvaged = salvage(raw)
        if salvaged:
            try:
                ElementTree.fromstring(salvaged)
                result["salvaged_chars"] = len(salvaged)
                metrics(salvaged, "raster_salvaged")
            except ElementTree.ParseError as error:
                result["salvage_error"] = repr(error)[:200]
    return result


def score(args) -> int:
    table = load_inputs(args.inputs, args.published)
    ids = select(table, args.ids)
    sources = []
    for item in args.sources:
        label, sep, directory = item.partition("=")
        if not sep or not label or not directory:
            raise SystemExit(f"expected LABEL=RUNDIR, got {item!r}")
        sources.append((label, directory))
    jobs = [(label, directory, bid, str(table[bid]["file"]), str(table[bid]["published"]))
            for label, directory in sources for bid in ids]
    with ProcessPoolExecutor(args.workers) as pool:
        results = list(pool.map(score_one, jobs))
    document = json.loads(args.out.read_text()) if args.out.exists() else {}
    for result in results:
        document.setdefault(result["label"], {})[result["id"]] = result
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(document, indent=1))
    for r in results:
        raster = r.get("raster", {})
        print(r["label"], r["id"], "missing" if r.get("missing") else "",
              r.get("tokens"), r.get("eos"), r.get("xml_valid"),
              raster.get("vs_input", {}).get("psnr_db"), raster.get("vs_input", {}).get("ssim_gray"),
              raster.get("vs_published", {}).get("psnr_db"), raster.get("vs_published", {}).get("ssim_gray"))
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    s = sub.add_parser("send", help="send the inputs to a running server")
    s.add_argument("--base-url", required=True)
    s.add_argument("--inputs", required=True, type=Path)
    s.add_argument("--out", required=True, type=Path)
    s.add_argument("--ids")
    s.add_argument("--model", help="served model name (default: the only one /v1/models lists)")
    s.add_argument("--max-tokens", type=int, default=30000)
    s.add_argument("--temperature", type=float, default=0.0)
    s.add_argument("--seed", type=int)
    s.add_argument("--timeout", type=float, default=3600.0, help="seconds per request")
    c = sub.add_parser("score", help="score run directories")
    c.add_argument("--inputs", required=True, type=Path)
    c.add_argument("--published", type=Path, help="default: INPUTS/published")
    c.add_argument("--out", required=True, type=Path)
    c.add_argument("--ids")
    c.add_argument("--workers", type=int, default=8)
    c.add_argument("sources", nargs="+", metavar="LABEL=RUNDIR")
    args = parser.parse_args(argv)
    return send(args) if args.command == "send" else score(args)


if __name__ == "__main__":
    sys.exit(main())
