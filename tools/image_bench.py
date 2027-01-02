#!/usr/bin/env python3
"""Times image requests over HTTP and writes a gufo-benchmark-record/1 file.

  image_bench.py --gufo-bin GUFO --gufo-checkout DIR --model MODEL --out FILE
                 [--repetitions 3]

Gufo's model-bench has no runner for a model that takes one image and no free
text, so this script measures the `image-requests` and `memory` suites of
docs/benchmarks.json; `model-bench.py record --input FILE` then adds them. It
starts `gufo serve llm` on a loopback port once per --svg-precision, with
default options otherwise, and sends the two images of tests/fixtures, greedy,
one request at a time: one discarded request, then the timed ones, streamed,
with cache_prompt false. It also checks that a text request is refused, which
is why the text suites are `unsupported`. Extensions come from
GUFO_EXTENSIONS_DIR. Every output's SHA-256 is printed and must repeat.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import http.client
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PORT = 18742
IMAGES = (("sample-diagram.png", "diagram, 800x500"), ("sample-logo-rgba.png", "transparent logo, 256x256"))
PROMPT_TOKENS = 1060
NO_TEXT = ("The model takes one image and a fixed 1,060-token prompt, never a text prompt: the server "
           "refuses this request with HTTP 400. Image requests are in the image-requests table.")
NO_DEPTH = [0, 4096, 8192, 16384, 28672]
USERS = [1, 2, 4, 6, 8]


def post(payload: dict, stream: bool) -> dict:
    """One chat request: status, content, first-token and total seconds, usage and timings."""
    connection = http.client.HTTPConnection("127.0.0.1", PORT, timeout=900)
    out = {"content": "", "first": None, "usage": {}, "timings": {}, "finish": None}
    start = time.perf_counter()
    connection.request("POST", "/v1/chat/completions", json.dumps(payload).encode(),
                       {"Content-Type": "application/json"})
    response = connection.getresponse()
    out["status"] = response.status
    if response.status != 200 or not stream:
        out["body"] = response.read().decode("utf-8", "replace")
    else:
        for line in response:
            data = line.strip().removeprefix(b"data:").strip()
            if not line.startswith(b"data:") or data == b"[DONE]":
                continue
            event = json.loads(data)
            out["usage"] = event.get("usage") or out["usage"]
            out["timings"] = event.get("timings") or out["timings"]
            for choice in event.get("choices") or []:
                piece = (choice.get("delta") or {}).get("content")
                if piece and out["first"] is None:
                    out["first"] = time.perf_counter() - start
                out["content"] += piece or ""
                out["finish"] = choice.get("finish_reason") or out["finish"]
    out["wall"] = time.perf_counter() - start
    connection.close()
    return out


def image_request(name: str) -> dict:
    data = base64.b64encode((ROOT / "tests/fixtures" / name).read_bytes()).decode()
    return {"model": "bench", "temperature": 0, "max_tokens": 30000, "stream": True,
            "stream_options": {"include_usage": True}, "cache_prompt": False,
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{data}"}},
                {"type": "text", "text": "SVG:"}]}]}


def metric(values: list[float], digits: int = 2) -> dict:
    return {"value": round(statistics.mean(values), 6), "n": len(values), "digits": digits,
            **({"sd": round(statistics.stdev(values), 6)} if len(values) > 1 else {})}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gufo-bin", type=Path, required=True)
    parser.add_argument("--gufo-checkout", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repetitions", type=int, default=3)
    args = parser.parse_args()
    sys.path.insert(0, str(args.gufo_checkout / "tools"))
    from gufo.model_bench.llm import MemoryPoller
    from gufo.model_bench.servers import HipMemory

    hip = HipMemory.for_binary(args.gufo_bin)
    if hip is None:
        raise SystemExit("no hipMemGetInfo behind this Gufo binary")
    requests, memory, tokens = [], [], {}
    for precision in ("fp32", "bf16"):
        idle = hip.used_gib()
        command = [str(args.gufo_bin), "serve", "--port", str(PORT), "llm", "--model", str(args.model),
                   "--served-model-name", "bench", "--svg-precision", precision]
        with (args.out.parent / f"image-bench-{precision}.log").open("w") as log:
            server = subprocess.Popen(command, stdout=log, stderr=log)
        try:
            while True:
                if server.poll() is not None:
                    raise SystemExit(f"the {precision} server exited with {server.returncode}")
                try:
                    probe = http.client.HTTPConnection("127.0.0.1", PORT, timeout=5)
                    probe.request("GET", "/ready")
                    if probe.getresponse().status == 200:
                        break
                except OSError:
                    pass
                time.sleep(0.2)
            text = post({"model": "bench", "max_tokens": 128, "temperature": 0, "messages": [
                {"role": "user", "content": "word " * 2000}]}, False)
            if text["status"] != 400:
                raise SystemExit(f"a text request answered HTTP {text['status']}, expected 400")
            for name, label in IMAGES:
                payload, samples = image_request(name), []
                with MemoryPoller(hip) as poller:
                    for index in range(args.repetitions + 1):
                        sample = post(payload, True)
                        if sample["status"] != 200 or sample["finish"] != "stop":
                            raise SystemExit(f"{label}: HTTP {sample['status']}, {sample['finish']}")
                        if sample["timings"].get("cache_n") != 0 or \
                                sample["timings"].get("prompt_n") != PROMPT_TOKENS:
                            raise SystemExit(f"{label}: not a cold prompt: {sample['timings']}")
                        if index:
                            samples.append(sample)
                if len({s["content"] for s in samples}) != 1:
                    raise SystemExit(f"{label}: the greedy outputs differ")
                count = samples[0]["usage"]["completion_tokens"]
                digest = hashlib.sha256(samples[0]["content"].encode()).hexdigest()
                tokens[label, precision] = count
                workload = f"{label}, {precision}"
                requests.append({
                    "suite": "image-requests", "params": {"workload": workload, "output_tokens": count},
                    "status": "measured", "metrics": {
                        "ttft_s": metric([s["first"] for s in samples]),
                        "decode_tok_s": metric([s["timings"]["predicted_per_second"] for s in samples]),
                        "wall_s": metric([s["wall"] for s in samples])},
                    "evidence": {"sha256": digest, "timings": [s["timings"] for s in samples]}})
                if name == IMAGES[0][0]:
                    memory.append({
                        "suite": "memory", "params": {"workload": workload}, "status": "measured",
                        "metrics": {"peak_device_memory_bytes": {"value": round(poller.peak * 2**30)}},
                        "evidence": {"idle_gib": idle}})
                print(json.dumps({"workload": workload, "tokens": count, "sha256": digest,
                                  "peak_gib": poller.peak, "idle_gib": idle,
                                  **{k: v["value"] for k, v in requests[-1]["metrics"].items()}}), flush=True)
        finally:
            server.terminate()
            server.wait(60)

    def refused(suite: str, axis: str, values: list[int]) -> list[dict]:
        return [{"suite": suite, "params": {axis: value}, "status": "unsupported", "reason": NO_TEXT}
                for value in values]

    record = {
        "schema": "gufo-benchmark-record/1", "engine": "gufo", "label": "image-requests",
        "engines": {"gufo": {"name": "Gufo", "role": "subject"}},
        "model": {
            "name": "Unlimited-SVG", "category": "llm", "format": "BF16 safetensors",
            "summary": "Baidu Unlimited-SVG, a 3.3B image-to-SVG model (vision tower and a 12-layer MoE "
                       "decoder), served from its original BF16 safetensors. One image in, SVG text out; "
                       "it takes no text prompt.",
            "max_context": 32768, "variants": {"default": {"label": "BF16 weights, FP32 activations"}},
            "notes": ["fp32 rows use the default --svg-precision fp32 (FP32 activations over the BF16 "
                      "weights); bf16 rows use --svg-precision bf16, the model card's arithmetic.",
                      "The standard text suites are unsupported: the model has no text prompt."]},
        "run": {"build": "nix-release", "command": [*command[:-1], "fp32"], "notes": [
            "one server per precision; the bf16 rows ran with --svg-precision bf16",
            f"greedy, one request at a time, 1 discarded request then {args.repetitions} timed ones per row, "
            "mean; cache_prompt false, and every request reported cache_n 0 and prompt_n 1060",
            "time to first token includes image decoding, the vision tower and the prefill",
            "memory: peak device-global hipMemGetInfo used bytes (total - free), sampled every 250 ms "
            "during the requests of the row"]},
        "suites": [
            {"id": "image-requests", "title": "Image requests", "fixed": {"concurrency": 1},
             "axes": ["workload", "output_tokens"], "metrics": ["ttft_s", "decode_tok_s", "wall_s"],
             "description": "One image to a complete SVG, greedy, from the request to the last token. The "
                            "images are the repository's synthetic fixtures."},
            {"id": "single-ar", "title": "Single user, autoregressive", "axes": ["depth"],
             "fixed": {"prompt_tokens": 2048, "output_tokens": 128, "concurrency": 1, "mode": "ar"},
             "metrics": ["prefill_tok_s", "decode_tok_s"]},
            {"id": "multi-ar", "title": "Multiple users, autoregressive", "axes": ["concurrency"],
             "fixed": {"prompt_tokens": 2048, "output_tokens": 128, "context": 4096, "mode": "ar"},
             "metrics": ["aggregate_decode_tok_s"]},
            {"id": "memory", "title": "Memory occupation", "axes": ["workload"],
             "fixed": {"context": 32768, "mode": "ar", "concurrency": 1},
             "metrics": ["peak_device_memory_bytes"]}],
        "results": [*requests, *refused("single-ar", "depth", NO_DEPTH),
                    *refused("multi-ar", "concurrency", USERS), *memory]}
    args.out.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
