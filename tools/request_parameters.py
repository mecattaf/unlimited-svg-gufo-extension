"""What a chat request can set through the HTTP server, and what the runner gets (plan 10 N6).

Usage (compute host, as a GPU step; starts and stops its own servers):

    python3 request_parameters.py --gufo-bin GUFO --extensions-dir EXT --model MODEL \
        --fixtures tests/fixtures --out DIR [--port 18751] [--expect-diagram FILE]

Starts `GUFO serve llm ... --trace DIR/trace.jsonl --svg-loop-guard on`, reads /props, and sends
requests with the sample diagram, each varying sampling fields: max_tokens 600 for the accepted
ones (the greedy reply ends at 481 tokens in fp32 and 469 in bf16; 48 tokens of SVG header proved
too few to show a change), 48 for the ones Gufo refuses. The provider's default temperature is 0.5
(0.2.0), so every case meant to be greedy sends temperature 0, and the `defaults` cases send no
temperature (one with a seed) to show what a plain request gets.
Gufo's generation trace records the sampling each request actually ran with, so for each request
the report holds the HTTP status, the error if any, the content's SHA-256 and the traced sampling.
One request without max_tokens runs to the end and, with --expect-diagram, is compared with the
expected text (the loop guard must not change a finished output). Then a second launch with
`--svg-loop-guard nonsense` must stop before /ready with the extension's message.

Writes DIR/request-parameters.json, DIR/server.log, DIR/server-nonsense.log and DIR/trace.jsonl
(the trace holds client content: the sample diagram only). Standard library only.
"""

import argparse
import base64
import hashlib
import http.client
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

SERVED = "unlimited-svg"


def call(port, method, path, payload=None, timeout=600):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        body = None if payload is None else json.dumps(payload).encode()
        connection.request(method, path, body=body,
                           headers={"Content-Type": "application/json"} if body else {})
        response = connection.getresponse()
        return response.status, response.read()
    finally:
        connection.close()


def free_port(port):
    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        probe.bind(("127.0.0.1", port))


def launch(args, extra, log_path, trace=None):
    free_port(args.port)
    command = [str(args.gufo_bin), "serve", "llm", "--model", str(args.model), "--served-model-name", SERVED,
               "--host", "127.0.0.1", "--port", str(args.port), "--sessions", "1", "--context", "8192", *extra]
    if trace:
        command += ["--trace", str(trace)]
    log = open(log_path, "wb")
    child = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                             env=dict(os.environ, GUFO_EXTENSIONS_DIR=str(args.extensions_dir.resolve())))
    return command, child, log


def wait_ready(args, child, timeout=300):
    started = time.monotonic()
    while time.monotonic() - started < timeout:
        if child.poll() is not None:
            return False, round(time.monotonic() - started, 3)
        try:
            if call(args.port, "GET", "/ready", timeout=5)[0] == 200:
                return True, round(time.monotonic() - started, 3)
        except OSError:
            pass
        time.sleep(1)
    return False, round(time.monotonic() - started, 3)


def stop(child, log):
    if child.poll() is None:
        child.terminate()
        try:
            child.wait(timeout=60)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()
    log.close()
    return child.returncode


# name -> (extra request fields, max_tokens or None for the server's default)
LONG = 600
CASES = [
    ("greedy", {"temperature": 0}, LONG),
    ("defaults", {}, LONG),
    ("defaults_seeded", {"seed": 11}, LONG),
    ("temperature_only", {"temperature": 0.5, "seed": 11}, LONG),
    ("temperature_explicit_defaults", {"temperature": 0.5, "seed": 11, "top_k": 0, "top_p": 1.0, "min_p": 0.0}, LONG),
    ("temperature_other_seed", {"temperature": 0.5, "seed": 12}, LONG),
    ("temperature_top_k_top_p_min_p", {"temperature": 0.5, "seed": 11, "top_k": 5, "top_p": 0.9, "min_p": 0.1}, LONG),
    ("repeat_penalty", {"temperature": 0, "repeat_penalty": 1.3}, LONG),
    ("repetition_penalty_vllm", {"temperature": 0, "repetition_penalty": 1.3}, LONG),
    ("frequency_presence_penalty", {"temperature": 0, "frequency_penalty": 0.5, "presence_penalty": 0.5}, LONG),
    ("vllm_only_fields", {"temperature": 0, "no_repeat_ngram_size": 20, "min_tokens": 10, "length_penalty": 1.0, "best_of": 1,
                          "use_beam_search": False, "stop_token_ids": [5], "skip_special_tokens": True,
                          "include_stop_str_in_output": False, "top_a": 0.0}, LONG),
    ("max_completion_tokens", {"temperature": 0, "max_completion_tokens": 16}, None),
    ("n_2", {"n": 2}, 48),
    ("mirostat_2", {"mirostat": 2}, 48),
    ("temperature_2_5", {"temperature": 2.5}, 48),
    ("logit_bias", {"logit_bias": {"5": 1.0}}, 48),
    ("no_max_tokens", {"temperature": 0}, None),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gufo-bin", type=Path, required=True)
    parser.add_argument("--extensions-dir", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--fixtures", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--port", type=int, default=18751)
    parser.add_argument("--expect-diagram", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    trace = args.out / "trace.jsonl"
    if trace.exists():
        trace.unlink()
    diagram = (args.fixtures / "sample-diagram.png").read_bytes()
    image = {"type": "image_url",
             "image_url": {"url": "data:image/png;base64," + base64.b64encode(diagram).decode()}}
    report = {"schema": "unlimited-svg.request-parameters.v1", "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
              "gufo_bin": str(args.gufo_bin), "model": str(args.model), "cases": []}

    command, child, log = launch(args, ["--svg-loop-guard", "on"], args.out / "server.log", trace)
    report["command"] = command
    try:
        ready, seconds = wait_ready(args, child)
        report["ready"], report["ready_seconds"] = ready, seconds
        if not ready:
            raise SystemExit(f"server not ready; see {args.out / 'server.log'}")
        status, body = call(args.port, "GET", "/props")
        props = json.loads(body) if status == 200 else None
        report["props_status"] = status
        report["default_generation_settings"] = props.get("default_generation_settings") if props else None
        for name, fields, max_tokens in CASES:
            payload = {"model": SERVED, "messages": [{"role": "user", "content": [image]}], **fields}
            if max_tokens is not None and "max_completion_tokens" not in fields:
                payload["max_tokens"] = max_tokens
            status, body = call(args.port, "POST", "/v1/chat/completions", payload)
            entry = {"name": name, "fields": fields, "max_tokens": payload.get("max_tokens"), "status": status}
            document = json.loads(body) if body else {}
            if status == 200:
                choice = document["choices"][0]
                content = choice["message"].get("content") or ""
                entry.update(finish_reason=choice.get("finish_reason"), usage=document.get("usage"),
                             content_sha256=hashlib.sha256(content.encode()).hexdigest(),
                             content_head=content[:80])
                if name == "greedy":
                    greedy = content
                elif max_tokens == LONG:
                    entry["same_as_greedy"] = content == greedy
                    entry["common_prefix_chars"] = next(
                        (i for i, (a, b) in enumerate(zip(content, greedy)) if a != b), min(len(content), len(greedy)))
                if name == "no_max_tokens" and args.expect_diagram:
                    entry["equals_expected_diagram"] = content == args.expect_diagram.read_text(encoding="utf-8")
            else:
                entry["error"] = document.get("error", document)
            report["cases"].append(entry)
    finally:
        report["server_exit_status"] = stop(child, log)

    # The trace: one "generation" record per request that ran, in order.
    generations = []
    if trace.exists():
        for line in trace.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            if "sampling" in record:
                generations.append({"max_tokens": record.get("max_tokens"), "sampling": record["sampling"],
                                    "generated_tokens": record.get("generated_tokens"),
                                    "finish": record.get("finish")})
    ran = [entry for entry in report["cases"] if entry["status"] == 200]
    report["trace_generations"] = len(generations)
    if len(generations) == len(ran):
        for entry, record in zip(ran, generations):
            entry["traced"] = record
    else:
        report["trace_mismatch"] = generations

    # --svg-loop-guard nonsense must stop the server before /ready.
    command, child, log = launch(args, ["--svg-loop-guard", "nonsense"], args.out / "server-nonsense.log")
    ready, seconds = wait_ready(args, child)
    status = stop(child, log)
    text = (args.out / "server-nonsense.log").read_text(encoding="utf-8", errors="replace")
    report["nonsense"] = {"command": command, "ready": ready, "seconds": seconds, "exit_status": status,
                          "message_found": "unlimited-svg: --svg-loop-guard must be on or off" in text}
    report["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    (args.out / "request-parameters.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"cases": [(e["name"], e["status"]) for e in report["cases"]],
                      "nonsense": report["nonsense"]["message_found"]}))


if __name__ == "__main__":
    sys.exit(main())
