#!/usr/bin/env python3
"""HTTP conformance check of the unlimited-svg extension through `gufo serve llm` (plan T10).

  serving_check.py --gufo-bin GUFO --extensions-dir DIR --model MODEL --out DIR
                   [--port 18741] [--context 8192] [--sessions 2] [--fixtures DIR]
                   [--only CHECK,...] [--extra-image FILE --expect-text FILE]
                   [--svg-canvas MODE] [--svg-precision MODE] [--svg-loop-guard MODE]
                   [--expect-canvas FILE] [--expect-raw FILE]
  serving_check.py --gufo-bin GUFO --extensions-dir DIR --model MODEL --out DIR
                   [--svg-canvas|--svg-precision|--svg-loop-guard MODE] --expect-start-failure TEXT
  serving_check.py --base-url http://127.0.0.1:PORT --out DIR [...]

Standard library only; it connects only to 127.0.0.1 and never to port 8731.
Without --base-url it refuses a port that is in use, starts
`GUFO serve llm --model MODEL --served-model-name NAME --host 127.0.0.1 --port P
--sessions S --context C [--svg-canvas MODE] [--svg-precision MODE] [--svg-loop-guard MODE]`
itself as a child (an argument list, with
GUFO_EXTENSIONS_DIR set in the child's environment and its output in
OUT/server.log), waits up to 300 s for /ready, runs the checks and terminates
that child, and only that child. Run it inside runtime-test.

Checks (each one entry of OUT/serving-check.json):
  ready          /health, /ready and /v1/models answer 200 and the model is listed
  basic          sample-diagram.png, no text, max_tokens 4096, temperature 0: content
                 starts with <svg, contains </svg>, parses as XML, finish_reason stop,
                 usage.prompt_tokens 1060
  prompt_text    the same with the text "<image> SVG:": content equals basic's
  repeat         basic again: content equals basic's; latency recorded
  stream         basic streamed with usage: the deltas concatenate to basic's content,
                 [DONE] seen, usage present
  max_tokens     max_tokens 16: finish_reason length, 16 completion tokens, a prefix of basic;
                 or, when the cut falls inside the root tag (no '>' yet) and --expect-raw is
                 given, a prefix of the raw text (the source canvas publishes a cut root
                 tag unchanged)
  alpha          sample-logo-rgba.png: 200 and content starting with <svg
  reject_*       no image, two images, a system message, other text, tools, bytes that
                 are no image, and /v1/completions: a 4xx whose body carries the
                 extension's message; /ready still 200 afterwards
  isolation      diagram and logo at the same time: each equals its sequential result
  cancel         a stream closed by the client after 20 deltas: /ready 200 within 30 s,
                 then basic again equals basic
  seeded         temperature 0.7, seed 1, max_tokens 512, twice: the same content
  context_limit  (only when named in --only) max_tokens 30000: finish_reason length,
                 at most CONTEXT - 1060 completion tokens, /ready 200 afterwards
  extra          (with --extra-image) content, stripped of surrounding whitespace,
                 equals --expect-text's stripped content; no max_tokens cap below
                 CONTEXT - 1060
  canvas         (with --expect-canvas) basic's content equals the file byte for byte:
                 the output canvas twin's mapping of the probe's raw text for the source
                 canvas, the raw text itself for --svg-canvas model
  canvas_cut     (with --expect-raw, the probe's raw text for the diagram at max_tokens
                 4096) max_tokens 8: finish_reason length, 8 completion tokens, the content
                 starts with <svg, has no '>' (the cut is inside the root tag) and is a
                 prefix of the raw text: a generation cut inside the root tag publishes
                 the held bytes unchanged
--expect-start-failure TEXT launches the server, runs no checks and passes when the
server exits with a non-zero status before /ready and server.log contains TEXT.
--only adds the checks a named check compares against (basic, alpha). Exit
status: 0 when every check passed, 1 when one failed, 2 when the run was refused.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import http.client
import json
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.parse
from pathlib import Path
from xml.etree import ElementTree

LIVE_PORT = 8731
PROMPT_TOKENS = 1060
CHECKS = ("ready", "basic", "prompt_text", "repeat", "stream", "max_tokens", "alpha",
          "reject_no_image", "reject_two_images", "reject_system", "reject_text", "reject_tools",
          "reject_bad_image", "reject_completion", "isolation", "cancel", "seeded",
          "context_limit", "extra", "canvas", "canvas_cut")
NEEDS = {"prompt_text": ["basic"], "repeat": ["basic"], "stream": ["basic"], "max_tokens": ["basic"],
         "isolation": ["basic", "alpha"], "cancel": ["basic"], "canvas": ["basic"]}
# Checks that run only when named in --only or when their input file is given.
ON_REQUEST = ("context_limit", "extra", "canvas", "canvas_cut")
CUT_TOKENS = 8
# The extension's own messages (plan 5.8, 3.1, P5's Tokenize).
MESSAGES = {
    "reject_no_image": "unlimited-svg: exactly one image is required, got 0",
    "reject_two_images": "unlimited-svg: exactly one image is required, got 2",
    "reject_system": "unlimited-svg: send exactly one user message with one image",
    "reject_text": "unlimited-svg: the only supported prompt is",
    "reject_tools": "unlimited-svg: tools are not supported",
    "reject_bad_image": "unlimited-svg: the image could not be decoded",
    "reject_completion": "unlimited-svg: text completion is not supported",
}
EOS_TEXT = "<｜end▁of▁sentence｜>"


class Failed(Exception):
    pass


def refuse(message: str):
    print(f"refused: {message}", file=sys.stderr)
    raise SystemExit(2)


class Client:
    """http.client on 127.0.0.1 only; never reads proxy settings."""

    def __init__(self, port: int, timeout: float):
        self.port, self.timeout = port, timeout

    def connection(self):
        return http.client.HTTPConnection("127.0.0.1", self.port, timeout=self.timeout)

    def call(self, method: str, path: str, payload=None) -> tuple[int, bytes]:
        connection = self.connection()
        try:
            body = None if payload is None else json.dumps(payload).encode()
            headers = {"Content-Type": "application/json"} if body is not None else {}
            connection.request(method, path, body=body, headers=headers)
            response = connection.getresponse()
            return response.status, response.read()
        finally:
            connection.close()

    def stream(self, payload, close_after: int | None = None) -> dict:
        """Reads an SSE response; with close_after, closes the connection after that many deltas."""
        connection = self.connection()
        out = {"status": None, "content": "", "deltas": 0, "done": False, "usage": None,
               "finish_reason": None, "errors": [], "closed_early": False}
        try:
            connection.request("POST", "/v1/chat/completions", body=json.dumps(payload).encode(),
                               headers={"Content-Type": "application/json"})
            response = connection.getresponse()
            out["status"] = response.status
            if response.status != 200:
                out["errors"].append(response.read().decode("utf-8", "replace")[:500])
                return out
            for line in response:
                line = line.strip()
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    out["done"] = True
                    break
                event = json.loads(data)
                if event.get("error"):
                    out["errors"].append(event["error"])
                if event.get("usage"):
                    out["usage"] = event["usage"]
                for choice in event.get("choices") or []:
                    piece = (choice.get("delta") or {}).get("content")
                    if piece:
                        out["content"] += piece
                        out["deltas"] += 1
                    if choice.get("finish_reason") is not None:
                        out["finish_reason"] = choice["finish_reason"]
                if close_after is not None and out["deltas"] >= close_after:
                    out["closed_early"] = out["finish_reason"] is None
                    break
            return out
        finally:
            connection.close()


def data_url(data: bytes, name: str) -> dict:
    mime = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
            ".webp": "image/webp"}.get(Path(name).suffix.lower(), "image/png")
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{base64.b64encode(data).decode()}"}}


def strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from strings(item)


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class Run:
    def __init__(self, args, client: Client, served: str, report: dict, save):
        self.args, self.client, self.served, self.report, self.save = args, client, served, report, save
        fixtures = args.fixtures
        self.diagram = (fixtures / "sample-diagram.png").read_bytes()
        self.logo = (fixtures / "sample-logo-rgba.png").read_bytes()
        self.results: dict[str, dict] = {}

    # Requests ---------------------------------------------------------------
    def chat(self, images, text=None, *, before=(), max_tokens=4096, **extra) -> dict:
        parts = ([{"type": "text", "text": text}] if text is not None else []) + list(images)
        return {"model": self.served, "messages": [*before, {"role": "user", "content": parts}],
                "max_tokens": max_tokens, "temperature": 0, **extra}

    def diagram_part(self):
        return data_url(self.diagram, "sample-diagram.png")

    def logo_part(self):
        return data_url(self.logo, "sample-logo-rgba.png")

    def complete(self, payload) -> dict:
        status, body = self.client.call("POST", "/v1/chat/completions", payload)
        result = {"status": status, "body": body}
        if status == 200:
            document = json.loads(body)
            choice = document["choices"][0]
            result.update(content=choice["message"].get("content") or "",
                          finish_reason=choice.get("finish_reason"), usage=document.get("usage") or {})
        return result

    def ready_now(self) -> bool:
        try:
            return self.client.call("GET", "/ready")[0] == 200
        except OSError:
            return False

    # Bookkeeping ------------------------------------------------------------
    def record(self, name, summary, action):
        entry = {"name": name, "request": summary, "http_status": None, "pass": False, "seconds": None,
                 "reason": ""}
        started = time.monotonic()
        try:
            details = action(entry) or {}
            entry.update(details)
            entry["pass"] = True
            entry["reason"] = entry["reason"] or "ok"
        except Failed as failure:
            entry["reason"] = str(failure)
        except (OSError, ValueError, KeyError, IndexError, TypeError, http.client.HTTPException) as error:
            entry["reason"] = f"{type(error).__name__}: {error}"
        entry["seconds"] = round(time.monotonic() - started, 3)
        self.report["checks"].append(entry)
        self.save()
        print(f"{'pass' if entry['pass'] else 'FAIL'} {name}: {entry['reason']}", flush=True)
        return entry["pass"]

    @staticmethod
    def require(condition, reason):
        if not condition:
            raise Failed(reason)

    def generation(self, entry, payload, name=None):
        result = self.complete(payload)
        entry["http_status"] = result["status"]
        self.require(result["status"] == 200,
                     f"HTTP {result['status']}: {result['body'][:300].decode('utf-8', 'replace')}")
        entry.update(finish_reason=result["finish_reason"], usage=result["usage"],
                     content_chars=len(result["content"]), content_sha256=sha256(result["content"]))
        if name:
            self.results[name] = result
        return result

    def same_as(self, name, content, what):
        expected = self.results[name]["content"]
        if content != expected:
            index = next((i for i, (a, b) in enumerate(zip(content, expected)) if a != b),
                         min(len(content), len(expected)))
            raise Failed(f"{what} differs from {name} at character {index} "
                         f"({len(content)} vs {len(expected)} characters)")

    # Checks -----------------------------------------------------------------
    def check_ready(self, entry):
        for path in ("/health", "/ready", "/v1/models"):
            status, body = self.client.call("GET", path)
            entry["http_status"] = status
            self.require(status == 200, f"GET {path}: HTTP {status}")
        ids = [row.get("id") for row in json.loads(body).get("data", [])]
        entry["models"] = ids
        self.require(self.served in ids, f"{self.served} is not listed by /v1/models: {ids}")

    def check_basic(self, entry):
        result = self.generation(entry, self.chat([self.diagram_part()]), "basic")
        content = result["content"]
        self.require(content.startswith("<svg"), f"content starts with {content[:20]!r}")
        self.require("</svg>" in content, "content has no </svg>")
        try:
            ElementTree.fromstring(content)
        except ElementTree.ParseError as error:
            raise Failed(f"content is not XML: {error}") from error
        self.require(result["finish_reason"] == "stop", f"finish_reason {result['finish_reason']}")
        self.require(result["usage"].get("prompt_tokens") == PROMPT_TOKENS,
                     f"usage.prompt_tokens {result['usage'].get('prompt_tokens')}, expected {PROMPT_TOKENS}")

    def check_prompt_text(self, entry):
        result = self.generation(entry, self.chat([self.diagram_part()], "<image> SVG:"))
        self.same_as("basic", result["content"], "content")

    def check_repeat(self, entry):
        result = self.generation(entry, self.chat([self.diagram_part()]))
        self.same_as("basic", result["content"], "content")
        first = next(c for c in self.report["checks"] if c["name"] == "basic")
        entry["basic_seconds"] = first["seconds"]

    def check_stream(self, entry):
        payload = self.chat([self.diagram_part()], stream=True, stream_options={"include_usage": True})
        result = self.client.stream(payload)
        entry.update(http_status=result["status"], deltas=result["deltas"], usage=result["usage"],
                     finish_reason=result["finish_reason"])
        self.require(result["status"] == 200, f"HTTP {result['status']}: {result['errors']}")
        self.require(not result["errors"], f"error events: {result['errors']}")
        self.same_as("basic", result["content"], "concatenated deltas")
        self.require(result["done"], "no [DONE]")
        self.require(result["usage"] is not None, "no usage")
        self.require(result["finish_reason"] == "stop", f"finish_reason {result['finish_reason']}")

    def check_max_tokens(self, entry):
        result = self.generation(entry, self.chat([self.diagram_part()], max_tokens=16))
        self.require(result["finish_reason"] == "length", f"finish_reason {result['finish_reason']}")
        self.require(result["usage"].get("completion_tokens") == 16,
                     f"usage.completion_tokens {result['usage'].get('completion_tokens')}")
        content = result["content"]
        if self.results["basic"]["content"].startswith(content):
            entry["prefix_of"] = "basic"
            return
        self.require(self.args.expect_raw is not None and ">" not in content,
                     "not a prefix of basic")
        raw = self.args.expect_raw.read_text(encoding="utf-8")
        self.require(content.startswith("<svg") and raw.startswith(content),
                     "cut inside the root tag, but not a prefix of the raw text")
        entry["prefix_of"] = "raw text (cut inside the root tag)"

    def check_alpha(self, entry):
        result = self.generation(entry, self.chat([self.logo_part()]), "alpha")
        content = result["content"]
        try:
            ElementTree.fromstring(content)
            entry["xml_valid"] = True
        except ElementTree.ParseError:
            entry["xml_valid"] = False
        self.require(content.startswith("<svg"), f"content starts with {content[:20]!r}")

    def rejection(self, name, path, payload):
        def action(entry):
            status, body = self.client.call("POST", path, payload)
            entry["http_status"] = status
            text = body.decode("utf-8", "replace")
            entry["body"] = text[:500]
            self.require(400 <= status < 500, f"HTTP {status}, expected 4xx: {text[:200]}")
            try:
                found = list(strings(json.loads(text)))
            except ValueError:
                found = []
            self.require(any(MESSAGES[name] in s for s in [text, *found]),
                         f"the body does not carry {MESSAGES[name]!r}")
            self.require(self.ready_now(), "/ready is not 200 afterwards")
        return action

    def check_isolation(self, entry):
        payloads = {"basic": self.chat([self.diagram_part()]), "alpha": self.chat([self.logo_part()])}
        results, barrier = {}, threading.Barrier(len(payloads))

        def worker(name):
            barrier.wait()
            try:
                results[name] = self.complete(payloads[name])
            except (OSError, http.client.HTTPException) as error:
                results[name] = {"status": None, "error": repr(error)}
        threads = [threading.Thread(target=worker, args=(name,)) for name in payloads]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        entry["http_status"] = [results[name]["status"] for name in payloads]
        for name in payloads:
            self.require(results[name]["status"] == 200, f"{name}: {results[name]}")
            self.same_as(name, results[name]["content"], f"concurrent {name}")

    def check_cancel(self, entry):
        payload = self.chat([self.diagram_part()], stream=True)
        result = self.client.stream(payload, close_after=20)
        entry.update(http_status=result["status"], deltas_before_close=result["deltas"])
        self.require(result["status"] == 200, f"HTTP {result['status']}")
        self.require(result["closed_early"], "the stream finished before 20 deltas; nothing was cancelled")
        deadline = time.monotonic() + 30
        while not self.ready_now():
            self.require(time.monotonic() < deadline, "/ready not 200 within 30 s of the close")
            time.sleep(0.5)
        entry["ready_after_seconds"] = round(30 - (deadline - time.monotonic()), 3)
        after = self.complete(self.chat([self.diagram_part()]))
        self.require(after["status"] == 200, f"basic after cancel: HTTP {after['status']}")
        self.same_as("basic", after["content"], "basic after cancel")

    def check_seeded(self, entry):
        payload = self.chat([self.diagram_part()], max_tokens=512, temperature=0.7, seed=1)
        first = self.generation(entry, payload)
        second = self.complete(payload)
        self.require(second["status"] == 200, f"second request: HTTP {second['status']}")
        self.require(first["content"] == second["content"], "the two seeded outputs differ")

    def check_context_limit(self, entry):
        limit = self.args.context - PROMPT_TOKENS
        path = self.args.context_image or self.args.fixtures / "sample-diagram.png"
        result = self.generation(entry, self.chat([data_url(path.read_bytes(), path.name)], max_tokens=30000))
        tokens = result["usage"].get("completion_tokens")
        entry["limit"] = limit
        self.require(result["finish_reason"] == "length",
                     f"finish_reason {result['finish_reason']} after {tokens} tokens (limit {limit}); "
                     "an output that ends before the context fills shows nothing: use --context-image "
                     "or a smaller --context")
        self.require(isinstance(tokens, int) and 0 < tokens <= limit, f"{tokens} completion tokens, limit {limit}")
        self.require(self.ready_now(), "/ready is not 200 afterwards")

    def check_extra(self, entry):
        image = self.args.extra_image.read_bytes()
        expected = self.args.expect_text.read_text(encoding="utf-8").strip()
        payload = self.chat([data_url(image, self.args.extra_image.name)],
                            max_tokens=self.args.context - PROMPT_TOKENS)
        result = self.generation(entry, payload)
        content = result["content"].strip()
        if content != expected:
            index = next((i for i, (a, b) in enumerate(zip(content, expected)) if a != b),
                         min(len(content), len(expected)))
            note = "; the expected text ends with the EOS text" if expected.endswith(EOS_TEXT) else ""
            raise Failed(f"differs at character {index} ({len(content)} vs {len(expected)} characters){note}")

    def check_canvas(self, entry):
        expected = self.args.expect_canvas.read_text(encoding="utf-8")
        entry.update(expected_sha256=sha256(expected), svg_canvas=self.args.svg_canvas)
        self.same_text(self.results["basic"]["content"], expected, "basic content")

    def check_canvas_cut(self, entry):
        raw = self.args.expect_raw.read_text(encoding="utf-8")
        result = self.generation(entry, self.chat([self.diagram_part()], max_tokens=CUT_TOKENS))
        content = result["content"]
        entry["content"] = content
        self.require(result["finish_reason"] == "length", f"finish_reason {result['finish_reason']}")
        self.require(result["usage"].get("completion_tokens") == CUT_TOKENS,
                     f"usage.completion_tokens {result['usage'].get('completion_tokens')}")
        self.require(content.startswith("<svg"), f"content starts with {content[:20]!r}")
        self.require(">" not in content, "the cut is not inside the root tag")
        self.require(raw.startswith(content), "not a prefix of the raw text")

    @staticmethod
    def same_text(content, expected, what):
        if content != expected:
            index = next((i for i, (a, b) in enumerate(zip(content, expected)) if a != b),
                         min(len(content), len(expected)))
            raise Failed(f"{what} differs from the expected text at character {index} "
                         f"({len(content)} vs {len(expected)} characters)")

    def run(self, selected: list[str]) -> bool:
        summaries = {
            "ready": "GET /health, /ready, /v1/models",
            "basic": "diagram, no text, max_tokens 4096, temperature 0",
            "prompt_text": "diagram, text '<image> SVG:'",
            "repeat": "basic again",
            "stream": "basic, stream with include_usage",
            "max_tokens": "diagram, max_tokens 16",
            "alpha": "sample-logo-rgba.png",
            "isolation": "diagram and logo concurrently",
            "cancel": "diagram streamed, closed after 20 deltas, then basic",
            "seeded": "diagram, temperature 0.7, seed 1, max_tokens 512, twice",
            "context_limit": f"max_tokens 30000 at --context {self.args.context}",
            "extra": f"{self.args.extra_image}, compared with {self.args.expect_text}",
            "canvas": f"basic's content compared with {self.args.expect_canvas}",
            "canvas_cut": f"diagram, max_tokens {CUT_TOKENS}, compared with {self.args.expect_raw}",
        }
        tools = [{"type": "function", "function": {"name": "echo", "description": "Echo the input",
                  "parameters": {"type": "object", "properties": {"value": {"type": "string"}},
                                 "required": ["value"]}}}]
        rejections = {
            "reject_no_image": ("user text '<image> SVG:' without an image", "/v1/chat/completions",
                                {"model": self.served, "max_tokens": 16,
                                 "messages": [{"role": "user", "content": "<image> SVG:"}]}),
            "reject_two_images": ("diagram and logo in one message", "/v1/chat/completions",
                                  self.chat([self.diagram_part(), self.logo_part()], max_tokens=16)),
            "reject_system": ("a system message before the user's image", "/v1/chat/completions",
                              self.chat([self.diagram_part()], max_tokens=16,
                                        before=[{"role": "system", "content": "You draw SVG."}])),
            "reject_text": ("diagram with the text 'Describe this image.'", "/v1/chat/completions",
                            self.chat([self.diagram_part()], "Describe this image.", max_tokens=16)),
            "reject_tools": ("diagram with one function tool", "/v1/chat/completions",
                             self.chat([self.diagram_part()], max_tokens=16, tools=tools)),
            "reject_bad_image": ("a data URL whose bytes are no image", "/v1/chat/completions",
                                 self.chat([data_url(b"this is not an image", "x.png")], max_tokens=16)),
            "reject_completion": ("/v1/completions with the prompt '<image> SVG:'", "/v1/completions",
                                  {"model": self.served, "prompt": "<image> SVG:", "max_tokens": 16}),
        }
        passed = True
        for name in selected:
            if name in rejections:
                summary, path, payload = rejections[name]
                passed &= self.record(name, summary, self.rejection(name, path, payload))
            else:
                passed &= self.record(name, summaries[name], getattr(self, "check_" + name))
        return passed


def port_free(port: int) -> bool:
    # SO_REUSEADDR: the previous server's closed connections stay in TIME_WAIT for
    # up to 60 s and would otherwise make a free port look taken; a listener
    # still makes the bind fail.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind(("127.0.0.1", port))
        except OSError:
            return False
    return True


def select(args) -> list[str]:
    if args.only:
        wanted = [name.strip() for name in args.only.split(",") if name.strip()]
        unknown = [name for name in wanted if name not in CHECKS]
        if unknown:
            refuse(f"unknown checks {unknown}; known: {', '.join(CHECKS)}")
    else:
        wanted = [name for name in CHECKS if name not in ON_REQUEST]
    for name, given, flags in (("extra", args.extra_image, "--extra-image and --expect-text"),
                               ("canvas", args.expect_canvas, "--expect-canvas"),
                               ("canvas_cut", args.expect_raw, "--expect-raw")):
        if given and name not in wanted:
            wanted.append(name)
        if name in wanted and not given:
            refuse(f"the {name} check needs {flags}")
    closure = {"ready", *wanted}
    for name in list(closure):
        closure.update(NEEDS.get(name, []))
    return [name for name in CHECKS if name in closure]


def expect_start_failure(args, child, client, started, entry):
    """Waits for the child to exit; fails if it becomes ready or exits 0."""
    while child.poll() is None:
        try:
            ready = client.call("GET", "/ready")[0] == 200
        except OSError:
            ready = False
        if ready:
            raise Failed("the server became ready")
        if time.monotonic() - started > args.ready_timeout:
            raise Failed(f"the server neither failed nor became ready within {args.ready_timeout:.0f} s")
        time.sleep(0.5)
    entry["server_exit_status"] = child.returncode
    log_text = (args.out / "server.log").read_bytes().decode("utf-8", "replace")
    entry["log_tail"] = log_text[-1000:]
    if child.returncode == 0:
        raise Failed("the server exited with status 0")
    if args.expect_start_failure not in log_text:
        raise Failed(f"server.log does not contain {args.expect_start_failure!r}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gufo-bin", type=Path)
    parser.add_argument("--extensions-dir", type=Path)
    parser.add_argument("--model", help="model directory or installed model id")
    parser.add_argument("--served-name", default="unlimited-svg", help="--served-model-name for the server")
    parser.add_argument("--port", type=int, default=18741)
    parser.add_argument("--context", type=int, default=8192)
    parser.add_argument("--sessions", type=int, default=2)
    parser.add_argument("--fixtures", type=Path, default=Path(__file__).resolve().parent.parent / "tests" / "fixtures",
                        help="directory with sample-diagram.png and sample-logo-rgba.png")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--only", help="comma-separated checks")
    parser.add_argument("--extra-image", type=Path)
    parser.add_argument("--expect-text", type=Path)
    parser.add_argument("--context-image", type=Path, help="image for context_limit (default: the diagram)")
    parser.add_argument("--svg-canvas", help="pass --svg-canvas MODE to the server")
    parser.add_argument("--svg-precision", help="pass --svg-precision MODE to the server")
    parser.add_argument("--svg-loop-guard", help="pass --svg-loop-guard MODE to the server")
    parser.add_argument("--expect-canvas", type=Path, help="expected content of basic (canvas check)")
    parser.add_argument("--expect-raw", type=Path, help="the probe's raw text for the diagram (canvas_cut)")
    parser.add_argument("--expect-start-failure", metavar="TEXT",
                        help="expect the server to fail at start with TEXT in its log; run no checks")
    parser.add_argument("--base-url", help="use a running server at http://127.0.0.1:PORT instead of starting one")
    parser.add_argument("--timeout", type=float, default=900, help="seconds per request")
    parser.add_argument("--ready-timeout", type=float, default=300)
    args = parser.parse_args()

    if bool(args.extra_image) != bool(args.expect_text):
        refuse("--extra-image and --expect-text go together")
    selected = [] if args.expect_start_failure else select(args)
    if args.base_url:
        url = urllib.parse.urlsplit(args.base_url)
        if url.scheme != "http" or url.hostname != "127.0.0.1" or url.port is None or url.path not in ("", "/"):
            refuse("--base-url must be http://127.0.0.1:PORT")
        port = url.port
        if args.svg_canvas or args.svg_precision or args.svg_loop_guard or args.expect_start_failure:
            refuse("--svg-canvas, --svg-precision, --svg-loop-guard and --expect-start-failure apply to a "
                   "server this script starts")
    else:
        missing = [flag for flag, value in (("--gufo-bin", args.gufo_bin), ("--extensions-dir", args.extensions_dir),
                                             ("--model", args.model)) if not value]
        if missing:
            refuse(f"{', '.join(missing)} required unless --base-url is given")
        port = args.port
    if port == LIVE_PORT or not 1024 <= port <= 65535:
        refuse(f"port {port}: use a private port, never {LIVE_PORT}")
    if not args.base_url and not port_free(port):
        refuse(f"port {port} on 127.0.0.1 is in use")
    if args.out.exists() and any(args.out.iterdir()):
        refuse(f"non-empty output directory {args.out}")
    args.out.mkdir(parents=True, exist_ok=True)

    report = {"schema": "unlimited-svg.serving-check.v1", "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
              "launched": not args.base_url, "port": port, "served_model_name": args.served_name,
              "context": args.context, "sessions": args.sessions, "svg_canvas": args.svg_canvas,
              "svg_precision": args.svg_precision, "svg_loop_guard": args.svg_loop_guard,
              "selected": selected, "checks": []}
    if not args.base_url:
        report["gufo_bin"] = str(args.gufo_bin)
        report["gufo_bin_sha256"] = hashlib.sha256(args.gufo_bin.read_bytes()).hexdigest()
        report["model"] = args.model
    lock = threading.Lock()

    def save():
        with lock:
            temporary = args.out / "serving-check.json.tmp"
            temporary.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
            temporary.replace(args.out / "serving-check.json")

    client = Client(port, args.timeout)
    run = Run(args, client, args.served_name, report, save)  # reads the fixtures before any launch
    child = None
    log = None
    passed = False
    try:
        if not args.base_url:
            command = [str(args.gufo_bin), "serve", "llm", "--model", str(args.model),
                       "--served-model-name", args.served_name, "--host", "127.0.0.1", "--port", str(port),
                       "--sessions", str(args.sessions), "--context", str(args.context)]
            for flag, value in (("--svg-canvas", args.svg_canvas), ("--svg-precision", args.svg_precision),
                                ("--svg-loop-guard", args.svg_loop_guard)):
                if value is not None:
                    command += [flag, value]
            report["command"] = command
            environment = dict(os.environ, GUFO_EXTENSIONS_DIR=str(args.extensions_dir.resolve()))
            log = open(args.out / "server.log", "wb")
            child = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                     env=environment)
            report["server_pid"] = child.pid
            started = time.monotonic()
            if args.expect_start_failure:
                options = " ".join(f"{flag} {value}" for flag, value in (
                    ("--svg-canvas", args.svg_canvas), ("--svg-precision", args.svg_precision),
                    ("--svg-loop-guard", args.svg_loop_guard)) if value is not None)
                passed = run.record("start_failure", f"server with {options}",
                                    lambda entry: expect_start_failure(args, child, client, started, entry))
                return_now = True
            else:
                return_now = False
            while not return_now:
                if child.poll() is not None:
                    raise Failed(f"the server exited with status {child.returncode} before /ready; "
                                 f"see {args.out / 'server.log'}")
                try:
                    if client.call("GET", "/ready")[0] == 200:
                        break
                except OSError:
                    pass
                if time.monotonic() - started > args.ready_timeout:
                    raise Failed(f"/ready not 200 within {args.ready_timeout:.0f} s")
                time.sleep(1)
            if not return_now:
                report["ready_seconds"] = round(time.monotonic() - started, 3)
        save()
        if not args.expect_start_failure:
            passed = run.run(selected)
    except Failed as failure:
        report["error"] = str(failure)
        print(f"FAIL {failure}", file=sys.stderr)
    finally:
        if child is not None:
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
            report["server_exit_status"] = child.returncode
        if log is not None:
            log.close()
        report["passed"] = passed
        report["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        save()
    failed = [entry["name"] for entry in report["checks"] if not entry["pass"]]
    print(json.dumps({"passed": passed, "failed": failed, "report": str(args.out / "serving-check.json")}))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
