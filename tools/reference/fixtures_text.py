#!/usr/bin/env python3
"""Python twin of the detokenizer (src/unlimited_svg/detokenizer.cpp, plan 3.7).

  fixtures_text.py verify --tokenizer TOKENIZER.json [--seed N] [--sequences N]
      Cross-check the twin against Hugging Face tokenizers
      (Tokenizer.from_file(...).decode(ids, skip_special_tokens=False)) in three
      groups: every single id whose piece is valid UTF-8 on its own; random id
      sequences (fixed seed) whose concatenated pieces are valid UTF-8; the
      hand-picked ids of plan section 2. A fourth, informational group compares
      every id with lossy UTF-8 replacement. Exits 1 on any mismatch in the
      three groups. Needs `tokenizers`; run it with the reference interpreter.

  fixtures_text.py write --tokenizer TOKENIZER.json --out detokenizer_cases.json
      Writes the C++ test's fixture: about 40 id sequences with their expected
      bytes in hex, and all_pieces_sha256, the SHA-256 over, for id 0..129279
      in order, the 4-byte little-endian piece length then the piece bytes.
      Standard library only; the output is byte-identical on every run.

The twin is the rule of plan 3.7, written independently of the C++: the token
string of an id is its added token's content if it has one, else its
vocabulary entry, else nothing; the piece is the ByteLevel-mapped bytes when
every code point is in the ByteLevel alphabet, else the string's UTF-8.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import struct
import sys
from pathlib import Path

VOCABULARY = 129280
BASE_VOCABULARY = 128000
HIGHEST_ADDED_ID = 128826
SEED = 20261209
KNOWN = {
    0: "<｜begin▁of▁sentence｜>",
    1: "<｜end▁of▁sentence｜>",
    128815: "<image>",
    125430: "ĠSVG",
    28: ":",
    127993: "<svg",
}
# Plan P2 acceptance: these exact expectations must be in the fixture.
HAND_PICKED = {
    127993: b"<svg",
    127986: b"</svg>",
    125430: b" SVG",
    28: b":",
    125061: b' repeatCount="',
    76415: b".99",
    129000: b"",
}


def byte_level_inverse() -> dict[str, int]:
    """GPT-2's alphabet, inverted: code point -> byte."""
    printable = set(range(0x21, 0x7F)) | set(range(0xA1, 0xAD)) | set(range(0xAE, 0x100))
    inverse, remapped = {}, 0
    for byte in range(256):
        if byte in printable:
            code_point = byte
        else:
            code_point = 0x100 + remapped
            remapped += 1
        inverse[chr(code_point)] = byte
    return inverse


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def token_strings(tokenizer: dict) -> list[str | None]:
    """The token string per id, with the contract checks of plan 3.7."""
    model, decoder = tokenizer.get("model", {}), tokenizer.get("decoder") or {}
    if model.get("type") != "BPE":
        raise SystemExit("contract: model.type is not BPE")
    if decoder.get("type") != "ByteLevel":
        raise SystemExit("contract: decoder.type is not ByteLevel")
    vocab = model["vocab"]
    if len(vocab) != BASE_VOCABULARY:
        raise SystemExit(f"contract: model.vocab has {len(vocab)} entries")
    strings: list[str | None] = [None] * VOCABULARY
    for token, index in vocab.items():
        if not isinstance(index, int) or not 0 <= index < VOCABULARY or strings[index] is not None:
            raise SystemExit(f"contract: bad or repeated vocabulary id {index!r}")
        strings[index] = token
    seen, highest = set(), 0
    for entry in tokenizer["added_tokens"]:
        index = entry["id"]
        if not isinstance(index, int) or not 0 <= index < VOCABULARY or index in seen:
            raise SystemExit(f"contract: bad or repeated added id {index!r}")
        seen.add(index)
        strings[index] = entry["content"]
        highest = max(highest, index)
    if highest != HIGHEST_ADDED_ID:
        raise SystemExit(f"contract: highest added id is {highest}")
    for index, text in KNOWN.items():
        if strings[index] != text:
            raise SystemExit(f"contract: id {index} is {strings[index]!r}, expected {text!r}")
    for index, text in enumerate(strings):
        if text is not None:
            text.encode("utf-8")  # raises on lone surrogates, as the C++ rejects them
    return strings


def pieces(tokenizer: dict) -> list[bytes]:
    inverse = byte_level_inverse()
    result = []
    for text in token_strings(tokenizer):
        if text is None:
            result.append(b"")
        elif all(c in inverse for c in text):
            result.append(bytes(inverse[c] for c in text))
        else:
            result.append(text.encode("utf-8"))
    return result


def all_pieces_sha256(table: list[bytes]) -> str:
    digest = hashlib.sha256()
    for piece in table:
        digest.update(struct.pack("<I", len(piece)))
        digest.update(piece)
    return digest.hexdigest()


def valid_utf8(data: bytes) -> bool:
    try:
        data.decode("utf-8")
        return True
    except UnicodeDecodeError:
        return False


def random_sequences(table: list[bytes], count: int, seed: int) -> tuple[list[list[int]], int]:
    """`count` sequences of 1 to 64 ids whose concatenated pieces are valid UTF-8."""
    rng = random.Random(seed)
    sequences, skipped = [], 0
    while len(sequences) < count:
        ids = [rng.randrange(VOCABULARY) for _ in range(rng.randint(1, 64))]
        if valid_utf8(b"".join(table[i] for i in ids)):
            sequences.append(ids)
        else:
            skipped += 1
    return sequences, skipped


def single_byte_ids(tokenizer: dict) -> dict[int, int]:
    """byte -> id of the base vocabulary entry that is that byte's one character."""
    inverse = byte_level_inverse()
    vocab = tokenizer["model"]["vocab"]
    return {byte: vocab[char] for char, byte in inverse.items() if char in vocab}


def hand_sequences(tokenizer: dict) -> list[tuple[str, list[int]]]:
    singles = [(f"id {i}", [i]) for i in
               (127993, 127986, 125430, 28, 125061, 76415, 129000, 0, 1, 128815,
                128826, 127999, 128000, 129279)]
    by_byte = single_byte_ids(tokenizer)
    split = []
    for label, text in (("two-byte character split across tokens", "é"),
                        ("three-byte character split across tokens", "中"),
                        ("four-byte character split across tokens", "\U0001F600")):
        split.append((label, [by_byte[b] for b in text.encode("utf-8")]))
    return singles + split + [
        ("prompt tail", [125430, 28]),
        ("svg open then close", [127993, 127986]),
        ("unassigned id between tokens", [127993, 129000, 127986]),
        ("end of sentence after text", [127993, 1]),
        ("raw-space token after svg", [127993, 125061]),
        ("byte tokens spelling a word", [by_byte[b] for b in b"path"]),
    ]


def verify(args) -> int:
    from tokenizers import Tokenizer  # the reference interpreter has 0.20.3
    import tokenizers

    tokenizer = load(args.tokenizer)
    table = pieces(tokenizer)
    hf = Tokenizer.from_file(str(args.tokenizer))

    def decode(ids):
        return hf.decode(ids, skip_special_tokens=False)

    report = {"tokenizers": tokenizers.__version__,
              "tokenizer_sha256": hashlib.sha256(args.tokenizer.read_bytes()).hexdigest(),
              "all_pieces_sha256": all_pieces_sha256(table)}
    failures = 0

    def group(name, cases, lossy=False):
        nonlocal failures
        compared, mismatched, examples = 0, 0, []
        for ids in cases:
            ours = b"".join(table[i] for i in ids)
            expected = ours.decode("utf-8", "replace") if lossy else ours.decode("utf-8")
            theirs = decode(ids)
            compared += 1
            if theirs != expected:
                mismatched += 1
                if len(examples) < 5:
                    examples.append({"ids": ids[:16], "ours": expected[:60], "theirs": theirs[:60]})
        report[name] = {"compared": compared, "mismatched": mismatched, "examples": examples}
        if not lossy:
            failures += mismatched

    singles = [[i] for i in range(VOCABULARY) if valid_utf8(table[i])]
    report["single_ids_not_valid_utf8_alone"] = VOCABULARY - len(singles)
    group("single", singles)
    sequences, skipped = random_sequences(table, args.sequences, args.seed)
    report["random_seed"] = args.seed
    report["random_skipped_invalid_utf8"] = skipped
    group("random", sequences)
    group("hand_picked", [ids for _, ids in hand_sequences(tokenizer)])
    group("all_ids_lossy_informational", [[i] for i in range(VOCABULARY)], lossy=True)
    for index, expected in HAND_PICKED.items():
        if table[index] != expected:
            failures += 1
            report.setdefault("hand_picked_expectations_failed", []).append(index)
    report["status"] = "pass" if failures == 0 else "fail"
    print(json.dumps(report, indent=1, ensure_ascii=False))
    return 0 if failures == 0 else 1


def write(args) -> int:
    tokenizer = load(args.tokenizer)
    table = pieces(tokenizer)
    for index, expected in HAND_PICKED.items():
        if table[index] != expected:
            raise SystemExit(f"id {index} decodes to {table[index]!r}, expected {expected!r}")
    cases = []
    for name, ids in hand_sequences(tokenizer):
        cases.append({"name": name, "ids": ids})
    sequences, _ = random_sequences(table, 24, args.seed)
    for n, ids in enumerate(sequences):
        cases.append({"name": f"random {n}", "ids": ids})
    for case in cases:
        data = b"".join(table[i] for i in case["ids"])
        case["hex"] = data.hex()
        if valid_utf8(data):
            case["text"] = data.decode("utf-8")
    document = {
        "schema": "unlimited-svg.detokenizer-cases.v1",
        "generator": "tools/reference/fixtures_text.py write",
        "tokenizer_sha256": hashlib.sha256(args.tokenizer.read_bytes()).hexdigest(),
        "vocabulary": VOCABULARY,
        "all_pieces_sha256": all_pieces_sha256(table),
        "random_seed": args.seed,
        "cases": cases,
    }
    args.out.write_text(json.dumps(document, indent=1, ensure_ascii=True) + "\n", encoding="ascii")
    print(f"wrote {args.out}: {len(cases)} cases, all_pieces_sha256 {document['all_pieces_sha256']}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("verify", help="cross-check the twin against Hugging Face tokenizers")
    check.add_argument("--tokenizer", type=Path, required=True)
    check.add_argument("--seed", type=int, default=SEED)
    check.add_argument("--sequences", type=int, default=2000)
    out = commands.add_parser("write", help="write detokenizer_cases.json")
    out.add_argument("--tokenizer", type=Path, required=True)
    out.add_argument("--out", type=Path, required=True)
    out.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    return verify(args) if args.command == "verify" else write(args)


if __name__ == "__main__":
    sys.exit(main())
