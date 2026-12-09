#!/usr/bin/env python3
"""Python twin of the output canvas (src/unlimited_svg/svg_canvas.cpp, plan 12 A2).

The network always draws on a 1024x1024 canvas, the padded 2048 square at half
scale. The "source" canvas rewrites only the root <svg ...> tag so that the
drawing comes back in the input image's own size; "model" leaves the text
alone. Standard library only.

  svg_canvas.py map RAW.txt --box W H X Y CW CH [--canvas source|model]
  svg_canvas.py map RAW.txt --source W H [--canvas source|model]
      Print the mapped text (bytes, unchanged apart from the root tag). With
      --box the six numbers are the source size and the content box in pixels
      of the 2048 canvas; with --source the box is computed from the source
      size the way Pillow's ImageOps.pad(image, (2048, 2048)) places it.

  svg_canvas.py box W H
      Print the box for a source of W x H pixels and the resulting viewBox.

  svg_canvas.py fixture --out tests/fixtures/svg_canvas_cases.json
  svg_canvas.py fixture --check tests/fixtures/svg_canvas_cases.json
      Write (or compare with) the C++ test's fixture. Every case is first run
      here fed whole, byte by byte and in the fixture's uneven chunk patterns,
      and must give the same result each time. The output is byte-identical on
      every run.

The rules restate plan section 12 A2 independently of the C++, with one
reading made explicit: the root tag is rewritten only if it ends within the
first 2048 bytes of the text (leading whitespace included), so the result does
not depend on how the text is split into pieces.
"""
from __future__ import annotations

import argparse
import decimal
import json
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

SIDE = 2048  # the padded square (kImageSide)
MAX_ROOT_TAG_BYTES = 2048  # kMaxRootTagBytes
MODEL_VIEW_BOX = (0, 0, SIDE // 2, SIDE // 2)
CHUNK_PATTERNS = ([3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5], [1000, 1, 1047, 2, 3000])
MODE_ERROR = "unlimited-svg: --svg-canvas must be source or model"

SPACE = b" \t\r\n"
# Python's \s also matches \f and \v, which the plan does not count as space.
WS = rb"[ \t\r\n]"
# The tag from "<svg" to the first '>' outside quotes. The alternatives start
# with different bytes, so the match is linear and stops at that '>'.
TAG_END = re.compile(rb"<svg(?:[^\"'>]|\"[^\"]*\"|'[^']*')*>")
ATTRIBUTE = re.compile(
    WS + rb"+([A-Za-z0-9_:.\-\x80-\xff]+)" + WS + rb"*=" + WS +
    rb"*(?:\"([^\"]*)\"|'([^']*)')")
CLOSING = re.compile(WS + rb"*(/?>)\Z")
# An SVG number: sign, integer digits with an optional fraction (or a fraction
# alone), optional exponent.
NUMBER = re.compile(rb"([+-]?)(?:([0-9]+)(?:\.([0-9]*))?|\.([0-9]+))(?:[eE]([+-]?[0-9]+))?")


@dataclass(frozen=True)
class CanvasBox:
    source_width: int
    source_height: int
    content_x: int
    content_y: int
    content_width: int
    content_height: int


def parse_canvas_mode(value: str) -> str:
    if value in ("source", "model"):
        return value
    raise ValueError(MODE_ERROR)


def format_half(pixels: int) -> str:
    whole, odd = divmod(pixels, 2)
    return f"{whole}.5" if odd else f"{whole}"


def box_for_source(width: int, height: int) -> CanvasBox:
    """The box ImageOps.pad(image, (2048, 2048)) gives a width x height image.

    Pillow 12.3.0 ImageOps.contain: the long side becomes 2048 and the short
    side round(short / long * 2048) (Python round: half to even). ImageOps.pad
    then pastes at round((2048 - side) * 0.5) on the short axis. Plan 3.1 keeps
    a side of at least 1 where Pillow would refuse the resize.
    """
    if width < 1 or height < 1:
        raise ValueError("the source size must be positive")
    im_ratio = width / height
    new_width, new_height = SIDE, SIDE
    if im_ratio != SIDE / SIDE:
        if im_ratio > SIDE / SIDE:
            new_height = max(1, round(height / width * SIDE))
        else:
            new_width = max(1, round(width / height * SIDE))
    x = round((SIDE - new_width) * 0.5) if new_width != SIDE else 0
    y = round((SIDE - new_height) * 0.5) if new_height != SIDE else 0
    return CanvasBox(width, height, x, y, new_width, new_height)


def check_box(box: CanvasBox) -> None:
    sizes = (box.source_width, box.source_height, box.content_width, box.content_height)
    if (min(sizes) < 1 or box.content_x < 0 or box.content_y < 0 or
            box.content_x + box.content_width > SIDE or
            box.content_y + box.content_height > SIDE):
        raise ValueError("unlimited-svg: the canvas box must be non-empty and lie "
                         "inside the 2048x2048 canvas")


def number_equals(token: bytes, target: int) -> bool:
    """True when `token` is an SVG number whose value is exactly `target`.

    Exact on the decimal digits: decimal.Decimal would do, but it refuses
    exponents past about 10**18 (0e999999999999999999999 is a valid zero).
    """
    match = NUMBER.fullmatch(token)
    if not match:
        return False
    sign, integer, fraction, fraction_only, exponent = match.groups()
    fraction = fraction if fraction is not None else (fraction_only or b"")
    digits = ((integer or b"") + fraction).lstrip(b"0")
    if not digits:
        return target == 0
    if sign == b"-" or target == 0:
        return False
    significant = digits.rstrip(b"0")
    power = (int(exponent or b"0") - len(fraction) +
             len(digits) - len(significant))
    target_digits = str(target).encode()
    target_significant = target_digits.rstrip(b"0")
    return (significant == target_significant and
            power == len(target_digits) - len(target_significant))


def is_model_view_box(value: bytes) -> bool:
    tokens = [t for t in re.split(rb"[ \t\r\n,]+", value) if t]
    return (len(tokens) == len(MODEL_VIEW_BOX) and
            all(number_equals(t, v) for t, v in zip(tokens, MODEL_VIEW_BOX)))


def rewrite_root_tag(tag: bytes, box: CanvasBox) -> bytes | None:
    """The rewritten root tag, or None when the tag must be left alone."""
    check_box(box)
    if not tag.startswith(b"<svg"):
        return None
    attributes = []  # (name, value start, value end)
    pos = 4
    while True:
        closing = CLOSING.match(tag, pos)
        if closing:
            close = closing.start(1)
            break
        match = ATTRIBUTE.match(tag, pos)
        if not match:
            return None
        group = 2 if match.group(2) is not None else 3
        attributes.append((match.group(1), match.start(group), match.end(group)))
        pos = match.end()
    found = {}
    for name, start, end in attributes:
        if name in (b"viewBox", b"width", b"height"):
            if name in found:
                return None
            found[name] = (start, end)
    if b"viewBox" not in found:
        return None
    start, end = found[b"viewBox"]
    if not is_model_view_box(tag[start:end]):
        return None
    view_box = " ".join(format_half(v) for v in (
        box.content_x, box.content_y, box.content_width, box.content_height))
    replacements = {b"viewBox": view_box.encode(),
                    b"width": str(box.source_width).encode(),
                    b"height": str(box.source_height).encode()}
    edits = [(found[name][0], found[name][1], replacements[name]) for name in found]
    inserted = b"".join(b' %s="%s"' % (name, replacements[name])
                        for name in (b"width", b"height") if name not in found)
    if inserted:
        edits.append((close, close, inserted))
    out, copied = bytearray(), 0
    for start, end, text in sorted(edits):
        out += tag[copied:start] + text
        copied = end
    out += tag[copied:]
    return bytes(out)


class SvgCanvas:
    """One per generation: feed raw pieces, publish what feed() returns."""

    def __init__(self, mode: str | None = None, box: CanvasBox | None = None):
        # No mode: the default-constructed canvas, which passes text through.
        self._box = box
        self._held = b""
        self._passing = mode != "source"
        if mode == "source":
            check_box(box)

    def held(self) -> bytes:
        return self._held

    def passing_through(self) -> bool:
        return self._passing

    def _release(self) -> bytes:
        out, self._held, self._passing = self._held, b"", True
        return out

    def _hold_or_release(self) -> bytes:
        return self._release() if len(self._held) > MAX_ROOT_TAG_BYTES else b""

    def feed(self, piece: bytes) -> bytes:
        if self._passing:
            return piece
        self._held += piece
        rest = self._held.lstrip(SPACE)
        lead = len(self._held) - len(rest)
        if len(rest) <= 4:
            return self._hold_or_release() if b"<svg".startswith(rest) else self._release()
        if not rest.startswith(b"<svg") or rest[4:5] not in (b" ", b"\t", b"\r", b"\n", b"/", b">"):
            return self._release()
        # Only bytes that can still end the tag within the limit are searched.
        tag = TAG_END.match(rest[:max(0, MAX_ROOT_TAG_BYTES - lead)])
        if not tag:
            return self._hold_or_release()
        rewritten = rewrite_root_tag(tag.group(0), self._box)
        if rewritten is None:
            return self._release()
        out = self._held[:lead] + rewritten + rest[tag.end():]
        self._held, self._passing = b"", True
        return out


def map_text(raw_text: str | bytes, box: CanvasBox, mode: str = "source") -> str | bytes:
    """The whole reply for `raw_text`: what feed() publishes, then what it held."""
    data = raw_text.encode("utf-8", "surrogateescape") if isinstance(raw_text, str) else raw_text
    canvas = SvgCanvas(mode, box)
    out = canvas.feed(data) + canvas.held()
    return out.decode("utf-8", "surrogateescape") if isinstance(raw_text, str) else out


# ---------------------------------------------------------------------------
# Fixture

def feedings(data: bytes):
    yield "whole", [data]
    yield "bytes", [data[i:i + 1] for i in range(len(data))]
    for number, pattern in enumerate(CHUNK_PATTERNS):
        pieces, pos, i = [], 0, 0
        while pos < len(data):
            pieces.append(data[pos:pos + pattern[i % len(pattern)]])
            pos += pattern[i % len(pattern)]
            i += 1
        yield f"chunks{number}", pieces


def run_case(mode: str | None, box: CanvasBox, data: bytes):
    """Runs every feeding; returns (published, held, passing) once they agree."""
    results = {}
    for name, pieces in feedings(data):
        canvas = SvgCanvas(mode, box)
        published, fed = b"", b""
        for piece in pieces:
            fed += piece
            published += canvas.feed(piece)
            if canvas.passing_through():
                assert canvas.held() == b"", name
            else:
                assert published == b"" and canvas.held() == fed, name
        results[name] = (published, canvas.held(), canvas.passing_through())
    if len(set(results.values())) != 1:
        raise AssertionError(f"feedings disagree: {results}")
    return results["whole"]


XMLNS = 'xmlns="http://www.w3.org/2000/svg"'
# The two root-tag attribute orders the reference outputs have.
TAG_VIEWBOX_FIRST = f'<svg {XMLNS} viewBox="0 0 1024 1024" width="1024" height="1024">'
TAG_SIZE_FIRST = f'<svg {XMLNS} width="1024" height="1024" viewBox="0 0 1024 1024">'
BODY = ('\n<rect x="0" y="0" width="1024" height="1024" fill="#ffffff"/>\n'
        '<circle cx="512" cy="512" r="200" fill="none" stroke="#1f4e79" stroke-width="8"/>\n'
        '<path d="M 312 512 L 712 512 M 512 312 L 512 712" stroke="#c00000"/>\n'
        '</svg>\n')

BOXES = {
    # Sizes of bench inputs and of the repository's own samples.
    "wide_odd_offset_480x307": box_for_source(480, 307),     # viewBox 0 184.5 1024 655
    "wide_half_height_848x306": box_for_source(848, 306),    # y 654 from round(654.5)
    "wide_sample_800x500": box_for_source(800, 500),
    "square_256x256": box_for_source(256, 256),
    "tall_859x3400": box_for_source(859, 3400),              # x 766 from round(765.5)
    "tall_odd_offset_511x1024": box_for_source(511, 1024),   # x 513, odd
    "upscaled_tiny_40x7": box_for_source(40, 7),
    "synthetic_all_odd": CanvasBox(1001, 999, 3, 5, 2041, 2037),
}


def long_tag(total: int, lead: str = "") -> str:
    """A valid root tag padded with a data-pad attribute so that the leading
    whitespace plus the tag is exactly `total` bytes."""
    head = f'{lead}<svg {XMLNS} data-pad="'
    tail = '" viewBox="0 0 1024 1024" width="1024" height="1024">'
    return head + "x" * (total - len(head) - len(tail)) + tail


def streaming_cases():
    cad = "wide_odd_offset_480x307"
    s = []  # (name, mode, box name, text)

    def add(name, text, box=cad, mode="source"):
        s.append((name, mode, box, text))

    add("viewbox_first_order_wide", TAG_VIEWBOX_FIRST + BODY)
    add("size_first_order_wide_half_height", TAG_SIZE_FIRST + BODY, "wide_half_height_848x306")
    add("sample_diagram_box", TAG_VIEWBOX_FIRST + BODY, "wide_sample_800x500")
    add("square_box", TAG_SIZE_FIRST + BODY, "square_256x256")
    add("tall_box", TAG_SIZE_FIRST + BODY, "tall_859x3400")
    add("tall_odd_offset", TAG_VIEWBOX_FIRST + BODY, "tall_odd_offset_511x1024")
    add("upscaled_tiny_source", TAG_VIEWBOX_FIRST + BODY, "upscaled_tiny_40x7")
    add("synthetic_all_odd_box", TAG_VIEWBOX_FIRST + BODY, "synthetic_all_odd")
    add("single_quotes",
        "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 1024 1024' width='1024' height='1024'>" + BODY)
    add("mixed_quotes", f"<svg {XMLNS} viewBox='0 0 1024 1024' width=\"1024\" height='1024'>" + BODY)
    add("self_closing_root", f'<svg {XMLNS} viewBox="0 0 1024 1024"/>')
    add("self_closing_root_with_space", f'<svg {XMLNS} viewBox="0 0 1024 1024" width="1024" />\n')
    add("width_and_height_absent", f'<svg {XMLNS} viewBox="0 0 1024 1024">' + BODY)
    add("height_absent", f'<svg {XMLNS} viewBox="0 0 1024 1024" width="1024">' + BODY)
    add("space_before_closing", f'<svg {XMLNS} viewBox="0 0 1024 1024" >' + BODY)
    add("width_percent_replaced", f'<svg {XMLNS} width="100%" height="100%" viewBox="0 0 1024 1024">' + BODY)
    add("leading_whitespace", "\n\t \r\n  " + TAG_VIEWBOX_FIRST + BODY)
    add("gt_inside_double_quoted_value",
        f'<svg {XMLNS} data-note="a > b" viewBox="0 0 1024 1024" width="1024" height="1024">' + BODY)
    add("gt_and_quote_inside_single_quoted_value",
        f'<svg {XMLNS} data-note=\'say "x>y"\' viewBox="0 0 1024 1024" width="1024" height="1024">' + BODY)
    add("attributes_on_separate_lines",
        '<svg\n  xmlns="http://www.w3.org/2000/svg"\n  viewBox = "0 0 1024 1024"\n'
        '\twidth\t=\t"1024"\r\n  height="1024"\n>' + BODY)
    add("tab_after_svg", "<svg\tviewBox=\"0 0 1024 1024\">" + BODY)
    add("viewbox_commas", f'<svg {XMLNS} viewBox="0,0,1024,1024" width="1024" height="1024">' + BODY)
    add("viewbox_number_spellings",
        f'<svg {XMLNS} viewBox=" 0.0, -0 1024.000 1.024e3 " width="1024" height="1024">' + BODY)
    add("utf8_in_root_and_body",
        f'<svg {XMLNS} aria-label="café ✓ 図 \U0001f600" viewBox="0 0 1024 1024">'
        '\n<text x="10" y="40">é✓図\U0001f600</text>\n</svg>')
    add("nested_svg_left_alone",
        TAG_VIEWBOX_FIRST + '\n<svg x="0" y="0" viewBox="0 0 1024 1024" width="1024" height="1024"/>\n</svg>')
    # Fail open: the text is published unchanged.
    add("viewbox_other_size", f'<svg {XMLNS} viewBox="0 0 1024 768" width="1024" height="768">' + BODY)
    add("viewbox_other_origin", f'<svg {XMLNS} viewBox="0 0 512 512">' + BODY)
    add("viewbox_five_numbers", f'<svg {XMLNS} viewBox="0 0 1024 1024 0">' + BODY)
    add("viewbox_three_numbers", f'<svg {XMLNS} viewBox="0 0 1024">' + BODY)
    add("viewbox_with_units", f'<svg {XMLNS} viewBox="0 0 1024px 1024">' + BODY)
    add("viewbox_absent", f'<svg {XMLNS} width="1024" height="1024">' + BODY)
    add("viewbox_lowercase_name", f'<svg {XMLNS} viewbox="0 0 1024 1024">' + BODY)
    add("viewbox_twice", f'<svg {XMLNS} viewBox="0 0 1024 1024" viewBox="0 0 1024 1024">' + BODY)
    add("width_twice", f'<svg {XMLNS} viewBox="0 0 1024 1024" width="1024" width="1024">' + BODY)
    add("unquoted_value", f'<svg {XMLNS} viewBox="0 0 1024 1024" width=1024 height="1024">' + BODY)
    add("stray_character", f'<svg {XMLNS} viewBox="0 0 1024 1024" , width="1024">' + BODY)
    add("attributes_not_separated", f'<svg {XMLNS} viewBox="0 0 1024 1024"width="1024">' + BODY)
    add("slash_not_closing", f'<svg {XMLNS} viewBox="0 0 1024 1024" / >' + BODY)
    add("no_attributes", "<svg>" + BODY)
    add("empty_self_closing", "<svg/>")
    add("uppercase_svg", TAG_VIEWBOX_FIRST.replace("<svg", "<SVG") + BODY)
    add("svg_prefix_of_longer_name", TAG_VIEWBOX_FIRST.replace("<svg", "<svgx") + BODY)
    add("xml_declaration_first", '<?xml version="1.0" encoding="UTF-8"?>\n' + TAG_VIEWBOX_FIRST + BODY)
    add("prose_first", "Here is the SVG:\n" + TAG_VIEWBOX_FIRST + BODY)
    add("model_mode", TAG_VIEWBOX_FIRST + BODY, mode="model")
    add("default_constructed", TAG_VIEWBOX_FIRST + BODY, mode="default")
    # Never decided: every byte stays in Held().
    add("empty", "")
    add("whitespace_only", " \n\t\r\n ")
    add("open_bracket_only", "\n<sv")
    add("svg_name_only", "<svg")
    add("tag_never_closes", f'<svg {XMLNS} viewBox="0 0 1024 1024" width="10')
    add("unterminated_quote_hides_every_gt",
        f'<svg {XMLNS} viewBox="0 0 1024 1024" data-note="open>' + BODY)
    # The 2048-byte limit on leading whitespace plus root tag.
    add("tag_ends_at_byte_2048", long_tag(2048) + BODY)
    add("tag_ends_at_byte_2049", long_tag(2049) + BODY)
    add("whitespace_then_tag_ends_at_byte_2048", long_tag(2048, " " * 300) + BODY)
    add("tag_over_2048_bytes", long_tag(3000) + BODY)
    add("tag_never_closes_over_2048_bytes", long_tag(3000)[:2600])
    add("leading_whitespace_over_2048_bytes", "\n" * 2100 + TAG_VIEWBOX_FIRST + BODY)
    add("whitespace_only_2048_bytes", " " * 2048)
    return s


def root_tag_cases():
    box = "wide_odd_offset_480x307"
    tags = [
        ("minimal", '<svg viewBox="0 0 1024 1024">'),
        ("viewbox_first_order", TAG_VIEWBOX_FIRST),
        ("size_first_order", TAG_SIZE_FIRST),
        ("namespaced_attribute", f'<svg {XMLNS} xmlns:xlink="http://www.w3.org/1999/xlink" viewBox="0 0 1024 1024">'),
        ("self_closing", '<svg viewBox="0 0 1024 1024"/>'),
        ("empty_values_kept", '<svg class="" viewBox="0 0 1024 1024" id=\'\'>'),
        ("height_before_viewbox", '<svg height="1" viewBox="0 0 1024 1024">'),
        ("trailing_bytes_after_tag", '<svg viewBox="0 0 1024 1024"> '),
        ("two_closings", "<svg viewBox='0 0 1024 1024'>>"),
        ("not_svg", '<svgz viewBox="0 0 1024 1024">'),
        ("no_closing", '<svg viewBox="0 0 1024 1024"'),
        ("unterminated_value", '<svg viewBox="0 0 1024 1024>'),
        ("height_twice", '<svg viewBox="0 0 1024 1024" height="1" height="2">'),
        ("missing_equals", '<svg viewBox "0 0 1024 1024">'),
        ("empty_tag", "<svg>"),
    ]
    for i, value in enumerate(VIEW_BOX_SPELLINGS):
        tags.append((f"viewbox_spelling_{i:02d}", f'<svg viewBox="{value}">'))
    return [(name, box, tag) for name, tag in tags]


VIEW_BOX_SPELLINGS = [
    # equal to 0 0 1024 1024
    "0 0 1024 1024", "+0 +0 +1024 +1024", "-0 -0.0 1024. 1024.0", ".0 0. 1024 1024",
    "0e5 0E-5 1.024e3 1.024E+3", "0 0 102400e-2 0102.4e1",
    "0e999999999999999999999 0 1024e0000000000000000000000000 1024",
    "0,0,1024,1024", ",0, 0 ,1024,,1024,", "0\t0\r\n1024 1024",
    # not equal, or not four numbers
    "0 0 -1024 1024", "0 0 1024 1023.999999999999999999999", "0 0 1e 1024", "0 0 . 1024",
    "0 0 0x400 1024", "0 0 inf 1024", "0 0 1024 1024 1024", "0 0 1024", "",
    "0 0 1024 1024e-99999", "1e-99999 0 1024 1024", "0 0 1_024 1024", "0;0;1024;1024",
    "0 0 1024 1024\f", "0 0 1024e999999999999999999999 1024",
]


def check_numbers_against_decimal() -> int:
    """number_equals agrees with decimal.Decimal wherever Decimal reads the token."""
    compared = 0
    for value in VIEW_BOX_SPELLINGS:
        for token in (t for t in re.split(rb"[ \t\r\n,]+", value.encode()) if t):
            for target in (0, 1024):
                if not NUMBER.fullmatch(token):
                    assert not number_equals(token, target), token
                    continue
                try:
                    reference = decimal.Decimal(token.decode("ascii")) == target
                except decimal.InvalidOperation:
                    continue  # exponent out of Decimal's range
                assert number_equals(token, target) == reference, (token, target)
                compared += 1
    return compared


def build_fixture() -> dict:
    check_numbers_against_decimal()
    boxes = {name: asdict(box) for name, box in BOXES.items()}
    cases = []
    for name, mode, box_name, text in streaming_cases():
        data = text.encode("utf-8")
        published, held, passing = run_case(None if mode == "default" else mode,
                                            BOXES[box_name], data)
        # Unless the root tag was rewritten, the reply is the input itself;
        # when it was, only the bytes of the root tag changed.
        if published + held != data:
            lead = len(data) - len(data.lstrip(SPACE))
            tag = TAG_END.match(data, lead)
            assert mode == "source" and passing and held == b"" and tag, name
            assert published.startswith(data[:lead]), name
            assert published.endswith(data[tag.end():]), name
        cases.append({"name": name, "mode": mode, "box": box_name, "input": text,
                      "output": published.decode("utf-8"), "held": held.decode("utf-8"),
                      "passing": passing})
    root_tags = []
    for name, box_name, tag in root_tag_cases():
        result = rewrite_root_tag(tag.encode("utf-8"), BOXES[box_name])
        root_tags.append({"name": name, "box": box_name, "tag": tag,
                          "result": None if result is None else result.decode("utf-8")})
    box_errors = [
        {"name": "zero_source_width", "box": asdict(CanvasBox(0, 307, 0, 369, 2048, 1310))},
        {"name": "zero_content_height", "box": asdict(CanvasBox(480, 307, 0, 369, 2048, 0))},
        {"name": "content_past_right_edge", "box": asdict(CanvasBox(480, 307, 1, 369, 2048, 1310))},
        {"name": "content_past_bottom_edge", "box": asdict(CanvasBox(480, 307, 0, 739, 2048, 1310))},
        {"name": "offset_overflows_32_bits", "box": asdict(CanvasBox(480, 307, 4294967295, 0, 2, 2048))},
        {"name": "default_box", "box": asdict(CanvasBox(0, 0, 0, 0, 0, 0))},
    ]
    for entry in box_errors:
        try:
            check_box(CanvasBox(**entry["box"]))
        except ValueError:
            continue
        raise AssertionError(entry["name"])
    return {
        "generator": "tools/reference/svg_canvas.py fixture",
        "rules": "plan section 12 A2; the root tag must end within max_root_tag_bytes "
                 "of the start of the text, leading whitespace included",
        "max_root_tag_bytes": MAX_ROOT_TAG_BYTES,
        "chunk_patterns": [list(p) for p in CHUNK_PATTERNS],
        "parse_mode": [{"value": v, "mode": m} for v, m in (
            ("source", "source"), ("model", "model"), ("", None), ("Source", None),
            ("MODEL", None), (" source", None), ("model ", None), ("none", None),
            ("1024", None))],
        "mode_error": MODE_ERROR,
        "format_half": [{"pixels": p, "text": format_half(p)} for p in (
            0, 1, 2, 3, 369, 654, 739, 1310, 2047, 2048, 4294967294, 4294967295)],
        "boxes": boxes,
        "box_errors": box_errors,
        "root_tags": root_tags,
        "cases": cases,
    }


def fixture_text() -> str:
    return json.dumps(build_fixture(), indent=1, ensure_ascii=True) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    mapping = commands.add_parser("map", help="print the mapped text")
    mapping.add_argument("raw", type=Path)
    where = mapping.add_mutually_exclusive_group(required=True)
    where.add_argument("--box", type=int, nargs=6, metavar=("W", "H", "X", "Y", "CW", "CH"))
    where.add_argument("--source", type=int, nargs=2, metavar=("W", "H"))
    mapping.add_argument("--canvas", default="source", type=parse_canvas_mode)
    sizing = commands.add_parser("box", help="print the box for a source size")
    sizing.add_argument("width", type=int)
    sizing.add_argument("height", type=int)
    fixture = commands.add_parser("fixture", help="write or check the C++ test's fixture")
    target = fixture.add_mutually_exclusive_group(required=True)
    target.add_argument("--out", type=Path)
    target.add_argument("--check", type=Path)
    args = parser.parse_args(argv)

    if args.command == "map":
        box = CanvasBox(*args.box) if args.box else box_for_source(*args.source)
        sys.stdout.buffer.write(map_text(args.raw.read_bytes(), box, args.canvas))
        return 0
    if args.command == "box":
        box = box_for_source(args.width, args.height)
        view_box = " ".join(format_half(v) for v in (
            box.content_x, box.content_y, box.content_width, box.content_height))
        print(json.dumps({**asdict(box), "viewBox": view_box}))
        return 0
    text = fixture_text()
    if args.out:
        args.out.write_text(text, encoding="utf-8")
        print(f"wrote {args.out} ({len(text)} bytes)")
        return 0
    if args.check.read_text(encoding="utf-8") != text:
        print(f"{args.check} differs from the regenerated fixture", file=sys.stderr)
        return 1
    print(f"{args.check} is current")
    return 0


if __name__ == "__main__":
    sys.exit(main())
