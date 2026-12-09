#!/usr/bin/env python3
"""Python twins of the preprocessing and position-table algorithms; regenerate their fixtures.

The twins state, in numpy, exactly the arithmetic that src/unlimited_svg/image.cpp and
src/unlimited_svg/position_tables.cpp implement in C++, one function for each C++ function:

    composite_on_white       CompositeOnWhite        Pillow's DIV255 paste onto white
    pil_coefficients         PillowCoefficients      Pillow's 22-bit bicubic coefficients
    resize_bicubic_pil       ResizeBicubicPil        Pillow's two-pass 8-bit resize
    contain_size             ContainSize             ImageOps.contain, with max(1, .)
    pad_to_square            PadToSquare             ImageOps.pad to 2048, gray 127
    round_half_even          RoundHalfEven           Python's round() on a double
    pixel_digest             PixelDigest             SHA-256 over version, size, pixels
    antialias_taps           AntialiasTaps           ATen's float antialias weights
    resize_bicubic_antialias ResizeBicubicAntialias  F.interpolate(bicubic, antialias)
    interpolate_linear       InterpolateLinear       F.interpolate(linear)
    build_vision_tables      BuildVisionTables       the four tables of plan section 3.2

Subcommands (run with the reference interpreter: numpy, Pillow 12.3.0, torch 2.13.0, CPU only):

    verify-preprocess [--bench REFERENCE_DIR] [--inputs INPUTS_DIR]
        The twin against Pillow (exif_transpose, alpha paste on white, ImageOps.pad exactly
        as the model card prepares an image) for every generated case and the two sample
        PNGs, byte for byte; with --bench, also against every REFERENCE_DIR/<id>/prepared.png
        whose input is in INPUTS_DIR (default REFERENCE_DIR/../inputs). The bench inputs are
        decoded by Pillow for both sides, so JPEG decoding is not compared here.
    write-preprocess OUT.json
        Writes tests/fixtures/preprocess_cases.json: generated inputs (never stored) and the
        geometry and SHA-256 Pillow gives for them, plus the two sample PNGs.
    verify-tables [--snapshot MODEL_DIR] [--device DEVICE]
        The twin against torch.nn.functional.interpolate with the upstream arguments for the
        synthetic cases (and, with --snapshot, for the real tables built from the model's
        BF16 tensors). DEVICE defaults to cpu; "cuda" compares with the GPU kernels instead
        (a GPU step, for the integrator only).
    write-tables OUT.json [--snapshot MODEL_DIR]
        Writes tests/fixtures/position_tables.json: the synthetic cases with CPU torch's FP32
        results, and with --snapshot the BF16 bits of the real tables at 64 fixed positions
        per table.

Fixture conventions (the C++ tests regenerate the same inputs):

  * LCG: x = (x * 1664525 + 1013904223) mod 2**32, starting from the case's seed; every
    draw is the state after one step. Image bytes take the top 8 bits (x >> 24), one draw
    per byte in row-major, channel-interleaved order. Table values take
    (x >> 8) * 2**-23 - 1, one draw per value in memory order, which is exact in float32.
  * sha256 is the SHA-256 of the 2048*2048*3 prepared RGB8 bytes; pixel_digest is
    PixelDigest (SHA-256 of "unlimited-svg-prep-v1\\n2048x2048\\n" followed by the bytes).
  * expect_f32 is the float32 bit patterns of the result, 8 lowercase hex digits each,
    concatenated in memory order ([height][width][channels] or [length][channels]).

Floating-point contraction. Torch's CPU kernels are compiled with multiply-add contraction,
and the results depend on it (measured with torch 2.13.0 on this host): the cubic weights
are fused polynomials, every antialias tap after the first is one fma in tap order, the
linear source index is fma(scale, i + 0.5, -0.5) and the linear value is
fma(t0, lambda0, t1 * lambda1). The twins and the C++ (std::fma) state those fusions
explicitly, so they match torch bit for bit on every case here and do not depend on the
compiler's contraction settings. Only upsampling is exercised: there an antialias sum has
at most 4 taps. With more taps (downsampling) the vectorised CPU kernel rounds groups of 4
products separately and fuses only the remainder; that is not reproduced, and the model
never downsamples a position table.
"""

import argparse
import hashlib
import json
import math
import pathlib
import sys

import numpy as np

IMAGE_SIDE = 2048
PAD_GRAY = 127
PREPROCESSING_VERSION = "unlimited-svg-prep-v1"
PRECISION_BITS = 22
LCG_A = 1664525
LCG_C = 1013904223
MODEL_REVISION = "b639846504cd82058351bd2db65da17c4a848b6c"
MODEL_SHARD = "model-00001-of-000001.safetensors"

# --------------------------------------------------------------------------------------
# Deterministic generators
# --------------------------------------------------------------------------------------


def lcg_words(seed, count):
    """The first `count` LCG states after `seed`, as uint32 (jump-ahead in blocks)."""
    count = int(count)
    out = np.empty(count, dtype=np.uint32)
    block = min(count, 1 << 16)
    x = seed & 0xFFFFFFFF
    first = []
    for _ in range(block):
        x = (x * LCG_A + LCG_C) & 0xFFFFFFFF
        first.append(x)
    out[:block] = first
    if count > block:
        # x_{n+block} = a_k * x_n + c_k (mod 2**32)
        a_k, c_k = 1, 0
        for _ in range(block):
            a_k, c_k = (a_k * LCG_A) & 0xFFFFFFFF, (c_k * LCG_A + LCG_C) & 0xFFFFFFFF
        a_k, c_k = np.uint64(a_k), np.uint64(c_k)
        mask = np.uint64(0xFFFFFFFF)
        position = block
        previous = out[:block].astype(np.uint64)
        while position < count:
            n = min(block, count - position)
            previous = (previous[:n] * a_k + c_k) & mask
            out[position:position + n] = previous
            position += n
    return out


def generate_image(case):
    """The input pixels of a preprocessing case, shape (height, width, channels), uint8."""
    width, height, channels = case["width"], case["height"], case["channels"]
    seed, generator = case["seed"], case["generator"]
    if generator == "lcg":
        data = (lcg_words(seed, width * height * channels) >> 24).astype(np.uint8)
        image = data.reshape(height, width, channels)
    else:
        x = np.arange(width, dtype=np.int64)[None, :]
        y = np.arange(height, dtype=np.int64)[:, None]
        image = np.empty((height, width, channels), dtype=np.uint8)
        if generator == "gradient":
            image[..., 0] = (x * 255) // max(width - 1, 1)
            image[..., 1] = (y * 255) // max(height - 1, 1)
            image[..., 2] = ((x + y) * 255) // max(width + height - 2, 1)
            if channels == 4:
                image[..., 3] = (x * 7 + y * 13 + seed) & 255
        elif generator == "checker":
            cell = 1 + seed % 17
            odd = ((x // cell + y // cell) & 1).astype(bool)
            image[..., 0] = np.where(odd, 230, 20)
            image[..., 1] = np.where(odd, 40, 60)
            image[..., 2] = np.where(odd, 20, 200)
            if channels == 4:
                image[..., 3] = np.where(((x // cell) & 1).astype(bool), 255, 0)
        else:
            raise SystemExit("unknown generator " + generator)
    if channels == 4:
        alpha = case.get("alpha", "data")
        if alpha == "opaque":
            image[..., 3] = 255
        elif alpha == "clear":
            image[..., 3] = 0
        elif alpha != "data":
            raise SystemExit("unknown alpha mode " + alpha)
    return np.ascontiguousarray(image)


def table_values(seed, count):
    """LCG values mapped to [-1, 1) as float32, exactly."""
    words = lcg_words(seed, count)
    return ((words >> 8).astype(np.float64) * 2.0**-23 - 1.0).astype(np.float32)


# --------------------------------------------------------------------------------------
# Preprocessing twin (image.cpp)
# --------------------------------------------------------------------------------------


def round_half_even(value):
    """RoundHalfEven: Python's round() of a double, ties to even."""
    return int(round(value))


def composite_on_white(rgb, alpha):
    """CompositeOnWhite: Pillow's paste(mask=alpha) of each channel onto white (DIV255)."""
    c = rgb.astype(np.int64)
    a = alpha.astype(np.int64)[..., None]
    t = c * a + 255 * (255 - a) + 128
    return (((t >> 8) + t) >> 8).astype(np.uint8)


def _bicubic(x):
    # Pillow's bicubic_filter, a = -0.5, in double.
    a = -0.5
    if x < 0.0:
        x = -x
    if x < 1.0:
        return ((a + 2.0) * x - (a + 3.0)) * x * x + 1
    if x < 2.0:
        return (((x - 5) * x + 8) * x - 4) * a
    return 0.0


def pil_coefficients(in_size, out_size):
    """PillowCoefficients: precompute_coeffs + normalize_coeffs_8bpc of Pillow's Resample.c."""
    scale = in_size / out_size
    filterscale = max(scale, 1.0)
    support = 2.0 * filterscale
    result = []
    for xx in range(out_size):
        center = (xx + 0.5) * scale
        ss = 1.0 / filterscale
        xmin = max(int(center - support + 0.5), 0)
        xmax = min(int(center + support + 0.5), in_size)
        weights = [_bicubic((x + xmin - center + 0.5) * ss) for x in range(xmax - xmin)]
        total = 0.0
        for w in weights:  # sequential, as C; Python's sum() compensates since 3.12
            total += w
        if total != 0.0:
            weights = [w / total for w in weights]
        fixed = [
            int(-0.5 + w * (1 << PRECISION_BITS)) if w < 0 else int(0.5 + w * (1 << PRECISION_BITS))
            for w in weights
        ]
        result.append((xmin, np.array(fixed, dtype=np.int64)))
    return result


def _clip8(acc):
    return np.clip(acc >> PRECISION_BITS, 0, 255)


def resize_bicubic_pil(image, width, height):
    """ResizeBicubicPil: horizontal pass, then vertical pass; a copy when the size is equal."""
    h0, w0, _ = image.shape
    data = image.astype(np.int64)
    if width != w0:
        out = np.empty((h0, width, 3), dtype=np.int64)
        for x, (xmin, k) in enumerate(pil_coefficients(w0, width)):
            acc = (1 << (PRECISION_BITS - 1)) + np.tensordot(
                data[:, xmin:xmin + len(k), :], k, axes=([1], [0]))
            out[:, x, :] = _clip8(acc)
        data = out
    if height != h0:
        out = np.empty((height, data.shape[1], 3), dtype=np.int64)
        for y, (ymin, k) in enumerate(pil_coefficients(h0, height)):
            acc = (1 << (PRECISION_BITS - 1)) + np.tensordot(
                k, data[ymin:ymin + len(k), :, :], axes=([0], [0]))
            out[y] = _clip8(acc)
        data = out
    return data.astype(np.uint8)


def contain_size(width, height):
    """ContainSize: ImageOps.contain's size for a 2048 square, clamped to at least 1."""
    if width >= height:
        return IMAGE_SIDE, max(1, round_half_even(height * 2048.0 / width))
    return max(1, round_half_even(width * 2048.0 / height)), IMAGE_SIDE


def pad_to_square(image):
    """PadToSquare: contain, resize, paste on gray 127. Returns (pixels, geometry)."""
    height, width, _ = image.shape
    new_width, new_height = contain_size(width, height)
    resized = resize_bicubic_pil(image, new_width, new_height)
    x0 = round_half_even((IMAGE_SIDE - new_width) * 0.5)
    y0 = round_half_even((IMAGE_SIDE - new_height) * 0.5)
    out = np.full((IMAGE_SIDE, IMAGE_SIDE, 3), PAD_GRAY, dtype=np.uint8)
    out[y0:y0 + new_height, x0:x0 + new_width] = resized
    geometry = {"content_x": x0, "content_y": y0, "content_width": new_width,
                "content_height": new_height}
    return out, geometry


def pixel_digest(pixels):
    """PixelDigest: SHA-256 over the preprocessing version, the size and the pixels."""
    digest = hashlib.sha256()
    digest.update(f"{PREPROCESSING_VERSION}\n{IMAGE_SIDE}x{IMAGE_SIDE}\n".encode())
    digest.update(np.ascontiguousarray(pixels, dtype=np.uint8).tobytes())
    return digest.hexdigest()


def twin_prepare_array(array):
    """The twin's PrepareImage after decoding: composite when there is alpha, then pad."""
    if array.shape[2] == 4:
        rgb = composite_on_white(array[..., :3], array[..., 3])
    else:
        rgb = array
    return pad_to_square(np.ascontiguousarray(rgb))


# --------------------------------------------------------------------------------------
# Pillow side (the reference)
# --------------------------------------------------------------------------------------


def pillow_flatten(image):
    """The model card's flatten_alpha (bench harness prepare.py), unchanged."""
    from PIL import Image
    if image.mode not in ("RGBA", "LA", "PA") and "transparency" not in image.info:
        return image.convert("RGB")
    rgba = image.convert("RGBA")
    white = Image.new("RGB", rgba.size, (255, 255, 255))
    white.paste(rgba, mask=rgba.getchannel("A"))
    return white


def pillow_prepare(image, geometry):
    """exif_transpose, flatten_alpha, ImageOps.pad exactly as the card does.

    Pillow 12.3.0's ImageOps.contain has no lower bound: a side that rounds to 0 makes
    Image.resize raise ValueError. Plan 3.1 clamps that side to 1; for those inputs the
    reference is Pillow's own resize and paste at the clamped size and ImageOps.pad's
    offset formula. Returns (pixels, note).
    """
    from PIL import Image, ImageOps
    flat = pillow_flatten(ImageOps.exif_transpose(image))
    try:
        out = ImageOps.pad(flat, (IMAGE_SIDE, IMAGE_SIDE), method=Image.Resampling.BICUBIC,
                           color=(PAD_GRAY,) * 3)
        return np.asarray(out.convert("RGB")), None
    except ValueError as error:
        note = f"Pillow raises ValueError ({error}); compared at the clamped size"
    size = (geometry["content_width"], geometry["content_height"])
    resized = flat.resize(size, resample=Image.Resampling.BICUBIC)
    out = Image.new("RGB", (IMAGE_SIDE, IMAGE_SIDE), (PAD_GRAY,) * 3)
    if size[0] != IMAGE_SIDE:
        out.paste(resized, (round((IMAGE_SIDE - size[0]) * 0.5), 0))
    else:
        out.paste(resized, (0, round((IMAGE_SIDE - size[1]) * 0.5)))
    return np.asarray(out), note


def pillow_image_from_array(array):
    from PIL import Image
    image = Image.fromarray(np.ascontiguousarray(array))  # (h, w, 3) is RGB, (h, w, 4) RGBA
    if image.mode != ("RGBA" if array.shape[2] == 4 else "RGB"):
        raise SystemExit("unexpected Pillow mode " + image.mode)
    return image


def pillow_arrays(image):
    """Pillow's decode, as the C++ sees it: RGB from convert("RGB"), alpha when present."""
    from PIL import ImageOps
    image = ImageOps.exif_transpose(image)
    rgb = np.asarray(image.convert("RGB"))
    if image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info:
        alpha = np.asarray(image.convert("RGBA"))[..., 3]
        return np.ascontiguousarray(np.concatenate([rgb, alpha[..., None]], axis=2))
    return np.ascontiguousarray(rgb)


# --------------------------------------------------------------------------------------
# Preprocessing cases
# --------------------------------------------------------------------------------------

PREPROCESS_CASES = [
    {"name": "landscape", "width": 1200, "height": 800, "channels": 3, "generator": "lcg", "seed": 1},
    {"name": "portrait", "width": 600, "height": 1000, "channels": 3, "generator": "gradient", "seed": 2},
    {"name": "square-upscale", "width": 300, "height": 300, "channels": 3, "generator": "checker", "seed": 3},
    {"name": "exact-2048", "width": 2048, "height": 2048, "channels": 3, "generator": "lcg", "seed": 4},
    {"name": "one-pixel", "width": 1, "height": 1, "channels": 3, "generator": "lcg", "seed": 5},
    {"name": "column-1x4096", "width": 1, "height": 4096, "channels": 3, "generator": "gradient", "seed": 6},
    {"name": "row-4096x1", "width": 4096, "height": 1, "channels": 3, "generator": "gradient", "seed": 7},
    {"name": "near-square-4096x4095", "width": 4096, "height": 4095, "channels": 3, "generator": "lcg", "seed": 8},
    {"name": "thin-3000x17", "width": 3000, "height": 17, "channels": 3, "generator": "lcg", "seed": 9},
    {"name": "half-even-up-4096x3", "width": 4096, "height": 3, "channels": 3, "generator": "lcg", "seed": 10},
    {"name": "half-even-down-4096x5", "width": 4096, "height": 5, "channels": 3, "generator": "lcg", "seed": 11},
    {"name": "rgba-random-alpha", "width": 640, "height": 480, "channels": 4, "generator": "lcg", "seed": 12, "alpha": "data"},
    {"name": "rgba-opaque", "width": 333, "height": 222, "channels": 4, "generator": "gradient", "seed": 13, "alpha": "opaque"},
    {"name": "rgba-clear", "width": 100, "height": 50, "channels": 4, "generator": "lcg", "seed": 14, "alpha": "clear"},
    {"name": "rgba-portrait", "width": 97, "height": 211, "channels": 4, "generator": "lcg", "seed": 15, "alpha": "data"},
    {"name": "rgba-checker-alpha", "width": 450, "height": 300, "channels": 4, "generator": "checker", "seed": 16, "alpha": "data"},
    {"name": "downscale-8000x4000", "width": 8000, "height": 4000, "channels": 3, "generator": "lcg", "seed": 17},
    {"name": "no-resize-odd-pad-1231x2048", "width": 1231, "height": 2048, "channels": 3, "generator": "checker", "seed": 18},
    {"name": "upscale-37x23", "width": 37, "height": 23, "channels": 3, "generator": "lcg", "seed": 19},
    {"name": "landscape-1601x1000", "width": 1601, "height": 1000, "channels": 3, "generator": "gradient", "seed": 20},
    {"name": "portrait-downscale-2000x4000", "width": 2000, "height": 4000, "channels": 3, "generator": "lcg", "seed": 21},
]

SAMPLE_FILES = ["sample-diagram.png", "sample-logo-rgba.png"]


def _hash(pixels):
    return hashlib.sha256(np.ascontiguousarray(pixels, dtype=np.uint8).tobytes()).hexdigest()


def preprocess_case(case):
    """Runs one generated case through the twin and Pillow; returns (record, ok, note)."""
    array = generate_image(case)
    twin, geometry = twin_prepare_array(array)
    reference, note = pillow_prepare(pillow_image_from_array(array), geometry)
    ok = reference.shape == twin.shape and np.array_equal(reference, twin)
    expect = dict(geometry)
    expect["sha256"] = _hash(reference)
    expect["pixel_digest"] = pixel_digest(reference)
    record = {key: case[key] for key in ("name", "width", "height", "channels", "generator", "seed")}
    if case["channels"] == 4:
        record["alpha"] = case.get("alpha", "data")
    if note:
        record["note"] = ("Pillow 12.3.0 ImageOps.contain rounds this side to 0 and "
                          "Image.resize raises; plan 3.1 clamps it to 1")
    record["expect"] = expect
    return record, ok, note, int(np.count_nonzero(reference != twin)) if reference.shape == twin.shape else -1


def sample_record(path):
    from PIL import Image
    with Image.open(path) as image:
        image.load()
        array = pillow_arrays(image)
        twin, geometry = twin_prepare_array(array)
        reference, note = pillow_prepare(image, geometry)
    ok = np.array_equal(reference, twin)
    expect = {"source_width": int(array.shape[1]), "source_height": int(array.shape[0])}
    expect.update(geometry)
    expect["sha256"] = _hash(reference)
    expect["pixel_digest"] = pixel_digest(reference)
    file_digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return {"file": path.name, "file_sha256": file_digest, "expect": expect}, ok, note


def default_samples_dir():
    return pathlib.Path(__file__).resolve().parents[2] / "tests" / "fixtures"


def verify_preprocess(args):
    failures = generated_ok = samples_ok = 0
    for case in PREPROCESS_CASES:
        record, ok, note, differing = preprocess_case(case)
        failures += not ok
        generated_ok += ok
        geometry = record["expect"]
        print(f"{'identical' if ok else 'DIFFERENT'} {case['name']}: "
              f"{geometry['content_width']}x{geometry['content_height']} at "
              f"({geometry['content_x']},{geometry['content_y']})"
              + (f", {differing} bytes differ" if not ok else "")
              + (f" [{note}]" if note else ""), flush=True)
    samples = pathlib.Path(args.samples) if args.samples else default_samples_dir()
    for name in SAMPLE_FILES:
        record, ok, note = sample_record(samples / name)
        failures += not ok
        samples_ok += ok
        print(f"{'identical' if ok else 'DIFFERENT'} {name}" + (f" [{note}]" if note else ""),
              flush=True)
    bench_total = bench_ok = 0
    if args.bench:
        from PIL import Image
        reference_dir = pathlib.Path(args.bench)
        inputs = pathlib.Path(args.inputs) if args.inputs else reference_dir.parent / "inputs"
        for case_dir in sorted(p for p in reference_dir.iterdir() if p.is_dir()):
            prepared = case_dir / "prepared.png"
            sources = sorted(p for p in inputs.glob(case_dir.name + ".*")
                             if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"))
            if not prepared.exists() or not sources:
                print(f"skipped bench {case_dir.name}: no prepared.png or no input", flush=True)
                continue
            with Image.open(sources[0]) as image:
                image.load()
                array = pillow_arrays(image)
            twin, geometry = twin_prepare_array(array)
            with Image.open(prepared) as image:
                reference = np.asarray(image.convert("RGB"))
            ok = reference.shape == twin.shape and np.array_equal(reference, twin)
            bench_total += 1
            bench_ok += ok
            failures += not ok
            differing = int(np.count_nonzero(reference != twin)) if reference.shape == twin.shape else -1
            print(f"{'identical' if ok else 'DIFFERENT'} bench {case_dir.name} "
                  f"({sources[0].suffix[1:]}, {array.shape[1]}x{array.shape[0]}x{array.shape[2]}): "
                  f"{geometry['content_width']}x{geometry['content_height']} at "
                  f"({geometry['content_x']},{geometry['content_y']})"
                  + (f", {differing} bytes differ" if not ok else ""), flush=True)
    print(f"summary: {generated_ok}/{len(PREPROCESS_CASES)} generated cases and "
          f"{samples_ok}/{len(SAMPLE_FILES)} samples identical to Pillow, "
          f"{bench_ok}/{bench_total} bench prepared.png identical; failures {failures}")
    return 1 if failures else 0


def write_preprocess(args):
    import PIL
    cases = []
    for case in PREPROCESS_CASES:
        record, ok, note, _ = preprocess_case(case)
        if not ok:
            raise SystemExit(f"twin and Pillow differ for {case['name']}; not writing")
        cases.append(record)
    samples_dir = pathlib.Path(args.samples) if args.samples else default_samples_dir()
    samples = []
    for name in SAMPLE_FILES:
        record, ok, _ = sample_record(samples_dir / name)
        if not ok:
            raise SystemExit(f"twin and Pillow differ for {name}; not writing")
        samples.append(record)
    document = {
        "generator": "tools/reference/fixtures_image.py write-preprocess",
        "pillow": PIL.__version__,
        "preprocessing_version": PREPROCESSING_VERSION,
        "lcg": {"multiplier": LCG_A, "increment": LCG_C, "modulus": "2^32",
                "byte": "state >> 24 after each step, one draw per byte, row-major, channels interleaved"},
        "generators": {
            "gradient": "R=(x*255)/max(W-1,1), G=(y*255)/max(H-1,1), B=((x+y)*255)/max(W+H-2,1), A=(x*7+y*13+seed)&255 (integer division)",
            "checker": "cell=1+seed%17; odd=((x/cell+y/cell)&1); RGB=odd?(230,40,20):(20,60,200); A=((x/cell)&1)?255:0",
            "alpha": "data keeps the generator's alpha, opaque sets 255, clear sets 0",
        },
        "expect": "Pillow: exif_transpose, flatten_alpha (paste on white), ImageOps.pad((2048,2048), BICUBIC, (127,127,127)); "
                  "sha256 is over the 2048*2048*3 RGB8 bytes, pixel_digest is PixelDigest",
        "cases": cases,
        "samples": samples,
    }
    text = json.dumps(document, indent=1) + "\n"
    pathlib.Path(args.out).write_text(text)
    print(f"wrote {args.out}: {len(cases)} cases, {len(samples)} samples, "
          f"sha256 {hashlib.sha256(text.encode()).hexdigest()}")
    return 0


# --------------------------------------------------------------------------------------
# Position-table twin (position_tables.cpp)
# --------------------------------------------------------------------------------------

f32 = np.float32


def _fma32(a, b, c):
    """Correctly rounded float32 fma(a, b, c) on float32 values (round to odd, then nearest)."""
    a, b, c = (np.asarray(v, dtype=np.float64) for v in (a, b, c))
    p = a * b  # exact: 24 + 24 bits
    s = p + c
    bb = s - p
    e = (p - (s - bb)) + (c - bb)  # TwoSum error, exact
    even = (s.view(np.uint64) & np.uint64(1)) == 0
    toward = np.where(e > 0, np.inf, -np.inf)
    s = np.where((e != 0) & even & np.isfinite(s), np.nextafter(s, toward), s)
    return s.astype(np.float32)


def _fma1(a, b, c):
    return f32(_fma32(f32(a), f32(b), f32(c)).item())


def _aa_cubic(x):
    """ATen HelperInterpCubic::aa_filter<float> (A = -0.5), contracted as CPU torch runs it:
    fma(fma(A+2, x, -(A+3)) * x, x, 1) below 1 and fma(fma(fma(A, x, -5A), x, 8A), x, -4A)
    below 2; every other step is one float32 operation."""
    a = f32(-0.5)
    x = f32(abs(x))
    if x < 1.0:
        inner = _fma1(f32(a + f32(2)), x, -f32(a + f32(3)))
        return _fma1(f32(inner * x), x, f32(1))
    if x < 2.0:
        inner = _fma1(a, x, -f32(f32(5) * a))
        inner = _fma1(inner, x, f32(f32(8) * a))
        return _fma1(inner, x, -f32(f32(4) * a))
    return f32(0)


def antialias_taps(input_size, output_size):
    """AntialiasTaps: ATen's _compute_indices_min_size_weights_aa for float, align_corners=False.

    Every double promotion of the C++ source is kept (Python floats are doubles).
    """
    scale = f32(f32(input_size) / f32(output_size))
    support = f32((4 * 0.5) * float(scale)) if scale >= 1.0 else f32(4 * 0.5)
    max_taps = int(math.ceil(float(support))) * 2 + 1
    invscale = f32(1.0 / float(scale)) if scale >= 1.0 else f32(1.0)
    taps = []
    for i in range(output_size):
        center = f32(float(scale) * (i + 0.5))
        xmin = max(int(float(f32(center - support)) + 0.5), 0)
        xsize = min(int(float(f32(center + support)) + 0.5), input_size) - xmin
        xsize = min(max(xsize, 0), max_taps)
        weights = []
        total = f32(0)
        for j in range(xsize):
            argument = f32((float(f32(f32(j + xmin) - center)) + 0.5) * float(invscale))
            w = _aa_cubic(argument)
            weights.append(w)
            total = f32(total + w)
        if total != 0.0:
            weights = [f32(w / total) for w in weights]
        taps.append((xmin, weights))
    return taps


def _accumulate(rows, weights):
    # out = rows[0] * w0, then out = fma(rows[j], wj, out) in tap order.
    out = (rows[0] * weights[0]).astype(np.float32)
    for row, w in zip(rows[1:], weights[1:]):
        out = _fma32(row, np.float32(w), out)
    return out


def resize_bicubic_antialias(source, height, width):
    """ResizeBicubicAntialias: NHWC float32, horizontal pass then vertical pass, as ATen."""
    source = np.asarray(source, dtype=np.float32)
    source_height, source_width, channels = source.shape
    data = source
    if width != source_width:
        out = np.empty((source_height, width, channels), dtype=np.float32)
        for x, (xmin, weights) in enumerate(antialias_taps(source_width, width)):
            rows = [data[:, xmin + j, :] for j in range(len(weights))]
            out[:, x, :] = _accumulate(rows, weights)
        data = out
    if height != source_height:
        out = np.empty((height, data.shape[1], channels), dtype=np.float32)
        for y, (ymin, weights) in enumerate(antialias_taps(source_height, height)):
            rows = [data[ymin + j] for j in range(len(weights))]
            out[y] = _accumulate(rows, weights)
        data = out
    return np.ascontiguousarray(data)


def interpolate_linear(table, new_length):
    """InterpolateLinear: ATen's upsample_linear1d for float, align_corners=False, with the
    source index fma(scale, i + 0.5, -0.5) and the value fma(t0, lambda0, t1 * lambda1)."""
    table = np.asarray(table, dtype=np.float32)
    length, channels = table.shape
    if new_length == length:
        return table.copy()
    scale = f32(f32(length) / f32(new_length))
    out = np.empty((new_length, channels), dtype=np.float32)
    for i in range(new_length):
        real = _fma1(scale, f32(f32(i) + f32(0.5)), f32(-0.5))
        if real < 0:
            real = f32(0)
        index0 = min(int(math.floor(real)), length - 1)
        lambda1 = min(max(f32(real - f32(index0)), f32(0)), f32(1))
        index1 = index0 + (1 if index0 < length - 1 else 0)
        lambda0 = f32(f32(1) - lambda1)
        out[i] = _fma32(table[index0], lambda0, (table[index1] * lambda1).astype(np.float32))
    return out


def round_to_bf16(values):
    """RoundToBf16 on float32 values: nearest even; NaN keeps a quiet payload."""
    bits = np.ascontiguousarray(values, dtype=np.float32).view(np.uint32).astype(np.uint64)
    nan = (bits & 0x7FFFFFFF) > 0x7F800000
    rounded = (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16
    rounded = np.where(nan, (bits >> 16) | 0x40, rounded)
    return (rounded & 0xFFFF).astype(np.uint16)


def bf16_to_float(bits):
    return (np.asarray(bits, dtype=np.uint32) << 16).view(np.float32)


GLOBAL_BLOCKS = (2, 5, 8, 11)
SAM_POSITIONS = "model.sam_model.pos_embed"
CLIP_POSITIONS = "model.vision_model.embeddings.position_embedding.weight"


def rel_pos_name(block, axis):
    return f"model.sam_model.blocks.{block}.attn.rel_pos_{axis}"


def build_vision_tables(bf16_tensors):
    """BuildVisionTables: bf16_tensors maps names to uint16 arrays of the stored bits."""
    tables = {}
    sam = bf16_to_float(bf16_tensors[SAM_POSITIONS]).reshape(64, 64, 768)
    tables["sam_positions"] = round_to_bf16(resize_bicubic_antialias(sam, 128, 128)).reshape(-1)
    for i, block in enumerate(GLOBAL_BLOCKS):
        for axis in ("h", "w"):
            source = bf16_to_float(bf16_tensors[rel_pos_name(block, axis)]).reshape(127, 64)
            tables[f"global_rel_{axis}.{i}"] = round_to_bf16(interpolate_linear(source, 255)).reshape(-1)
    clip_bits = np.asarray(bf16_tensors[CLIP_POSITIONS]).reshape(257, 1024)
    grid = bf16_to_float(clip_bits[1:]).reshape(16, 16, 1024)
    resized = round_to_bf16(resize_bicubic_antialias(grid, 32, 32)).reshape(1024, 1024)
    tables["clip_positions"] = np.concatenate([clip_bits[:1], resized]).reshape(-1)
    return tables


# --------------------------------------------------------------------------------------
# Torch side (the reference): the upstream calls, verbatim apart from the device
# --------------------------------------------------------------------------------------


def torch_bicubic(source, height, width, device, channels_last):
    import torch
    import torch.nn.functional as F
    tensor = torch.from_numpy(np.ascontiguousarray(source)).to(device)
    if channels_last:
        # get_abs_pos_sam: the NHWC parameter permuted to an NCHW view.
        nchw = tensor.unsqueeze(0).permute(0, 3, 1, 2)
    else:
        # get_abs_pos: view, permute, contiguous.
        nchw = tensor.unsqueeze(0).permute(0, 3, 1, 2).contiguous()
    out = F.interpolate(nchw.to(torch.float32), size=(height, width), mode="bicubic",
                        antialias=True, align_corners=False)
    return out.permute(0, 2, 3, 1)[0].contiguous().cpu().numpy()


def torch_linear(table, new_length, device):
    import torch
    import torch.nn.functional as F
    rel_pos = torch.from_numpy(np.ascontiguousarray(table)).to(device)
    # get_rel_pos: reshape(1, L, -1).permute(0, 2, 1), interpolate, reshape(-1, N).permute(1, 0)
    resized = F.interpolate(rel_pos.reshape(1, rel_pos.shape[0], -1).permute(0, 2, 1),
                            size=new_length, mode="linear")
    return resized.reshape(-1, new_length).permute(1, 0).contiguous().cpu().numpy()


def torch_vision_tables(model_dir, device):
    """The four tables exactly as upstream deepencoder.py builds them, as uint16 BF16 bits."""
    import torch
    import torch.nn.functional as F
    from safetensors import safe_open

    def bits(tensor):
        return tensor.contiguous().view(torch.int16).cpu().numpy().view(np.uint16).reshape(-1)

    names = [SAM_POSITIONS, CLIP_POSITIONS] + [
        rel_pos_name(block, axis) for block in GLOBAL_BLOCKS for axis in ("h", "w")]
    tensors = {}
    with safe_open(str(pathlib.Path(model_dir) / MODEL_SHARD), framework="pt") as handle:
        for name in names:
            tensors[name] = handle.get_tensor(name)
    for name, tensor in tensors.items():
        if tensor.dtype != torch.bfloat16:
            raise SystemExit(f"{name} is {tensor.dtype}, expected bfloat16")
    tables = {}
    # get_abs_pos_sam (deepencoder.py lines 548 to 569)
    abs_pos = tensors[SAM_POSITIONS].to(device)
    old = abs_pos.permute(0, 3, 1, 2).to(torch.float32)
    new = F.interpolate(old, size=(128, 128), mode="bicubic", antialias=True,
                        align_corners=False).to(abs_pos.dtype)
    tables["sam_positions"] = bits(new.permute(0, 2, 3, 1))
    # get_rel_pos (lines 899 to 933): only the interpolation part depends on the weights
    for i, block in enumerate(GLOBAL_BLOCKS):
        for axis in ("h", "w"):
            rel_pos = tensors[rel_pos_name(block, axis)].to(device)
            dtype = rel_pos.dtype
            resized = F.interpolate(rel_pos.to(torch.float32).reshape(1, rel_pos.shape[0], -1).permute(0, 2, 1),
                                    size=255, mode="linear").to(dtype)
            tables[f"global_rel_{axis}.{i}"] = bits(resized.reshape(-1, 255).permute(1, 0))
    # get_abs_pos (lines 199 to 236) on position_embedding(position_ids) = the whole weight
    abs_pos = tensors[CLIP_POSITIONS].to(device).unsqueeze(0)
    dim = abs_pos.size(-1)
    abs_pos_new = abs_pos.squeeze(0)
    cls_token, old_pos_embed = abs_pos_new[:1], abs_pos_new[1:]
    old_pos_embed = old_pos_embed.view(1, 16, 16, dim).permute(0, 3, 1, 2).contiguous()
    new_pos_embed = F.interpolate(old_pos_embed.to(torch.float32), size=(32, 32), mode="bicubic",
                                  antialias=True, align_corners=False).to(abs_pos.dtype)
    new_pos_embed = new_pos_embed.permute(0, 2, 3, 1).reshape(32 * 32, dim)
    tables["clip_positions"] = bits(torch.cat([cls_token, new_pos_embed], dim=0))
    sources = {name: bits(tensor) for name, tensor in tensors.items()}
    return tables, sources


TABLE_ROWS = {"sam_positions": (16384, 768), "clip_positions": (1025, 1024)}
for _i in range(4):
    for _axis in ("h", "w"):
        TABLE_ROWS[f"global_rel_{_axis}.{_i}"] = (255, 64)
TABLE_SOURCES = {"sam_positions": SAM_POSITIONS, "clip_positions": CLIP_POSITIONS}
for _i, _block in enumerate(GLOBAL_BLOCKS):
    for _axis in ("h", "w"):
        TABLE_SOURCES[f"global_rel_{_axis}.{_i}"] = rel_pos_name(_block, _axis)
TABLE_ORDER = ["sam_positions"] + [f"global_rel_{a}.{i}" for i in range(4) for a in ("h", "w")] + ["clip_positions"]


# --------------------------------------------------------------------------------------
# Table cases
# --------------------------------------------------------------------------------------

TABLE_CASES = [
    {"name": "bicubic-4x4x3-to-8x8", "kind": "bicubic_aa", "source": [4, 4, 3], "size": [8, 8], "seed": 101},
    {"name": "bicubic-16x16x2-to-32x32", "kind": "bicubic_aa", "source": [16, 16, 2], "size": [32, 32], "seed": 102},
    {"name": "bicubic-64x64x1-to-128x128", "kind": "bicubic_aa", "source": [64, 64, 1], "size": [128, 128], "seed": 103},
    {"name": "bicubic-6x10x3-to-9x15", "kind": "bicubic_aa", "source": [6, 10, 3], "size": [9, 15], "seed": 104},
    {"name": "linear-7x2-to-15", "kind": "linear", "source": [7, 2], "size": [15], "seed": 105},
    {"name": "linear-127x2-to-255", "kind": "linear", "source": [127, 2], "size": [255], "seed": 106},
]


def case_source(case):
    count = int(np.prod(case["source"]))
    return table_values(case["seed"], count).reshape(case["source"])


def twin_case(case):
    source = case_source(case)
    if case["kind"] == "bicubic_aa":
        return resize_bicubic_antialias(source, case["size"][0], case["size"][1])
    return interpolate_linear(source, case["size"][0])


def torch_case(case, device):
    source = case_source(case)
    if case["kind"] == "bicubic_aa":
        first = torch_bicubic(source, case["size"][0], case["size"][1], device, channels_last=True)
        second = torch_bicubic(source, case["size"][0], case["size"][1], device, channels_last=False)
        if not np.array_equal(first.view(np.uint32), second.view(np.uint32)):
            print(f"note {case['name']}: torch differs between channels-last and contiguous input",
                  flush=True)
        return first
    return torch_linear(source, case["size"][0], device)


def ulp_distance_f32(a, b):
    def ordered(x):
        bits = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32).astype(np.int64)
        return np.where(bits & 0x80000000, -(bits & 0x7FFFFFFF), bits)
    return np.abs(ordered(a) - ordered(b))


def ulp_distance_bf16(a, b):
    def ordered(x):
        bits = np.asarray(x, dtype=np.uint16).astype(np.int64)
        return np.where(bits & 0x8000, -(bits & 0x7FFF), bits)
    return np.abs(ordered(a) - ordered(b))


def sample_positions(index, size):
    """64 fixed positions of a table of `size` elements: 4 corners of the [rows][width]
    layout, then 60 LCG draws (seed 0x5eed + table index) modulo the size."""
    rows, width = TABLE_ROWS[TABLE_ORDER[index]]
    fixed = [0, width - 1, (rows - 1) * width, rows * width - 1]
    draws = lcg_words(0x5EED + index, 60).astype(np.int64) % size
    return fixed + [int(v) for v in draws]


def verify_tables(args):
    failures = 0
    for case in TABLE_CASES:
        expected = torch_case(case, args.device)
        distance = ulp_distance_f32(twin_case(case), expected)
        exact = int(np.count_nonzero(distance == 0))
        failures += int(distance.max()) > 1
        print(f"{case['name']} ({args.device}): max {int(distance.max())} ulp, "
              f"{exact}/{distance.size} identical", flush=True)
    if args.snapshot:
        reference, sources = torch_vision_tables(args.snapshot, args.device)
        twin = build_vision_tables(sources)
        total_diff = total = worst = 0
        for name in TABLE_ORDER:
            distance = ulp_distance_bf16(twin[name], reference[name])
            differing = int(np.count_nonzero(distance))
            total_diff += differing
            total += distance.size
            worst = max(worst, int(distance.max()))
            failures += int(distance.max()) > 1
            print(f"real {name} ({args.device}): {differing}/{distance.size} differ, "
                  f"max {int(distance.max())} bf16 ulp", flush=True)
        print(f"real tables ({args.device}): {total_diff}/{total} elements differ "
              f"({100.0 * total_diff / total:.4f} %), max {worst} bf16 ulp", flush=True)
    print(f"summary: failures {failures} (gate: every element within 1 ulp of torch)")
    return 1 if failures else 0


def write_tables(args):
    import torch
    cases = []
    for case in TABLE_CASES:
        expected = torch_case(case, "cpu")
        distance = ulp_distance_f32(twin_case(case), expected)
        if distance.max() > 1:
            raise SystemExit(f"twin is {int(distance.max())} ulp from torch for {case['name']}; not writing")
        record = dict(case)
        record["expect_f32"] = "".join(f"{v:08x}" for v in expected.reshape(-1).view(np.uint32))
        cases.append(record)
    document = {
        "generator": "tools/reference/fixtures_image.py write-tables",
        "torch": torch.__version__,
        "device": "cpu",
        "lcg": {"multiplier": LCG_A, "increment": LCG_C, "modulus": "2^32",
                "value": "(state >> 8) * 2^-23 - 1 as float32 after each step, one draw per value in memory order"},
        "bicubic_aa": "source [h][w][c] (NHWC), size [H, W]; torch F.interpolate(mode='bicubic', antialias=True, align_corners=False) on the NCHW view; result [H][W][c]",
        "linear": "source [L][c], size [N]; torch F.interpolate(mode='linear') on reshape(1, L, -1).permute(0, 2, 1); result [N][c]",
        "expect_f32": "float32 bit patterns, 8 lowercase hex digits per value, memory order",
        "cases": cases,
    }
    if args.snapshot:
        reference, sources = torch_vision_tables(args.snapshot, "cpu")
        twin = build_vision_tables(sources)
        tables = []
        for index, name in enumerate(TABLE_ORDER):
            values = reference[name]
            positions = sample_positions(index, values.size)
            rows, width = TABLE_ROWS[name]
            distance = ulp_distance_bf16(twin[name], values)
            tables.append({
                "name": name,
                "source": TABLE_SOURCES[name],
                "rows": rows,
                "width": width,
                "twin_differing": int(np.count_nonzero(distance)),
                "twin_max_ulp": int(distance.max()),
                "samples": [[p, int(values[p])] for p in positions],
            })
        document["model"] = {
            "revision": MODEL_REVISION,
            "file": MODEL_SHARD,
            "expect": "BF16 bits of each table as upstream deepencoder.py builds it on the CPU "
                      "(get_abs_pos_sam, get_rel_pos, get_abs_pos), at [flat index, bits]",
            "tables": tables,
        }
    text = json.dumps(document, indent=1) + "\n"
    pathlib.Path(args.out).write_text(text)
    print(f"wrote {args.out}: {len(cases)} cases" + (", model samples" if args.snapshot else "")
          + f", sha256 {hashlib.sha256(text.encode()).hexdigest()}")
    return 0


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    verify = commands.add_parser("verify-preprocess")
    verify.add_argument("--bench")
    verify.add_argument("--inputs")
    verify.add_argument("--samples")
    write = commands.add_parser("write-preprocess")
    write.add_argument("out")
    write.add_argument("--samples")
    tables_verify = commands.add_parser("verify-tables")
    tables_verify.add_argument("--snapshot")
    tables_verify.add_argument("--device", default="cpu")
    tables_write = commands.add_parser("write-tables")
    tables_write.add_argument("out")
    tables_write.add_argument("--snapshot")
    args = parser.parse_args(argv)
    handlers = {"verify-preprocess": verify_preprocess, "write-preprocess": write_preprocess,
                "verify-tables": verify_tables, "write-tables": write_tables}
    return handlers[args.command](args)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
