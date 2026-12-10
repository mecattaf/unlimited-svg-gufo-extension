"""Write the small WebP fixtures of tests/fixtures deterministically.

Usage: python3 make_webp_fixtures.py OUT_DIR

Plan 10 N7: Gufo's WebP decode drops alpha without compositing and ignores the
EXIF orientation, so the extension refuses WebP files that declare alpha or an
orientation other than 1. These files exercise that through PrepareImage
(tests/image_test.cpp). Each is a 6x4 drawing with distinct pixels, written by
Pillow's WebP plugin (libwebp); own work, no third-party content. Prints one
line per file: name, size, SHA-256, and what Pillow itself reads back (mode,
size after ImageOps.exif_transpose), which is what the test expects.
"""

import hashlib
import io
import pathlib
import sys

from PIL import Image, ImageOps


def drawing(mode):
    image = Image.new(mode, (6, 4))
    for y in range(4):
        for x in range(6):
            colour = (40 * x, 60 * y, 200 - 30 * x)
            if mode == "RGBA":
                colour += (255 if x < 3 else 64 * y,)
            image.putpixel((x, y), colour)
    return image


def exif(orientation):
    data = Image.Exif()
    data[0x0112] = orientation
    return data.tobytes()


FILES = {
    # Accepted: opaque, lossless and lossy; EXIF orientation 1.
    "webp-opaque-lossless.webp": (drawing("RGB"), {"lossless": True}),
    "webp-opaque-lossy.webp": (drawing("RGB"), {"quality": 90}),
    "webp-exif-orientation-1.webp": (drawing("RGB"), {"quality": 90, "exif": exif(1)}),
    # Refused: alpha (lossless: VP8L alpha bit; lossy: VP8X + ALPH), EXIF orientation 6.
    "webp-alpha-lossless.webp": (drawing("RGBA"), {"lossless": True}),
    "webp-alpha-lossy.webp": (drawing("RGBA"), {"quality": 90}),
    "webp-exif-orientation-6.webp": (drawing("RGB"), {"quality": 90, "exif": exif(6)}),
}


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    out = pathlib.Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    for name, (image, options) in FILES.items():
        buffer = io.BytesIO()
        image.save(buffer, "WEBP", method=4, **options)
        data = buffer.getvalue()
        (out / name).write_bytes(data)
        back = Image.open(io.BytesIO(data))
        back.load()
        turned = ImageOps.exif_transpose(back)
        print(f"{name} {len(data)} {hashlib.sha256(data).hexdigest()} "
              f"mode={back.mode} size={back.size[0]}x{back.size[1]} "
              f"after_exif_transpose={turned.size[0]}x{turned.size[1]}")


if __name__ == "__main__":
    main()
