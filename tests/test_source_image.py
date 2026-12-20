import base64
import shutil
import struct
import unittest
import zlib
from pathlib import Path

from server.img2img_scale import img2img_encode_size, read_image_dimensions
from server.source_image import (
    _convert_with_ffmpeg,
    convert_heic_to_png,
    heic_decoder_available,
    is_heic,
    prepare_source_image_b64,
)

FIXTURES = Path(__file__).resolve().parent / "fixtures"


def _png_pixels(png: bytes) -> tuple[int, int, bytes]:
    if png[:8] != b"\x89PNG\r\n\x1a\n":
        raise AssertionError("not a PNG")
    offset = 8
    width = height = None
    idat = bytearray()
    while offset + 8 <= len(png):
        length = struct.unpack(">I", png[offset : offset + 4])[0]
        tag = png[offset + 4 : offset + 8]
        data = png[offset + 8 : offset + 8 + length]
        if tag == b"IHDR":
            width, height, bit_depth, color_type = struct.unpack(">IIBB", data[:10])
            if bit_depth != 8 or color_type not in (2, 6):
                raise AssertionError(f"unexpected PNG format {bit_depth=} {color_type=}")
            channels = 3 if color_type == 2 else 4
        elif tag == b"IDAT":
            idat.extend(data)
        elif tag == b"IEND":
            break
        offset += 12 + length
    if width is None or height is None:
        raise AssertionError("PNG missing IHDR")
    raw = zlib.decompress(bytes(idat))
    stride = width * channels
    rows = []
    cursor = 0
    prev = bytearray(stride)
    for _ in range(height):
        filter_type = raw[cursor]
        cursor += 1
        row = bytearray(raw[cursor : cursor + stride])
        cursor += stride
        if filter_type == 1:
            for i in range(stride):
                left = row[i - channels] if i >= channels else 0
                row[i] = (row[i] + left) & 255
        elif filter_type == 2:
            for i in range(stride):
                row[i] = (row[i] + prev[i]) & 255
        elif filter_type == 3:
            for i in range(stride):
                left = row[i - channels] if i >= channels else 0
                row[i] = (row[i] + ((left + prev[i]) // 2)) & 255
        elif filter_type == 4:
            for i in range(stride):
                a = row[i - channels] if i >= channels else 0
                b = prev[i]
                c = prev[i - channels] if i >= channels else 0
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pr = a if pa <= pb and pa <= pc else (b if pb <= pc else c)
                row[i] = (row[i] + pr) & 255
        elif filter_type != 0:
            raise AssertionError(f"unsupported PNG filter {filter_type}")
        rows.append(bytes(row))
        prev = row
    rgb = bytearray()
    for row in rows:
        if channels == 3:
            rgb.extend(row)
        else:
            for i in range(0, len(row), 4):
                rgb.extend(row[i : i + 3])
    return width, height, bytes(rgb)


def _pixel(rgb: bytes, width: int, x: int, y: int) -> tuple[int, int, int]:
    i = (y * width + x) * 3
    return rgb[i], rgb[i + 1], rgb[i + 2]


class UnknownFormatFallbackTests(unittest.TestCase):
    def test_unknown_bytes_do_not_raise(self) -> None:
        self.assertIsNone(read_image_dimensions(b"not-an-image"))
        self.assertIsNone(read_image_dimensions(b"BM"))  # truncated BMP
        self.assertIsNone(read_image_dimensions(b"GIF89a"))  # truncated GIF
        self.assertIsNone(img2img_encode_size(b"GIF89a", 1024, 1024))

    def test_gif_header_still_readable(self) -> None:
        header = b"GIF89a" + struct.pack("<HH", 640, 480) + b"\x00" * 4
        self.assertEqual(read_image_dimensions(header), (640, 480))

    def test_unknown_size_keeps_direct_vae_encode(self) -> None:
        encode_size = img2img_encode_size(b"xxxxTIFF-or-other", 1024, 1024)
        self.assertIsNone(encode_size)


class HeicConversionTests(unittest.TestCase):
    def test_detects_heic_fixture(self) -> None:
        data = (FIXTURES / "plain.heic").read_bytes()
        self.assertTrue(is_heic(data))
        self.assertFalse(is_heic(b"\x89PNG\r\n\x1a\n" + b"\x00" * 16))

    def test_non_heic_base64_passes_through(self) -> None:
        png = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16
        b64 = base64.b64encode(png).decode("ascii")
        self.assertEqual(prepare_source_image_b64(b64), b64)

    def test_ffmpeg_counts_as_available_decoder(self) -> None:
        if not shutil.which("ffmpeg"):
            self.skipTest("ffmpeg not on PATH")
        self.assertTrue(heic_decoder_available())

    def test_ffmpeg_failure_records_stderr(self) -> None:
        if not shutil.which("ffmpeg"):
            self.skipTest("ffmpeg not on PATH")
        errors: list[str] = []
        # Not a HEIC file; ffmpeg should fail and the error list should keep stderr.
        result = _convert_with_ffmpeg(b"not-a-heic", errors)
        if result is not None:
            self.skipTest("this ffmpeg accepted non-HEIC bytes")
        self.assertTrue(errors)
        self.assertTrue(errors[0].startswith("ffmpeg:"))
        self.assertGreater(len(errors[0]), len("ffmpeg: "))

    @unittest.skipUnless(heic_decoder_available(), "no local HEIC decoder")
    def test_plain_heic_converts_to_png(self) -> None:
        png = convert_heic_to_png((FIXTURES / "plain.heic").read_bytes())
        width, height, rgb = _png_pixels(png)
        self.assertEqual((width, height), (64, 32))
        # Top-left marker is green in the unrotated source.
        r, g, b = _pixel(rgb, width, 2, 2)
        self.assertGreater(g, r)
        self.assertGreater(g, b)

    @unittest.skipUnless(heic_decoder_available(), "no local HEIC decoder")
    def test_oriented_heic_is_rotated_upright(self) -> None:
        png = convert_heic_to_png((FIXTURES / "iphone_oriented.heic").read_bytes())
        width, height, rgb = _png_pixels(png)
        # EXIF orientation 6: 64x32 stored pixels display as 32x64.
        self.assertEqual((width, height), (32, 64))
        # Original top-left green marker lands at the top-right after 90° CW.
        r, g, b = _pixel(rgb, width, width - 3, 2)
        self.assertGreater(g, r)
        self.assertGreater(g, b)

    @unittest.skipUnless(heic_decoder_available(), "no local HEIC decoder")
    def test_converted_heic_still_downscales_when_large(self) -> None:
        png = convert_heic_to_png((FIXTURES / "plain.heic").read_bytes())
        # Fixture is 64x32, already inside a 1024 box.
        self.assertIsNone(img2img_encode_size(png, 1024, 1024))
        # A converted image larger than the box still scales down.
        self.assertEqual(img2img_encode_size(png, 32, 32), (32, 16))

    @unittest.skipUnless(heic_decoder_available(), "no local HEIC decoder")
    def test_prepare_heic_base64_returns_png(self) -> None:
        raw = (FIXTURES / "iphone_oriented.heic").read_bytes()
        prepared = prepare_source_image_b64(base64.b64encode(raw).decode("ascii"))
        png = base64.b64decode(prepared)
        self.assertTrue(png.startswith(b"\x89PNG\r\n\x1a\n"))
        self.assertEqual(read_image_dimensions(png), (32, 64))


if __name__ == "__main__":
    unittest.main()
