import struct
import unittest

from server.img2img_scale import (
    compute_img2img_encode_dimensions,
    img2img_encode_size,
    read_image_dimensions,
    round_down_to_multiple_of_8,
)
from server.backends.comfyui import ComfyUIBackend
from server.backends.base import GenerationParams


def _minimal_png(width: int, height: int) -> bytes:
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    ihdr_chunk = b"IHDR" + ihdr
    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", 0)

    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IEND", b"")


class Img2ImgScaleLogicTests(unittest.TestCase):
    def test_round_down_to_multiple_of_8(self) -> None:
        self.assertEqual(round_down_to_multiple_of_8(1023), 1016)
        self.assertEqual(round_down_to_multiple_of_8(1024), 1024)
        self.assertEqual(round_down_to_multiple_of_8(7), 8)

    def test_sean_photo_downscales_to_generation_box(self) -> None:
        # 4284×5712 photo, 1024×1024 generation target (default SDXL-ish box)
        result = compute_img2img_encode_dimensions(4284, 5712, 1024, 1024)
        self.assertIsNotNone(result)
        enc_w, enc_h = result
        self.assertEqual(enc_w % 8, 0)
        self.assertEqual(enc_h % 8, 0)
        self.assertLessEqual(enc_w, 1024)
        self.assertLessEqual(enc_h, 1024)
        self.assertGreater(enc_w, 700)
        self.assertEqual(enc_h, 1024)

    def test_small_image_unchanged(self) -> None:
        self.assertIsNone(compute_img2img_encode_dimensions(768, 1024, 1024, 1024))
        self.assertIsNone(compute_img2img_encode_dimensions(1024, 1024, 1024, 1024))

    def test_never_upscales(self) -> None:
        self.assertIsNone(compute_img2img_encode_dimensions(512, 512, 1024, 1024))

    def test_read_png_dimensions(self) -> None:
        data = _minimal_png(4284, 5712)
        self.assertEqual(read_image_dimensions(data), (4284, 5712))

    def test_unreadable_image_does_not_raise(self) -> None:
        self.assertIsNone(read_image_dimensions(b"not a supported image"))
        self.assertIsNone(img2img_encode_size(b"not a supported image", 1024, 1024))


class Img2ImgWorkflowDownscaleTests(unittest.TestCase):
    def setUp(self) -> None:
        self.backend = ComfyUIBackend("http://127.0.0.1:8188")

    def test_workflow_without_downscale_skips_image_scale(self) -> None:
        workflow = self.backend._build_img2img_workflow(
            GenerationParams(prompt="test", width=1024, height=1024),
            "source.png",
            encode_size=None,
        )
        self.assertNotIn("15", workflow)
        self.assertEqual(workflow["11"]["inputs"]["pixels"], ["10", 0])

    def test_workflow_with_downscale_inserts_image_scale(self) -> None:
        workflow = self.backend._build_img2img_workflow(
            GenerationParams(prompt="test", width=1024, height=1024),
            "source.png",
            encode_size=(768, 1024),
        )
        self.assertEqual(workflow["15"]["class_type"], "ImageScale")
        self.assertEqual(workflow["15"]["inputs"]["width"], 768)
        self.assertEqual(workflow["15"]["inputs"]["height"], 1024)
        self.assertEqual(workflow["15"]["inputs"]["crop"], "disabled")
        self.assertEqual(workflow["11"]["inputs"]["pixels"], ["15", 0])


if __name__ == "__main__":
    unittest.main()