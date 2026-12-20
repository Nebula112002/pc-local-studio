import json
import tempfile
import unittest
from pathlib import Path

from fastapi import HTTPException

from server.checkpoint_arch import arch_from_safetensors_header, detect_checkpoint_arch
from server.main import GenerateRequest, generation_params_from_request
from server.prompt_compose import compose_img2img_prompt


class PromptComposeTests(unittest.TestCase):
    def test_combines_outfit_scene_action_and_prompt(self) -> None:
        composed = compose_img2img_prompt(
            "soft daylight, photorealistic",
            outfit="yellow raincoat and jeans",
            scene="rainy city sidewalk",
            action="walking under an umbrella",
        )
        self.assertEqual(
            composed,
            "walking under an umbrella, wearing yellow raincoat and jeans, rainy city sidewalk, soft daylight, photorealistic",
        )

    def test_prompt_box_alone_still_works(self) -> None:
        self.assertEqual(compose_img2img_prompt("playing outside in the rain"), "playing outside in the rain")

    def test_controls_alone_are_enough(self) -> None:
        self.assertEqual(
            compose_img2img_prompt("", outfit="denim jacket", scene="bookstore", action="reading"),
            "reading, wearing denim jacket, bookstore",
        )

    def test_does_not_repeat_scene_already_in_prompt(self) -> None:
        composed = compose_img2img_prompt(
            "rainy city sidewalk, cinematic",
            scene="rainy city sidewalk",
        )
        self.assertEqual(composed, "rainy city sidewalk, cinematic")

    def test_keeps_existing_wearing_prefix(self) -> None:
        composed = compose_img2img_prompt("portrait", outfit="wearing a wool coat")
        self.assertEqual(composed, "wearing a wool coat, portrait")


class GenerateRequestComposeTests(unittest.TestCase):
    def test_img2img_request_composes_controls(self) -> None:
        params = generation_params_from_request(
            GenerateRequest(
                prompt="natural light",
                mode="img2img",
                outfit="green sweater",
                scene="kitchen",
                action="cooking pasta",
            )
        )
        self.assertEqual(
            params.prompt,
            "cooking pasta, wearing green sweater, kitchen, natural light",
        )

    def test_txt2img_ignores_img2img_controls(self) -> None:
        params = generation_params_from_request(
            GenerateRequest(
                prompt="a cat",
                mode="txt2img",
                outfit="raincoat",
                scene="park",
                action="running",
            )
        )
        self.assertEqual(params.prompt, "a cat")

    def test_empty_img2img_prompt_is_rejected(self) -> None:
        with self.assertRaises(HTTPException) as raised:
            generation_params_from_request(GenerateRequest(prompt="", mode="img2img"))
        self.assertEqual(raised.exception.status_code, 400)


class SafetensorsArchTests(unittest.TestCase):
    def test_header_detects_sd15_and_sdxl(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sd15 = Path(tmp) / "rv.safetensors"
            sdxl = Path(tmp) / "jug.safetensors"
            self._write_header(sd15, {"cond_stage_model.transformer.text_model.embeddings.token_embedding.weight": {}})
            self._write_header(sdxl, {"conditioner.embedders.1.model.transformer.resblocks.0.attn.in_proj_weight": {}})
            self.assertEqual(arch_from_safetensors_header(sd15), "sd15")
            self.assertEqual(arch_from_safetensors_header(sdxl), "sdxl")
            self.assertEqual(detect_checkpoint_arch("mystery.safetensors", file_path=str(sd15)), "sd15")

    @staticmethod
    def _write_header(path: Path, tensors: dict) -> None:
        raw = json.dumps(tensors).encode("utf-8")
        path.write_bytes(len(raw).to_bytes(8, "little") + raw)


if __name__ == "__main__":
    unittest.main()
