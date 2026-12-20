import unittest
from unittest.mock import AsyncMock

from server.backends.base import GenerationParams, GenerationResult
from server.backends.comfyui import ComfyUIBackend
from server.checkpoint_arch import detect_checkpoint_arch, looks_like_sdxl
from server.face_preserve import (
    FACE_DETAIL_DENOISE,
    FACE_PRESERVE_MIN_DENOISE,
    face_preserve_denoise,
    plan_face_preserve,
)


def _object_info(
    *,
    faceid_nodes: bool = True,
    ipadapter_files: list[str] | None = None,
    lora_files: list[str] | None = None,
    clip_vision_files: list[str] | None = None,
) -> dict:
    info: dict = {
        "CheckpointLoaderSimple": {"input": {"required": {"ckpt_name": [["juggernautXL_ragnarokBy.safetensors"]]}}},
        "KSampler": {"input": {"required": {"sampler_name": [["euler"]], "scheduler": [["normal"]]}}},
        "LoraLoader": {"input": {"required": {"lora_name": [lora_files or []]}}},
        "CLIPVisionLoader": {"input": {"required": {"clip_name": [clip_vision_files or []]}}},
        "IPAdapterModelLoader": {"input": {"required": {"ipadapter_file": [ipadapter_files or []]}}},
    }
    if faceid_nodes:
        info["IPAdapterUnifiedLoaderFaceID"] = {"input": {"required": {}}}
        info["IPAdapterFaceID"] = {"input": {"required": {}}}
    return info


PLUS_V2_INFO = _object_info(
    ipadapter_files=["ip-adapter-faceid-plusv2_sdxl.bin"],
    lora_files=["ip-adapter-faceid-plusv2_sdxl_lora.safetensors"],
    clip_vision_files=["CLIP-ViT-H-14-laion2B-s32B-b79K.safetensors"],
)


class FacePreservePlanTests(unittest.TestCase):
    def test_sdxl_checkpoint_detects_juggernaut(self) -> None:
        self.assertTrue(looks_like_sdxl("juggernautXL_ragnarokBy.safetensors"))
        self.assertFalse(looks_like_sdxl("dreamshaper_sd15.safetensors"))

    def test_realistic_vision_is_sd15(self) -> None:
        self.assertEqual(detect_checkpoint_arch("realisticVisionV60B1_v60B1VAE.safetensors"), "sd15")
        self.assertFalse(looks_like_sdxl("realisticVisionV60B1_v60B1VAE.safetensors"))
        self.assertEqual(detect_checkpoint_arch("dreamshaperXL_v21.safetensors"), "sdxl")

    def test_off_keeps_vanilla_path(self) -> None:
        plan = plan_face_preserve(PLUS_V2_INFO, checkpoint="juggernautXL_ragnarokBy.safetensors", keep_face=False)
        self.assertFalse(plan.available)
        self.assertIn("off", plan.reason.lower())

    def test_missing_nodes_are_unavailable(self) -> None:
        plan = plan_face_preserve(
            _object_info(faceid_nodes=False),
            checkpoint="juggernautXL_ragnarokBy.safetensors",
        )
        self.assertFalse(plan.available)
        self.assertIn("0.49", plan.reason)

    def test_plus_v2_is_preferred_for_sdxl(self) -> None:
        plan = plan_face_preserve(
            PLUS_V2_INFO,
            checkpoint="juggernautXL_ragnarokBy.safetensors",
            denoise=0.55,
        )
        self.assertTrue(plan.available)
        self.assertEqual(plan.preset, "FACEID PLUS V2")
        self.assertEqual(plan.denoise, FACE_PRESERVE_MIN_DENOISE)

    def test_base_faceid_used_when_plus_v2_missing(self) -> None:
        info = _object_info(
            ipadapter_files=["ip-adapter-faceid_sdxl.bin"],
            lora_files=["ip-adapter-faceid_sdxl_lora.safetensors"],
        )
        plan = plan_face_preserve(info, checkpoint="juggernautXL_ragnarokBy.safetensors", denoise=0.9)
        self.assertTrue(plan.available)
        self.assertEqual(plan.preset, "FACEID")
        self.assertEqual(plan.denoise, 0.9)

    def test_sdxl_does_not_use_sd15_faceid_files(self) -> None:
        info = _object_info(
            ipadapter_files=["ip-adapter-faceid-plusv2_sd15.bin"],
            lora_files=["ip-adapter-faceid-plusv2_sd15_lora.safetensors"],
            clip_vision_files=["CLIP-ViT-H-14-laion2B-s32B-b79K.safetensors"],
        )
        plan = plan_face_preserve(info, checkpoint="juggernautXL_ragnarokBy.safetensors")
        self.assertFalse(plan.available)

    def test_nodes_without_models_are_unavailable(self) -> None:
        plan = plan_face_preserve(_object_info(), checkpoint="juggernautXL_ragnarokBy.safetensors")
        self.assertFalse(plan.available)
        self.assertIn("were not found", plan.reason)

    def test_realistic_vision_does_not_use_sdxl_faceid_files(self) -> None:
        plan = plan_face_preserve(
            PLUS_V2_INFO,
            checkpoint="realisticVisionV60B1_v60B1VAE.safetensors",
        )
        self.assertFalse(plan.available)
        self.assertFalse(plan.is_sdxl)
        self.assertIn("SD 1.5", plan.reason)
        self.assertIn("ip-adapter-faceid-plusv2_sd15.bin", plan.reason)
        self.assertIn("Plain img2img", plan.reason)

    def test_sd15_plus_v2_files_enable_keep_face(self) -> None:
        info = _object_info(
            ipadapter_files=["ip-adapter-faceid-plusv2_sd15.bin"],
            lora_files=["ip-adapter-faceid-plusv2_sd15_lora.safetensors"],
            clip_vision_files=["CLIP-ViT-H-14-laion2B-s32B-b79K.safetensors"],
        )
        plan = plan_face_preserve(info, checkpoint="realisticVisionV60B1_v60B1VAE.safetensors")
        self.assertTrue(plan.available)
        self.assertEqual(plan.preset, "FACEID PLUS V2")
        self.assertFalse(plan.is_sdxl)
        self.assertEqual(plan.weight_faceidv2, 2.0)

    def test_denoise_floor_only_raises_low_values(self) -> None:
        self.assertEqual(face_preserve_denoise(0.25), FACE_PRESERVE_MIN_DENOISE)
        self.assertEqual(face_preserve_denoise(0.55), FACE_PRESERVE_MIN_DENOISE)
        self.assertEqual(face_preserve_denoise(0.91), 0.91)


class FacePreserveWorkflowTests(unittest.TestCase):
    def setUp(self) -> None:
        self.backend = ComfyUIBackend("http://127.0.0.1:8188")
        self.params = GenerationParams(
            prompt="playing outside in the rain",
            mode="img2img",
            denoise=0.55,
            model="juggernautXL_ragnarokBy.safetensors",
            width=1024,
            height=1024,
            keep_face=True,
        )

    def test_vanilla_img2img_unchanged_without_faceid(self) -> None:
        workflow = self.backend._build_img2img_workflow(self.params, "source.png", encode_size=(768, 1024))
        self.assertNotIn("20", workflow)
        self.assertNotIn("21", workflow)
        self.assertEqual(workflow["3"]["inputs"]["model"], ["4", 0])
        self.assertEqual(workflow["3"]["inputs"]["denoise"], 0.55)
        self.assertEqual(workflow["11"]["inputs"]["pixels"], ["15", 0])
        self.assertEqual(workflow["15"]["class_type"], "ImageScale")
        self.assertNotIn("31", workflow)

    def test_faceid_workflow_uses_scaled_source_and_raises_denoise(self) -> None:
        plan = plan_face_preserve(
            PLUS_V2_INFO,
            checkpoint=self.params.model,
            denoise=self.params.denoise,
        )
        workflow = self.backend._build_img2img_workflow(
            self.params,
            "source.png",
            encode_size=(768, 1024),
            faceid=plan,
        )
        self.assertEqual(workflow["20"]["class_type"], "IPAdapterUnifiedLoaderFaceID")
        self.assertEqual(workflow["20"]["inputs"]["preset"], "FACEID PLUS V2")
        self.assertEqual(workflow["20"]["inputs"]["lora_strength"], 0.6)
        self.assertEqual(workflow["21"]["class_type"], "IPAdapterFaceID")
        self.assertEqual(workflow["21"]["inputs"]["image"], ["10", 0])
        self.assertEqual(workflow["21"]["inputs"]["weight"], 1.0)
        self.assertEqual(workflow["21"]["inputs"]["weight_faceidv2"], 2.0)
        self.assertEqual(workflow["3"]["inputs"]["model"], ["21", 0])
        self.assertEqual(workflow["3"]["inputs"]["denoise"], FACE_PRESERVE_MIN_DENOISE)
        self.assertEqual(workflow["15"]["inputs"]["width"], 768)
        self.assertEqual(workflow["11"]["inputs"]["pixels"], ["15", 0])
        self.assertEqual(workflow["31"]["inputs"]["denoise"], FACE_DETAIL_DENOISE)
        self.assertEqual(workflow["31"]["inputs"]["latent_image"], ["30", 0])
        self.assertEqual(workflow["9"]["inputs"]["images"], ["32", 0])


class FacePreserveGenerateFallbackTests(unittest.IsolatedAsyncioTestCase):
    async def test_missing_faceid_runs_plain_img2img(self) -> None:
        backend = ComfyUIBackend("http://127.0.0.1:8188")
        backend._object_info = _object_info(faceid_nodes=False)
        backend._fetch_object_info = AsyncMock(return_value=backend._object_info)
        backend._default_checkpoint = lambda: "juggernautXL_ragnarokBy.safetensors"  # type: ignore[method-assign]
        captured: list[dict] = []

        async def fake_run(workflow, params, expect_video=False):
            captured.append(workflow)
            return GenerationResult(images=["img"], seeds=[1], metadata={})

        backend._run_workflow = fake_run  # type: ignore[method-assign]
        params = GenerationParams(prompt="playing", mode="img2img", denoise=0.55, keep_face=True, init_image="x")
        result = await backend._generate_img2img(params, "source.png", None)
        self.assertEqual(result.metadata["face_preserve"], "unavailable")
        self.assertEqual(len(captured), 1)
        self.assertNotIn("20", captured[0])
        self.assertNotIn("31", captured[0])
        self.assertEqual(captured[0]["3"]["inputs"]["denoise"], 0.55)

    async def test_faceid_runtime_error_falls_back(self) -> None:
        backend = ComfyUIBackend("http://127.0.0.1:8188")
        backend._object_info = PLUS_V2_INFO
        backend._fetch_object_info = AsyncMock(return_value=PLUS_V2_INFO)
        backend._default_checkpoint = lambda: "juggernautXL_ragnarokBy.safetensors"  # type: ignore[method-assign]
        calls: list[dict] = []

        async def fake_run(workflow, params, expect_video=False):
            calls.append(workflow)
            if "20" in workflow:
                raise RuntimeError("InsightFace is not installed")
            return GenerationResult(images=["img"], seeds=[1], metadata={})

        backend._run_workflow = fake_run  # type: ignore[method-assign]
        params = GenerationParams(
            prompt="playing outside in the rain",
            mode="img2img",
            denoise=0.55,
            keep_face=True,
            model="juggernautXL_ragnarokBy.safetensors",
        )
        result = await backend._generate_img2img(params, "source.png", (768, 1024))
        self.assertEqual(result.metadata["face_preserve"], "fallback")
        self.assertEqual(len(calls), 2)
        self.assertIn("20", calls[0])
        self.assertNotIn("20", calls[1])
        self.assertEqual(calls[1]["3"]["inputs"]["denoise"], 0.55)
        self.assertEqual(calls[1]["15"]["class_type"], "ImageScale")

    async def test_sd15_checkpoint_falls_back_when_only_sdxl_faceid_exists(self) -> None:
        backend = ComfyUIBackend("http://127.0.0.1:8188")
        backend._object_info = PLUS_V2_INFO
        backend._fetch_object_info = AsyncMock(return_value=PLUS_V2_INFO)
        captured: list[dict] = []

        async def fake_run(workflow, params, expect_video=False):
            captured.append(workflow)
            return GenerationResult(images=["img"], seeds=[1], metadata={})

        backend._run_workflow = fake_run  # type: ignore[method-assign]
        params = GenerationParams(
            prompt="playing outside in the rain",
            mode="img2img",
            denoise=0.55,
            keep_face=True,
            model="realisticVisionV60B1_v60B1VAE.safetensors",
        )
        result = await backend._generate_img2img(params, "source.png", None)
        self.assertEqual(result.metadata["face_preserve"], "unavailable")
        self.assertIn("ip-adapter-faceid-plusv2_sd15.bin", result.metadata["face_preserve_detail"])
        self.assertEqual(len(captured), 1)
        self.assertNotIn("20", captured[0])
        self.assertEqual(captured[0]["3"]["inputs"]["denoise"], 0.55)

    async def test_keep_face_off_skips_faceid_even_when_installed(self) -> None:
        backend = ComfyUIBackend("http://127.0.0.1:8188")
        backend._fetch_object_info = AsyncMock(return_value=PLUS_V2_INFO)
        captured: list[dict] = []

        async def fake_run(workflow, params, expect_video=False):
            captured.append(workflow)
            return GenerationResult(images=["img"], seeds=[1], metadata={})

        backend._run_workflow = fake_run  # type: ignore[method-assign]
        params = GenerationParams(prompt="playing", mode="img2img", denoise=0.25, keep_face=False)
        result = await backend._generate_img2img(params, "source.png", None)
        self.assertEqual(result.metadata["face_preserve"], "off")
        self.assertNotIn("21", captured[0])
        self.assertEqual(captured[0]["3"]["inputs"]["denoise"], 0.25)


class HistoryErrorTests(unittest.TestCase):
    def test_history_error_reads_execution_message(self) -> None:
        error = ComfyUIBackend._history_error(
            {
                "status": {
                    "status_str": "error",
                    "messages": [
                        ["execution_error", {"exception_message": "insightface is required"}],
                    ],
                }
            }
        )
        self.assertIn("insightface is required", error or "")

    def test_success_history_is_not_an_error(self) -> None:
        self.assertIsNone(ComfyUIBackend._history_error({"status": {"status_str": "success"}}))


if __name__ == "__main__":
    unittest.main()
