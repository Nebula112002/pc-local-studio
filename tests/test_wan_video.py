import unittest
from unittest.mock import AsyncMock

from server.backends.base import GenerationParams, GenerationResult
from server.backends.comfyui import ComfyUIBackend
from server.wan_video import (
    WAN_TEXT_ENCODER,
    WAN_VAE_14B,
    list_video_models,
    resolve_wan_bundle,
    wan_dimensions,
    wan_length,
)


STILL_CHECKPOINTS = [
    "cyberrealistic_final.safetensors",
    "epicrealismXL_pureFix.safetensors",
    "juggernautXL_ragnarokBy.safetensors",
    "realisticVisionV60B1_v60B1VAE.safetensors",
]

WAN_UNETS = [
    "wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors",
    "wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors",
    "wan2.2_t2v_high_noise_14B_fp8_scaled.safetensors",
    "wan2.2_t2v_low_noise_14B_fp8_scaled.safetensors",
]

WAN_LORAS = [
    "wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors",
    "wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors",
    "wan2.2_t2v_lightx2v_4steps_lora_v1.1_high_noise.safetensors",
    "wan2.2_t2v_lightx2v_4steps_lora_v1.1_low_noise.safetensors",
]


def wan_object_info(
    *,
    clips: list[str] | None = None,
    vaes: list[str] | None = None,
    unets: list[str] | None = None,
    loras: list[str] | None = None,
    svd: list[str] | None = None,
    image_only: list[str] | None = None,
) -> dict:
    image_only_ckpts = image_only if image_only is not None else (svd or STILL_CHECKPOINTS)
    return {
        "CheckpointLoaderSimple": {"input": {"required": {"ckpt_name": [STILL_CHECKPOINTS]}}},
        "KSampler": {"input": {"required": {"sampler_name": [["euler"]], "scheduler": [["normal", "simple"]]}}},
        "ImageOnlyCheckpointLoader": {"input": {"required": {"ckpt_name": [image_only_ckpts]}}},
        "UNETLoader": {"input": {"required": {"unet_name": [unets if unets is not None else WAN_UNETS]}}},
        "CLIPLoader": {
            "input": {
                "required": {
                    "clip_name": [clips if clips is not None else [WAN_TEXT_ENCODER]],
                }
            }
        },
        "VAELoader": {
            "input": {
                "required": {
                    "vae_name": [vaes if vaes is not None else [WAN_VAE_14B, "wan2.2_vae.safetensors"]],
                }
            }
        },
        "LoraLoaderModelOnly": {"input": {"required": {"lora_name": [loras if loras is not None else WAN_LORAS]}}},
        "LoraLoader": {"input": {"required": {"lora_name": [loras if loras is not None else WAN_LORAS]}}},
        "WanImageToVideo": {"input": {"required": {}}},
        "EmptyHunyuanLatentVideo": {"input": {"required": {}}},
        "ModelSamplingSD3": {"input": {"required": {}}},
        "KSamplerAdvanced": {"input": {"required": {}}},
        "CreateVideo": {"input": {"required": {}}},
        "SaveVideo": {"input": {"required": {}}},
        "SVD_img2vid_Conditioning": {"input": {"required": {}}},
    }


def _params(**overrides) -> GenerationParams:
    base = dict(
        prompt="a person walking in the rain",
        mode="img2video",
        width=1024,
        height=576,
        frames=25,
        fps=8,
        seed=42,
        video_model=None,
    )
    base.update(overrides)
    return GenerationParams(**base)


class WanVideoListTests(unittest.TestCase):
    def test_video_models_exclude_still_checkpoints(self) -> None:
        models = list_video_models(wan_object_info())
        self.assertIn("wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors", models)
        self.assertIn("wan2.2_t2v_high_noise_14B_fp8_scaled.safetensors", models)
        for still in STILL_CHECKPOINTS:
            self.assertNotIn(still, models)

    def test_svd_checkpoint_is_listed_when_present(self) -> None:
        models = list_video_models(wan_object_info(svd=["svd_xt.safetensors"], image_only=["svd_xt.safetensors"]))
        self.assertIn("svd_xt.safetensors", models)
        self.assertNotIn("cyberrealistic_final.safetensors", models)

    def test_missing_text_encoder_names_file_and_folder(self) -> None:
        with self.assertRaises(RuntimeError) as ctx:
            resolve_wan_bundle(wan_object_info(clips=["clip_l.safetensors"]), mode="img2video", video_model=None)
        message = str(ctx.exception)
        self.assertIn(WAN_TEXT_ENCODER, message)
        self.assertIn("text_encoders", message)
        self.assertNotIn("NoneType", message)

    def test_missing_vae_names_wan_21_vae(self) -> None:
        with self.assertRaises(RuntimeError) as ctx:
            resolve_wan_bundle(
                wan_object_info(vaes=["wan2.2_vae.safetensors"]),
                mode="img2video",
                video_model=None,
            )
        self.assertIn(WAN_VAE_14B, str(ctx.exception))
        self.assertIn("vae", str(ctx.exception))

    def test_wan_size_and_length_fit_12gb(self) -> None:
        width, height = wan_dimensions(1024, 576)
        self.assertLessEqual(width * height, 832 * 480)
        self.assertEqual(width % 16, 0)
        self.assertEqual(height % 16, 0)
        self.assertEqual(wan_length(25), 25)
        self.assertEqual(wan_length(8), 9)
        self.assertLessEqual(wan_length(120), 49)


class WanWorkflowTests(unittest.TestCase):
    def setUp(self) -> None:
        self.backend = ComfyUIBackend("http://127.0.0.1:8188")
        self.backend._object_info = wan_object_info()

    def test_img2video_uses_wan_i2v_not_svd(self) -> None:
        workflow = self.backend._build_wan_workflow(_params(), "source.png")
        class_types = {node["class_type"] for node in workflow.values()}
        self.assertIn("WanImageToVideo", class_types)
        self.assertIn("UNETLoader", class_types)
        self.assertNotIn("ImageOnlyCheckpointLoader", class_types)
        self.assertNotIn("SVD_img2vid_Conditioning", class_types)
        self.assertEqual(workflow["1"]["inputs"]["unet_name"], WAN_UNETS[0])
        self.assertEqual(workflow["2"]["inputs"]["unet_name"], WAN_UNETS[1])
        self.assertEqual(workflow["3"]["inputs"]["clip_name"], WAN_TEXT_ENCODER)
        self.assertEqual(workflow["3"]["inputs"]["type"], "wan")
        self.assertEqual(workflow["3"]["inputs"]["device"], "cpu")
        self.assertEqual(workflow["4"]["inputs"]["vae_name"], WAN_VAE_14B)
        self.assertEqual(workflow["7"]["inputs"]["lora_name"], WAN_LORAS[0])
        self.assertEqual(workflow["8"]["inputs"]["lora_name"], WAN_LORAS[1])
        self.assertEqual(workflow["13"]["inputs"]["steps"], 4)
        self.assertEqual(workflow["13"]["inputs"]["cfg"], 1.0)
        self.assertEqual(workflow["13"]["inputs"]["end_at_step"], 2)
        self.assertEqual(workflow["12"]["inputs"]["length"], 25)
        self.assertNotIn("clip_vision_output", workflow["12"]["inputs"])

    def test_txt2video_uses_wan_t2v_pair(self) -> None:
        workflow = self.backend._build_wan_workflow(_params(mode="txt2video"))
        self.assertEqual(workflow["1"]["inputs"]["unet_name"], WAN_UNETS[2])
        self.assertEqual(workflow["2"]["inputs"]["unet_name"], WAN_UNETS[3])
        self.assertEqual(workflow["12"]["class_type"], "EmptyHunyuanLatentVideo")
        self.assertEqual(workflow["7"]["inputs"]["lora_name"], WAN_LORAS[2])

    def test_saved_still_checkpoint_is_ignored(self) -> None:
        workflow = self.backend._build_wan_workflow(
            _params(video_model="cyberrealistic_final.safetensors"),
            "source.png",
        )
        self.assertEqual(workflow["1"]["inputs"]["unet_name"], WAN_UNETS[0])

    def test_svd_workflow_still_loads_svd_checkpoint(self) -> None:
        self.backend._object_info = wan_object_info(
            svd=["svd_xt.safetensors"],
            image_only=["svd_xt.safetensors", *STILL_CHECKPOINTS],
        )
        workflow = self.backend._build_svd_workflow(_params(video_model="svd_xt.safetensors"), "source.png")
        self.assertEqual(workflow["1"]["class_type"], "ImageOnlyCheckpointLoader")
        self.assertEqual(workflow["1"]["inputs"]["ckpt_name"], "svd_xt.safetensors")
        self.assertEqual(workflow["3"]["class_type"], "SVD_img2vid_Conditioning")

    def test_svd_workflow_does_not_load_still_checkpoint(self) -> None:
        self.backend._object_info = wan_object_info(image_only=STILL_CHECKPOINTS)
        with self.assertRaises(RuntimeError) as ctx:
            self.backend._build_svd_workflow(_params(video_model="cyberrealistic_final.safetensors"), "source.png")
        self.assertIn("SVD", str(ctx.exception))

    def test_img2img_workflow_is_unchanged(self) -> None:
        workflow = self.backend._build_img2img_workflow(
            GenerationParams(prompt="portrait", mode="img2img", denoise=0.55, seed=7),
            "source.png",
        )
        self.assertEqual(workflow["4"]["class_type"], "CheckpointLoaderSimple")
        self.assertEqual(workflow["11"]["class_type"], "VAEEncode")
        self.assertNotIn("WanImageToVideo", {node["class_type"] for node in workflow.values()})


class WanGenerateRoutingTests(unittest.IsolatedAsyncioTestCase):
    async def test_get_info_video_models_are_wan_not_stills(self) -> None:
        backend = ComfyUIBackend("http://127.0.0.1:8188")
        backend._fetch_object_info = AsyncMock(return_value=wan_object_info())
        info = await backend.get_info()
        self.assertIn("img2video", info.capabilities)
        self.assertIn("txt2video", info.capabilities)
        self.assertTrue(any("wan2.2_i2v" in name for name in info.video_models))
        for still in STILL_CHECKPOINTS:
            self.assertNotIn(still, info.video_models)

    async def test_missing_umt5_fails_before_comfy_execute(self) -> None:
        backend = ComfyUIBackend("http://127.0.0.1:8188")
        info = wan_object_info(clips=[])
        backend._fetch_object_info = AsyncMock(return_value=info)
        backend._upload_image = AsyncMock(return_value="source.png")
        ran = []

        async def fake_run(workflow, params, expect_video=False):
            ran.append(workflow)
            return GenerationResult(videos=["vid"], seeds=[1], metadata={})

        backend._run_workflow = fake_run  # type: ignore[method-assign]
        with self.assertRaises(RuntimeError) as ctx:
            await backend._generate_video(_params(init_image="aaaa"))
        self.assertIn(WAN_TEXT_ENCODER, str(ctx.exception))
        self.assertEqual(ran, [])

    async def test_selecting_svd_keeps_svd_path(self) -> None:
        backend = ComfyUIBackend("http://127.0.0.1:8188")
        info = wan_object_info(svd=["svd_xt.safetensors"], image_only=["svd_xt.safetensors"])
        backend._fetch_object_info = AsyncMock(return_value=info)
        backend._upload_image = AsyncMock(return_value="source.png")
        captured: list[dict] = []

        async def fake_run(workflow, params, expect_video=False):
            captured.append(workflow)
            return GenerationResult(videos=["vid"], seeds=[1], metadata={})

        backend._run_workflow = fake_run  # type: ignore[method-assign]
        result = await backend._generate_video(
            _params(init_image="aaaa", video_model="svd_xt.safetensors")
        )
        self.assertEqual(result.metadata["video_backend"], "svd")
        self.assertEqual(captured[0]["1"]["class_type"], "ImageOnlyCheckpointLoader")
        self.assertEqual(captured[0]["1"]["inputs"]["ckpt_name"], "svd_xt.safetensors")


if __name__ == "__main__":
    unittest.main()
