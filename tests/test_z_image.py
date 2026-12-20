import unittest
from unittest.mock import AsyncMock

from server.backends.base import GenerationParams, GenerationResult
from server.backends.comfyui import ComfyUIBackend
from server.checkpoint_arch import detect_checkpoint_arch
from server.face_preserve import plan_face_preserve
from server.main import GenerateRequest, generation_params_from_request
from server.wan_video import list_video_models
from server.generation_defaults import GenerationDefaults
from server.z_image import (
    ZIMAGE_CLIP_TYPE,
    ZIMAGE_FACE_PRESERVE_REASON,
    ZIMAGE_NSFW_LORA,
    ZIMAGE_NSFW_LORA_MISSING,
    ZIMAGE_NSFW_LORA_STRENGTH,
    ZIMAGE_NSFW_MODEL,
    ZIMAGE_TEXT_ENCODER,
    ZIMAGE_VAE,
    is_hidden_image_checkpoint,
    is_z_image_name,
    list_image_models,
    preferred_image_model,
    resolve_z_image_clip_type,
    resolve_z_image_nsfw_lora,
    z_image_sampling,
)
from tests.test_face_preserve import PLUS_V2_INFO
from tests.test_wan_video import WAN_UNETS, wan_object_info


HIDDEN_SD15 = [
    "realisticVisionV60B1_v60B1VAE.safetensors",
    "cyberrealistic_final.safetensors",
]
SDXL_CHECKPOINTS = [
    "epicrealismXL_pureFix.safetensors",
    "juggernautXL_ragnarokBy.safetensors",
]
ZIMAGE_UNETS = [
    "z_image_turbo_bf16.safetensors",
    ZIMAGE_NSFW_MODEL,
]


def z_image_object_info(
    *,
    unets: list[str] | None = None,
    checkpoints: list[str] | None = None,
    clips: list[str] | None = None,
    vaes: list[str] | None = None,
    clip_types: list[str] | None = None,
    loras: list[str] | None = None,
) -> dict:
    info = wan_object_info(
        unets=[*(unets if unets is not None else ZIMAGE_UNETS), *WAN_UNETS],
        clips=clips if clips is not None else [ZIMAGE_TEXT_ENCODER, "umt5_xxl_fp8_e4m3fn_scaled.safetensors"],
        vaes=vaes if vaes is not None else [ZIMAGE_VAE, "wan_2.1_vae.safetensors"],
    )
    info["CheckpointLoaderSimple"] = {
        "input": {
            "required": {
                "ckpt_name": [checkpoints if checkpoints is not None else [*HIDDEN_SD15, *SDXL_CHECKPOINTS]],
            }
        }
    }
    info["CLIPLoader"]["input"]["required"]["type"] = [
        clip_types if clip_types is not None else ["stable_diffusion", "lumina2", "wan", "qwen_image"]
    ]
    info["ModelSamplingAuraFlow"] = {"input": {"required": {}}}
    info["EmptySD3LatentImage"] = {"input": {"required": {}}}
    info["ConditioningZeroOut"] = {"input": {"required": {}}}
    if loras is not None:
        info["LoraLoaderModelOnly"] = {"input": {"required": {"lora_name": [loras]}}}
        info["LoraLoader"] = {"input": {"required": {"lora_name": [loras]}}}
    return info


def nsfw_lora_object_info(**kwargs) -> dict:
    return z_image_object_info(loras=[ZIMAGE_NSFW_LORA, "wan2.2_t2v_lightx2v_4steps_lora_v1.1_high_noise.safetensors"], **kwargs)


class ZImageListTests(unittest.TestCase):
    def test_detects_turbo_diffusion_names(self) -> None:
        self.assertTrue(is_z_image_name(ZIMAGE_NSFW_MODEL))
        self.assertTrue(is_z_image_name("z_image_turbo_bf16.safetensors"))
        self.assertFalse(is_z_image_name("juggernautXL_ragnarokBy.safetensors"))
        self.assertEqual(detect_checkpoint_arch(ZIMAGE_NSFW_MODEL), "zimage")

    def test_image_list_includes_z_image_and_hides_sd15(self) -> None:
        models = list_image_models(z_image_object_info())
        self.assertIn(ZIMAGE_NSFW_MODEL, models)
        self.assertIn("z_image_turbo_bf16.safetensors", models)
        for sdxl in SDXL_CHECKPOINTS:
            self.assertIn(sdxl, models)
        for hidden in HIDDEN_SD15:
            self.assertNotIn(hidden, models)
            self.assertTrue(is_hidden_image_checkpoint(hidden))
            self.assertTrue(is_hidden_image_checkpoint(f"{hidden} [abc123]"))
        for wan in WAN_UNETS:
            self.assertNotIn(wan, models)

    def test_default_prefers_nsfw_then_other_z_image_then_sdxl(self) -> None:
        self.assertEqual(
            preferred_image_model(list_image_models(z_image_object_info())),
            ZIMAGE_NSFW_MODEL,
        )
        without_nsfw = list_image_models(z_image_object_info(unets=["z_image_turbo_bf16.safetensors"]))
        self.assertEqual(preferred_image_model(without_nsfw), "z_image_turbo_bf16.safetensors")
        sdxl_only = list_image_models(z_image_object_info(unets=[]))
        self.assertEqual(preferred_image_model(sdxl_only), "juggernautXL_ragnarokBy.safetensors")

    def test_clip_type_is_lumina2(self) -> None:
        self.assertEqual(resolve_z_image_clip_type(z_image_object_info()), ZIMAGE_CLIP_TYPE)
        self.assertEqual(ZIMAGE_CLIP_TYPE, "lumina2")

    def test_sdxl_defaults_are_replaced_for_z_image(self) -> None:
        sampling = z_image_sampling(30, 4.0, "dpmpp_2m", "karras")
        self.assertEqual(sampling["steps"], 8)
        self.assertEqual(sampling["cfg"], 1.0)
        self.assertEqual(sampling["sampler"], "res_multistep")
        self.assertEqual(sampling["scheduler"], "simple")
        kept = z_image_sampling(9, 1.0, "euler", "simple")
        self.assertEqual(kept["steps"], 9)
        self.assertEqual(kept["sampler"], "euler")


class ZImageWorkflowTests(unittest.TestCase):
    def setUp(self) -> None:
        self.backend = ComfyUIBackend("http://127.0.0.1:8188")
        self.backend._object_info = z_image_object_info()

    def test_txt2img_uses_diffusion_loaders_not_checkpoint(self) -> None:
        workflow = self.backend._build_txt2img_workflow(
            GenerationParams(
                prompt="a cat",
                model=ZIMAGE_NSFW_MODEL,
                steps=30,
                cfg_scale=4.0,
                sampler="dpmpp_2m",
                scheduler="karras",
                seed=7,
            )
        )
        class_types = {node["class_type"] for node in workflow.values()}
        self.assertIn("UNETLoader", class_types)
        self.assertNotIn("CheckpointLoaderSimple", class_types)
        self.assertEqual(workflow["4"]["inputs"]["unet_name"], ZIMAGE_NSFW_MODEL)
        self.assertEqual(workflow["4"]["inputs"]["weight_dtype"], "fp8_e4m3fn")
        self.assertEqual(workflow["40"]["class_type"], "CLIPLoader")
        self.assertEqual(workflow["40"]["inputs"]["clip_name"], ZIMAGE_TEXT_ENCODER)
        self.assertEqual(workflow["40"]["inputs"]["type"], "lumina2")
        self.assertEqual(workflow["41"]["inputs"]["vae_name"], ZIMAGE_VAE)
        self.assertEqual(workflow["42"]["class_type"], "ModelSamplingAuraFlow")
        self.assertEqual(workflow["42"]["inputs"]["shift"], 3.0)
        self.assertEqual(workflow["5"]["class_type"], "EmptySD3LatentImage")
        self.assertEqual(workflow["7"]["class_type"], "ConditioningZeroOut")
        self.assertEqual(workflow["3"]["inputs"]["steps"], 8)
        self.assertEqual(workflow["3"]["inputs"]["cfg"], 1.0)
        self.assertEqual(workflow["3"]["inputs"]["sampler_name"], "res_multistep")
        self.assertEqual(workflow["3"]["inputs"]["scheduler"], "simple")
        self.assertEqual(workflow["3"]["inputs"]["denoise"], 1.0)
        self.assertEqual(workflow["6"]["inputs"]["text"], "a cat")
        self.assertNotIn("43", workflow)
        self.assertNotIn("LoraLoaderModelOnly", class_types)

    def test_img2img_keeps_denoise_and_downscale(self) -> None:
        workflow = self.backend._build_img2img_workflow(
            GenerationParams(
                prompt="walking under an umbrella, wearing yellow raincoat, rainy street, portrait",
                mode="img2img",
                model="z_image_turbo_bf16.safetensors",
                denoise=0.55,
                steps=28,
                cfg_scale=7.0,
                seed=3,
            ),
            "source.png",
            encode_size=(768, 1024),
        )
        self.assertEqual(workflow["4"]["class_type"], "UNETLoader")
        self.assertEqual(workflow["4"]["inputs"]["weight_dtype"], "default")
        self.assertEqual(workflow["11"]["class_type"], "VAEEncode")
        self.assertEqual(workflow["11"]["inputs"]["vae"], ["41", 0])
        self.assertEqual(workflow["11"]["inputs"]["pixels"], ["15", 0])
        self.assertEqual(workflow["15"]["class_type"], "ImageScale")
        self.assertEqual(workflow["3"]["inputs"]["denoise"], 0.55)
        self.assertEqual(workflow["3"]["inputs"]["latent_image"], ["11", 0])
        self.assertEqual(workflow["3"]["inputs"]["steps"], 8)
        self.assertEqual(workflow["3"]["inputs"]["cfg"], 1.0)
        self.assertIn("wearing yellow raincoat", workflow["6"]["inputs"]["text"])
        self.assertNotIn("IPAdapterFaceID", {node["class_type"] for node in workflow.values()})
        self.assertNotIn("43", workflow)

    def test_sdxl_txt2img_still_uses_checkpoint_loader(self) -> None:
        workflow = self.backend._build_txt2img_workflow(
            GenerationParams(prompt="a cat", model="juggernautXL_ragnarokBy.safetensors", steps=30, cfg_scale=4.0)
        )
        self.assertEqual(workflow["4"]["class_type"], "CheckpointLoaderSimple")
        self.assertEqual(workflow["3"]["inputs"]["steps"], 30)
        self.assertEqual(workflow["3"]["inputs"]["cfg"], 4.0)


def reactor_object_info(**kwargs) -> dict:
    info = z_image_object_info(**kwargs)
    info["ReActorFaceSwap"] = {
        "input": {
            "required": {
                "swap_model": [["inswapper_128.onnx"]],
                "facedetection": [["retinaface_resnet50"]],
                "face_restore_model": [["none"]],
            }
        }
    }
    return info


class ZImageFacePreserveTests(unittest.TestCase):
    def test_missing_reactor_names_files(self) -> None:
        plan = plan_face_preserve(
            PLUS_V2_INFO,
            checkpoint=ZIMAGE_NSFW_MODEL,
            keep_face=True,
        )
        self.assertFalse(plan.available)
        self.assertEqual(plan.method, "faceswap")
        self.assertIn("inswapper_128.onnx", plan.reason)
        self.assertIn("models/insightface", plan.reason)
        self.assertIn("buffalo_l", plan.reason)
        self.assertIn("Plain img2img", plan.reason)
        self.assertEqual(plan.reason, ZIMAGE_FACE_PRESERVE_REASON)
        self.assertNotIn("IPAdapterFaceID", plan.reason)

    def test_reactor_is_available_when_swap_model_is_listed(self) -> None:
        plan = plan_face_preserve(reactor_object_info(), checkpoint=ZIMAGE_NSFW_MODEL, keep_face=True)
        self.assertTrue(plan.available)
        self.assertEqual(plan.method, "faceswap")
        self.assertEqual(plan.swap_model, "inswapper_128.onnx")

    def test_reactor_node_without_swap_file_is_unavailable(self) -> None:
        info = reactor_object_info()
        info["ReActorFaceSwap"]["input"]["required"]["swap_model"] = [[]]
        plan = plan_face_preserve(info, checkpoint="z_image_turbo_bf16.safetensors")
        self.assertFalse(plan.available)
        self.assertIn("inswapper_128.onnx", plan.reason)
        self.assertIn("models/insightface", plan.reason)

    def test_sdxl_keep_face_still_available(self) -> None:
        plan = plan_face_preserve(
            PLUS_V2_INFO,
            checkpoint="juggernautXL_ragnarokBy.safetensors",
            keep_face=True,
        )
        self.assertTrue(plan.available)


class ZImageGenerateTests(unittest.IsolatedAsyncioTestCase):
    async def test_get_info_lists_z_image_and_keeps_wan_video_models(self) -> None:
        backend = ComfyUIBackend("http://127.0.0.1:8188")
        info_payload = z_image_object_info()
        backend._fetch_object_info = AsyncMock(return_value=info_payload)
        info = await backend.get_info()
        self.assertEqual(info.default_model, ZIMAGE_NSFW_MODEL)
        self.assertIn(ZIMAGE_NSFW_MODEL, info.models)
        self.assertEqual(info.model_arch[ZIMAGE_NSFW_MODEL], "zimage")
        for hidden in HIDDEN_SD15:
            self.assertNotIn(hidden, info.models)
        for sdxl in SDXL_CHECKPOINTS:
            self.assertIn(sdxl, info.models)
        self.assertFalse(info.face_preserve_by_arch["zimage"]["available"])
        self.assertIn("inswapper_128.onnx", info.face_preserve_by_arch["zimage"]["detail"])
        self.assertTrue(any("wan2.2_i2v" in name for name in info.video_models))
        for still in [*HIDDEN_SD15, *SDXL_CHECKPOINTS, ZIMAGE_NSFW_MODEL]:
            self.assertNotIn(still, info.video_models)
        self.assertEqual(info.video_models, list_video_models(info_payload))

    async def test_z_image_img2img_swaps_source_face(self) -> None:
        backend = ComfyUIBackend("http://127.0.0.1:8188")
        info_payload = reactor_object_info()
        backend._object_info = info_payload
        backend._fetch_object_info = AsyncMock(return_value=info_payload)
        captured: list[dict] = []

        async def fake_run(workflow, params, expect_video=False):
            captured.append(workflow)
            return GenerationResult(images=["img"], seeds=[1], metadata={})

        backend._run_workflow = fake_run  # type: ignore[method-assign]
        params = GenerationParams(
            prompt="cooking pasta, wearing green sweater, kitchen, natural light",
            mode="img2img",
            denoise=0.45,
            keep_face=True,
            model=ZIMAGE_NSFW_MODEL,
            steps=30,
            cfg_scale=4.0,
        )
        result = await backend._generate_img2img(params, "source.png", (768, 1024))
        self.assertEqual(result.metadata["face_preserve"], "faceswap")
        self.assertEqual(result.metadata["face_preserve_arch"], "zimage")
        self.assertEqual(len(captured), 1)
        workflow = captured[0]
        self.assertEqual(workflow["4"]["class_type"], "UNETLoader")
        self.assertEqual(workflow["3"]["inputs"]["denoise"], 0.45)
        self.assertEqual(workflow["15"]["class_type"], "ImageScale")
        self.assertEqual(workflow["50"]["class_type"], "ReActorFaceSwap")
        self.assertEqual(workflow["50"]["inputs"]["source_image"], ["10", 0])
        self.assertEqual(workflow["50"]["inputs"]["input_image"], ["8", 0])
        self.assertEqual(workflow["50"]["inputs"]["swap_model"], "inswapper_128.onnx")
        self.assertEqual(workflow["9"]["inputs"]["images"], ["50", 0])
        self.assertIn("wearing green sweater", workflow["6"]["inputs"]["text"])
        self.assertNotIn("IPAdapterFaceID", {node["class_type"] for node in workflow.values()})

    async def test_z_image_img2img_reports_missing_reactor(self) -> None:
        backend = ComfyUIBackend("http://127.0.0.1:8188")
        info_payload = z_image_object_info()
        backend._object_info = info_payload
        backend._fetch_object_info = AsyncMock(return_value=info_payload)
        captured: list[dict] = []

        async def fake_run(workflow, params, expect_video=False):
            captured.append(workflow)
            return GenerationResult(images=["img"], seeds=[1], metadata={})

        backend._run_workflow = fake_run  # type: ignore[method-assign]
        params = GenerationParams(
            prompt="cooking pasta, wearing green sweater, kitchen, natural light",
            mode="img2img",
            denoise=0.45,
            keep_face=True,
            model=ZIMAGE_NSFW_MODEL,
            steps=30,
            cfg_scale=4.0,
        )
        result = await backend._generate_img2img(params, "source.png", None)
        self.assertEqual(result.metadata["face_preserve"], "unavailable")
        self.assertIn("inswapper_128.onnx", result.metadata["face_preserve_detail"])
        self.assertEqual(len(captured), 1)
        self.assertEqual(captured[0]["4"]["class_type"], "UNETLoader")
        self.assertEqual(captured[0]["3"]["inputs"]["denoise"], 0.45)
        self.assertNotIn("50", captured[0])
        self.assertNotIn("20", captured[0])

    async def test_missing_text_encoder_names_file(self) -> None:
        backend = ComfyUIBackend("http://127.0.0.1:8188")
        backend._object_info = z_image_object_info(clips=["umt5_xxl_fp8_e4m3fn_scaled.safetensors"])
        with self.assertRaises(RuntimeError) as ctx:
            backend._build_txt2img_workflow(GenerationParams(prompt="a cat", model=ZIMAGE_NSFW_MODEL))
        self.assertIn(ZIMAGE_TEXT_ENCODER, str(ctx.exception))
        self.assertIn("text_encoders", str(ctx.exception))


class ZImagePromptComposeTests(unittest.TestCase):
    def test_img2img_controls_still_compose_for_z_image_request(self) -> None:
        params = generation_params_from_request(
            GenerateRequest(
                prompt="natural light",
                mode="img2img",
                outfit="green sweater",
                scene="kitchen",
                action="cooking pasta",
                model=ZIMAGE_NSFW_MODEL,
            )
        )
        self.assertEqual(
            params.prompt,
            "cooking pasta, wearing green sweater, kitchen, natural light",
        )
        self.assertEqual(params.model, ZIMAGE_NSFW_MODEL)
        self.assertFalse(params.nsfw)


class ZImageNsfwLoraTests(unittest.TestCase):
    def setUp(self) -> None:
        self.backend = ComfyUIBackend("http://127.0.0.1:8188")
        self.backend._object_info = nsfw_lora_object_info()

    def test_resolves_lora_by_basename(self) -> None:
        self.assertEqual(resolve_z_image_nsfw_lora(nsfw_lora_object_info()), ZIMAGE_NSFW_LORA)
        nested = nsfw_lora_object_info()
        nested["LoraLoaderModelOnly"]["input"]["required"]["lora_name"] = [[f"zimage/{ZIMAGE_NSFW_LORA}"]]
        self.assertEqual(resolve_z_image_nsfw_lora(nested), f"zimage/{ZIMAGE_NSFW_LORA}")
        self.assertIsNone(resolve_z_image_nsfw_lora(z_image_object_info()))

    def test_txt2img_loads_lora_at_strength_when_on(self) -> None:
        workflow = self.backend._build_txt2img_workflow(
            GenerationParams(prompt="a cat", model=ZIMAGE_NSFW_MODEL, nsfw=True, seed=7)
        )
        self.assertEqual(workflow["43"]["class_type"], "LoraLoaderModelOnly")
        self.assertEqual(workflow["43"]["inputs"]["lora_name"], ZIMAGE_NSFW_LORA)
        self.assertEqual(workflow["43"]["inputs"]["strength_model"], ZIMAGE_NSFW_LORA_STRENGTH)
        self.assertEqual(workflow["43"]["inputs"]["model"], ["4", 0])
        self.assertEqual(workflow["42"]["inputs"]["model"], ["43", 0])
        self.assertEqual(workflow["3"]["inputs"]["model"], ["42", 0])

    def test_txt2img_skips_lora_when_off(self) -> None:
        workflow = self.backend._build_txt2img_workflow(
            GenerationParams(prompt="a cat", model=ZIMAGE_NSFW_MODEL, nsfw=False, seed=7)
        )
        self.assertNotIn("43", workflow)
        self.assertEqual(workflow["42"]["inputs"]["model"], ["4", 0])

    def test_img2img_loads_lora_including_keep_face(self) -> None:
        self.backend._object_info = reactor_object_info(loras=[ZIMAGE_NSFW_LORA])
        plan = plan_face_preserve(self.backend._object_info, checkpoint=ZIMAGE_NSFW_MODEL, keep_face=True)
        workflow = self.backend._build_img2img_workflow(
            GenerationParams(
                prompt="walking",
                mode="img2img",
                model=ZIMAGE_NSFW_MODEL,
                nsfw=True,
                keep_face=True,
                denoise=0.45,
                seed=3,
            ),
            "source.png",
            encode_size=(768, 1024),
            faceid=plan,
        )
        self.assertEqual(workflow["43"]["class_type"], "LoraLoaderModelOnly")
        self.assertEqual(workflow["43"]["inputs"]["strength_model"], 0.8)
        self.assertEqual(workflow["42"]["inputs"]["model"], ["43", 0])
        self.assertEqual(workflow["50"]["class_type"], "ReActorFaceSwap")
        self.assertEqual(workflow["9"]["inputs"]["images"], ["50", 0])

    def test_missing_lora_does_not_insert_node(self) -> None:
        self.backend._object_info = z_image_object_info()
        workflow = self.backend._build_txt2img_workflow(
            GenerationParams(prompt="a cat", model=ZIMAGE_NSFW_MODEL, nsfw=True, seed=7)
        )
        self.assertNotIn("43", workflow)
        self.assertEqual(workflow["4"]["class_type"], "UNETLoader")

    def test_sdxl_ignores_nsfw_toggle(self) -> None:
        workflow = self.backend._build_txt2img_workflow(
            GenerationParams(
                prompt="a cat",
                model="juggernautXL_ragnarokBy.safetensors",
                nsfw=True,
                steps=30,
                cfg_scale=4.0,
            )
        )
        self.assertEqual(workflow["4"]["class_type"], "CheckpointLoaderSimple")
        self.assertNotIn("43", workflow)
        self.assertNotIn("LoraLoaderModelOnly", {node["class_type"] for node in workflow.values()})

    def test_request_and_defaults_persist_nsfw(self) -> None:
        params = generation_params_from_request(
            GenerateRequest(prompt="a cat", model=ZIMAGE_NSFW_MODEL, nsfw=True)
        )
        self.assertTrue(params.nsfw)
        defaults = GenerationDefaults(nsfw=True)
        self.assertTrue(defaults.model_dump()["nsfw"])
        self.assertFalse(GenerationDefaults().nsfw)


class ZImageNsfwGenerateTests(unittest.IsolatedAsyncioTestCase):
    async def test_get_info_reports_lora_availability(self) -> None:
        backend = ComfyUIBackend("http://127.0.0.1:8188")
        backend._fetch_object_info = AsyncMock(return_value=nsfw_lora_object_info())
        info = await backend.get_info()
        self.assertTrue(info.nsfw_lora_available)
        self.assertEqual(info.nsfw_lora_name, ZIMAGE_NSFW_LORA)

        backend._fetch_object_info = AsyncMock(return_value=z_image_object_info())
        missing = await backend.get_info()
        self.assertFalse(missing.nsfw_lora_available)
        self.assertIn(ZIMAGE_NSFW_LORA, missing.nsfw_lora_detail)
        self.assertEqual(missing.nsfw_lora_detail, ZIMAGE_NSFW_LORA_MISSING)

    async def test_txt2img_missing_lora_reports_status_and_still_runs(self) -> None:
        backend = ComfyUIBackend("http://127.0.0.1:8188")
        info_payload = z_image_object_info()

        async def fake_fetch():
            backend._object_info = info_payload
            return info_payload

        backend._fetch_object_info = fake_fetch  # type: ignore[method-assign]
        captured: list[dict] = []

        async def fake_run(workflow, params, expect_video=False):
            captured.append(workflow)
            return GenerationResult(images=["img"], seeds=[1], metadata={})

        backend._run_workflow = fake_run  # type: ignore[method-assign]
        result = await backend.generate(
            GenerationParams(prompt="a cat", model=ZIMAGE_NSFW_MODEL, nsfw=True, seed=1)
        )
        self.assertEqual(result.metadata["nsfw_lora"], "missing")
        self.assertIn(ZIMAGE_NSFW_LORA, result.metadata["nsfw_lora_detail"])
        self.assertEqual(len(captured), 1)
        self.assertNotIn("43", captured[0])

    async def test_img2img_keep_face_applies_lora_when_on(self) -> None:
        backend = ComfyUIBackend("http://127.0.0.1:8188")
        info_payload = reactor_object_info(loras=[ZIMAGE_NSFW_LORA])
        backend._object_info = info_payload
        backend._fetch_object_info = AsyncMock(return_value=info_payload)
        captured: list[dict] = []

        async def fake_run(workflow, params, expect_video=False):
            captured.append(workflow)
            return GenerationResult(images=["img"], seeds=[1], metadata={})

        backend._run_workflow = fake_run  # type: ignore[method-assign]
        params = GenerationParams(
            prompt="cooking pasta",
            mode="img2img",
            denoise=0.45,
            keep_face=True,
            nsfw=True,
            model=ZIMAGE_NSFW_MODEL,
        )
        result = await backend._generate_img2img(params, "source.png", (768, 1024))
        backend._attach_nsfw_metadata(result, params)
        self.assertEqual(result.metadata["nsfw_lora"], "on")
        self.assertEqual(result.metadata["face_preserve"], "faceswap")
        self.assertEqual(captured[0]["43"]["inputs"]["lora_name"], ZIMAGE_NSFW_LORA)
        self.assertEqual(captured[0]["50"]["class_type"], "ReActorFaceSwap")

    async def test_sdxl_nsfw_on_does_not_break_generation(self) -> None:
        backend = ComfyUIBackend("http://127.0.0.1:8188")
        info_payload = nsfw_lora_object_info()
        backend._fetch_object_info = AsyncMock(return_value=info_payload)
        captured: list[dict] = []

        async def fake_run(workflow, params, expect_video=False):
            captured.append(workflow)
            return GenerationResult(images=["img"], seeds=[1], metadata={})

        backend._run_workflow = fake_run  # type: ignore[method-assign]
        result = await backend.generate(
            GenerationParams(
                prompt="a cat",
                model="juggernautXL_ragnarokBy.safetensors",
                nsfw=True,
                steps=30,
                cfg_scale=4.0,
            )
        )
        self.assertEqual(result.metadata["nsfw_lora"], "inactive")
        self.assertIn("Z-Image", result.metadata["nsfw_lora_detail"])
        self.assertEqual(captured[0]["4"]["class_type"], "CheckpointLoaderSimple")
        self.assertNotIn("43", captured[0])


if __name__ == "__main__":
    unittest.main()
