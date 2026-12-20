from __future__ import annotations

import asyncio
import base64
import json
import random
import uuid
from typing import Any

import httpx
import websockets

from server.checkpoint_arch import detect_checkpoint_arch
from server.face_preserve import FacePreservePlan, plan_face_preserve
from server.img2img_scale import img2img_encode_size
from server.progress import progress_state
from server.source_image import decode_image_b64, prepare_source_image_b64
from server.wan_video import (
    default_video_model,
    has_svd_pipeline,
    has_wan_i2v,
    has_wan_t2v,
    is_svd_checkpoint_name,
    list_svd_checkpoints,
    list_video_models,
    list_wan_unets,
    resolve_wan_bundle,
    should_use_wan,
    wan_dimensions,
    wan_fps,
    wan_length,
    wan_sampler_settings,
)
from server.z_image import (
    ZIMAGE_FACE_PRESERVE_REASON,
    ZIMAGE_NSFW_LORA_MISSING,
    ZIMAGE_NSFW_LORA_STRENGTH,
    apply_z_image_sampling,
    is_z_image_name,
    list_image_models,
    preferred_image_model,
    resolve_z_image_clip_type,
    resolve_z_image_nsfw_lora,
    resolve_z_image_text_encoder,
    resolve_z_image_vae,
    z_image_weight_dtype,
)

from .base import BackendInfo, BaseBackend, GenerationParams, GenerationResult


class ComfyUIBackend(BaseBackend):
    def __init__(self, base_url: str) -> None:
        super().__init__(base_url)
        self._object_info: dict[str, Any] | None = None

    async def is_available(self) -> bool:
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                response = await client.get(f"{self.base_url}/system_stats")
                return response.status_code == 200
        except Exception:
            return False

    async def _fetch_object_info(self) -> dict[str, Any]:
        if self._object_info is not None:
            return self._object_info
        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.get(f"{self.base_url}/object_info")
            response.raise_for_status()
            self._object_info = response.json()
            return self._object_info

    def _list_from_object_info(self, info: dict[str, Any], node: str, field: str) -> list[str]:
        node_info = info.get(node, {}).get("input", {}).get("required", {})
        values = node_info.get(field, [[]])[0]
        return values if isinstance(values, list) else []

    @staticmethod
    def _is_video_checkpoint_name(name: str) -> bool:
        lowered = name.lower()
        return any(token in lowered for token in ("svd", "wan", "ti2v", "i2v", "video2"))

    async def get_info(self) -> BackendInfo:
        # Refresh so newly installed Wan/SVD files appear without restarting Local Studio.
        self._object_info = None
        info = await self._fetch_object_info()
        models = list_image_models(info)
        samplers = self._list_from_object_info(info, "KSampler", "sampler_name")
        schedulers = self._list_from_object_info(info, "KSampler", "scheduler")
        if not schedulers:
            schedulers = ["normal", "karras", "exponential", "sgm_uniform", "simple", "ddim_uniform"]
        video_models = list_video_models(info)

        capabilities = ["txt2img", "img2img"]
        if has_wan_i2v(info) or has_svd_pipeline(info) or list_wan_unets(info):
            capabilities.append("img2video")
        if has_wan_t2v(info) or has_wan_i2v(info) or has_svd_pipeline(info) or list_wan_unets(info):
            capabilities.append("txt2video")

        default_model = self._preferred_checkpoint(models)
        face_plan = plan_face_preserve(info, checkpoint=default_model, keep_face=True)
        sdxl_plan = plan_face_preserve(info, checkpoint="sdxl.safetensors", keep_face=True)
        sd15_plan = plan_face_preserve(info, checkpoint="sd15.safetensors", keep_face=True)
        zimage_plan = plan_face_preserve(info, checkpoint="z_image_turbo_bf16.safetensors", keep_face=True)
        nsfw_lora_name = resolve_z_image_nsfw_lora(info)

        return BackendInfo(
            name="ComfyUI",
            backend_type="comfyui",
            url=self.base_url,
            models=models,
            samplers=samplers,
            schedulers=schedulers,
            video_models=video_models,
            capabilities=capabilities,
            face_preserve_available=face_plan.available,
            face_preserve_detail=face_plan.reason,
            default_model=default_model,
            model_arch={model: detect_checkpoint_arch(model) for model in models},
            face_preserve_by_arch={
                "sdxl": {"available": sdxl_plan.available, "detail": sdxl_plan.reason},
                "sd15": {"available": sd15_plan.available, "detail": sd15_plan.reason},
                "zimage": {"available": zimage_plan.available, "detail": zimage_plan.reason or ZIMAGE_FACE_PRESERVE_REASON},
            },
            nsfw_lora_available=bool(nsfw_lora_name),
            nsfw_lora_detail="" if nsfw_lora_name else ZIMAGE_NSFW_LORA_MISSING,
            nsfw_lora_name=nsfw_lora_name,
        )

    async def generate(self, params: GenerationParams) -> GenerationResult:
        info = await self.get_info()

        if params.mode == "txt2img":
            self._prepare_image_params(params)
            result = await self._run_workflow(self._build_txt2img_workflow(params), params)
            self._attach_nsfw_metadata(result, params)
            return result
        if params.mode == "img2img":
            if not params.init_image:
                raise ValueError("Image-to-image requires a source image.")
            prepared = prepare_source_image_b64(params.init_image)
            raw = decode_image_b64(prepared)
            encode_size = img2img_encode_size(raw, params.width, params.height)
            uploaded = await self._upload_image(prepared)
            result = await self._generate_img2img(params, uploaded, encode_size)
            self._attach_nsfw_metadata(result, params)
            return result
        if params.mode in ("img2video", "txt2video"):
            return await self._generate_video(params)

        raise ValueError(f"Unsupported mode: {params.mode}")

    @staticmethod
    def _resolve_seed(params: GenerationParams) -> int:
        return params.seed if params.seed >= 0 else random.randint(0, 2**32 - 1)

    @staticmethod
    def _sampler_seed(workflow: dict[str, Any]) -> int:
        for node in workflow.values():
            class_type = node.get("class_type")
            inputs = node.get("inputs", {})
            if class_type == "KSampler":
                return int(inputs.get("seed", 0))
            if class_type == "KSamplerAdvanced":
                return int(inputs.get("noise_seed", 0))
        return 0

    @staticmethod
    def _apply_clip_skip(
        workflow: dict[str, Any],
        params: GenerationParams,
        checkpoint_node: str = "4",
        encode_nodes: tuple[str, ...] = ("6", "7"),
        skip_node: str = "12",
    ) -> None:
        skip = int(params.clip_skip or 1)
        if skip <= 1:
            return
        workflow[skip_node] = {
            "class_type": "CLIPSetLastLayer",
            "inputs": {
                "clip": [checkpoint_node, 1],
                "stop_at_clip_layer": -skip,
            },
        }
        for node_id in encode_nodes:
            if node_id in workflow:
                workflow[node_id]["inputs"]["clip"] = [skip_node, 0]

    def _resolved_image_model(self, params: GenerationParams) -> str:
        return params.model or self._default_checkpoint()

    def _prepare_image_params(self, params: GenerationParams) -> str:
        model = self._resolved_image_model(params)
        params.model = model
        if is_z_image_name(model):
            apply_z_image_sampling(params)
        return model

    def _z_image_support(self) -> tuple[str, str, str]:
        info = self._object_info or {}
        return (
            resolve_z_image_text_encoder(info),
            resolve_z_image_vae(info),
            resolve_z_image_clip_type(info),
        )

    def _z_image_lora_loader(self) -> str | None:
        info = self._object_info or {}
        if "LoraLoaderModelOnly" in info:
            return "LoraLoaderModelOnly"
        if "LoraLoader" in info:
            return "LoraLoader"
        return None

    def _nsfw_lora_status(self, params: GenerationParams) -> dict[str, Any]:
        model = params.model or self._default_checkpoint()
        if not params.nsfw:
            return {"nsfw_lora": "off"}
        if params.mode in ("txt2video", "img2video") or not is_z_image_name(model):
            return {
                "nsfw_lora": "inactive",
                "nsfw_lora_detail": (
                    "NSFW LoRA applies only when the selected image model is Z-Image. "
                    "Generation continued without it."
                ),
            }
        lora_name = resolve_z_image_nsfw_lora(self._object_info)
        if not lora_name or not self._z_image_lora_loader():
            return {"nsfw_lora": "missing", "nsfw_lora_detail": ZIMAGE_NSFW_LORA_MISSING}
        return {
            "nsfw_lora": "on",
            "nsfw_lora_name": lora_name,
            "nsfw_lora_strength": ZIMAGE_NSFW_LORA_STRENGTH,
        }

    def _attach_nsfw_metadata(self, result: GenerationResult, params: GenerationParams) -> None:
        result.metadata.update(self._nsfw_lora_status(params))

    def _apply_z_image_nsfw_lora(
        self,
        nodes: dict[str, Any],
        params: GenerationParams,
    ) -> list[str | int]:
        model_ref: list[str | int] = ["4", 0]
        status = self._nsfw_lora_status(params)
        if status.get("nsfw_lora") != "on":
            return model_ref
        loader = self._z_image_lora_loader()
        lora_name = status["nsfw_lora_name"]
        inputs: dict[str, Any] = {
            "model": ["4", 0],
            "lora_name": lora_name,
            "strength_model": ZIMAGE_NSFW_LORA_STRENGTH,
        }
        if loader == "LoraLoader":
            inputs["clip"] = ["40", 0]
            inputs["strength_clip"] = 0.0
        nodes["43"] = {"class_type": loader, "inputs": inputs}
        return ["43", 0]

    def _z_image_model_nodes(
        self,
        unet_name: str,
        params: GenerationParams,
    ) -> tuple[dict[str, Any], list[str | int]]:
        clip_name, vae_name, clip_type = self._z_image_support()
        nodes: dict[str, Any] = {
            "4": {
                "class_type": "UNETLoader",
                "inputs": {"unet_name": unet_name, "weight_dtype": z_image_weight_dtype(unet_name)},
            },
            "40": {
                "class_type": "CLIPLoader",
                "inputs": {"clip_name": clip_name, "type": clip_type, "device": "default"},
            },
            "41": {"class_type": "VAELoader", "inputs": {"vae_name": vae_name}},
        }
        model_ref = self._apply_z_image_nsfw_lora(nodes, params)
        if not self._object_info or "ModelSamplingAuraFlow" in self._object_info:
            nodes["42"] = {
                "class_type": "ModelSamplingAuraFlow",
                "inputs": {"model": model_ref, "shift": 3.0},
            }
            model_ref = ["42", 0]
        return nodes, model_ref

    def _build_z_image_txt2img_workflow(self, params: GenerationParams) -> dict[str, Any]:
        seed = self._resolve_seed(params)
        model = self._prepare_image_params(params)
        sampling_model_nodes, model_ref = self._z_image_model_nodes(model, params)
        latent_node = "EmptySD3LatentImage"
        if self._object_info and "EmptySD3LatentImage" not in self._object_info:
            latent_node = "EmptyLatentImage"
        workflow: dict[str, Any] = {
            **sampling_model_nodes,
            "3": {
                "class_type": "KSampler",
                "inputs": {
                    "seed": seed,
                    "steps": params.steps,
                    "cfg": params.cfg_scale,
                    "sampler_name": params.sampler or "res_multistep",
                    "scheduler": params.scheduler or "simple",
                    "denoise": 1.0,
                    "model": model_ref,
                    "positive": ["6", 0],
                    "negative": ["7", 0],
                    "latent_image": ["5", 0],
                },
            },
            "5": {
                "class_type": latent_node,
                "inputs": {"width": params.width, "height": params.height, "batch_size": params.batch_size},
            },
            "6": {"class_type": "CLIPTextEncode", "inputs": {"text": params.prompt, "clip": ["40", 0]}},
            "8": {"class_type": "VAEDecode", "inputs": {"samples": ["3", 0], "vae": ["41", 0]}},
            "9": {"class_type": "SaveImage", "inputs": {"filename_prefix": "local_studio", "images": ["8", 0]}},
        }
        if not self._object_info or "ConditioningZeroOut" in self._object_info:
            workflow["7"] = {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["6", 0]}}
        else:
            workflow["7"] = {
                "class_type": "CLIPTextEncode",
                "inputs": {"text": params.negative_prompt, "clip": ["40", 0]},
            }
        return workflow

    def _build_txt2img_workflow(self, params: GenerationParams) -> dict[str, Any]:
        model = params.model or self._default_checkpoint()
        if is_z_image_name(model):
            return self._build_z_image_txt2img_workflow(params)
        seed = self._resolve_seed(params)
        workflow: dict[str, Any] = {
            "3": {
                "class_type": "KSampler",
                "inputs": {
                    "seed": seed,
                    "steps": params.steps,
                    "cfg": params.cfg_scale,
                    "sampler_name": params.sampler or "euler",
                    "scheduler": params.scheduler or "normal",
                    "denoise": 1.0,
                    "model": ["4", 0],
                    "positive": ["6", 0],
                    "negative": ["7", 0],
                    "latent_image": ["5", 0],
                },
            },
            "4": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": model}},
            "5": {
                "class_type": "EmptyLatentImage",
                "inputs": {"width": params.width, "height": params.height, "batch_size": params.batch_size},
            },
            "6": {"class_type": "CLIPTextEncode", "inputs": {"text": params.prompt, "clip": ["4", 1]}},
            "7": {"class_type": "CLIPTextEncode", "inputs": {"text": params.negative_prompt, "clip": ["4", 1]}},
            "8": {"class_type": "VAEDecode", "inputs": {"samples": ["3", 0], "vae": ["4", 2]}},
            "9": {"class_type": "SaveImage", "inputs": {"filename_prefix": "local_studio", "images": ["8", 0]}},
        }
        self._apply_clip_skip(workflow, params)
        return workflow

    async def _generate_img2img(
        self,
        params: GenerationParams,
        image_name: str,
        encode_size: tuple[int, int] | None,
    ) -> GenerationResult:
        # Refresh so newly installed FaceID nodes/models are picked up without restarting Local Studio.
        self._object_info = None
        object_info = await self._fetch_object_info()
        self._object_info = object_info
        self._prepare_image_params(params)
        checkpoint = params.model or self._default_checkpoint()
        plan = plan_face_preserve(
            object_info,
            checkpoint=checkpoint,
            denoise=params.denoise,
            keep_face=params.keep_face,
        )
        plain = self._build_img2img_workflow(params, image_name, encode_size=encode_size)
        if not plan.available:
            result = await self._run_workflow(plain, params)
            result.metadata["face_preserve"] = "off" if not params.keep_face else "unavailable"
            result.metadata["face_preserve_detail"] = plan.reason
            return result

        workflow = self._build_img2img_workflow(
            params,
            image_name,
            encode_size=encode_size,
            faceid=plan,
        )
        try:
            result = await self._run_workflow(workflow, params)
            result.metadata["face_preserve"] = plan.method if plan.method == "faceswap" else "faceid"
            result.metadata["face_preserve_preset"] = plan.preset
            result.metadata["face_preserve_denoise"] = plan.denoise
            result.metadata["face_preserve_arch"] = (
                "zimage" if plan.method == "faceswap" else ("sdxl" if plan.is_sdxl else "sd15")
            )
            return result
        except Exception as exc:
            detail = str(exc)
            if "IPAdapter model not found" in detail or "LoRA model not found" in detail:
                arch = "SDXL" if plan.is_sdxl else "SD 1.5"
                detail = (
                    f"{detail}. ComfyUI looked for {arch} FaceID files for "
                    f"{checkpoint or 'the selected checkpoint'}. Plain img2img ran instead."
                )
            progress_state.update(
                max(progress_state.percent, 5),
                "Face preservation unavailable, using standard img2img",
            )
            result = await self._run_workflow(plain, params)
            result.metadata["face_preserve"] = "fallback"
            result.metadata["face_preserve_detail"] = detail
            return result

    def _build_z_image_img2img_workflow(
        self,
        params: GenerationParams,
        image_name: str,
        encode_size: tuple[int, int] | None = None,
        faceid: FacePreservePlan | None = None,
    ) -> dict[str, Any]:
        seed = self._resolve_seed(params)
        model = self._prepare_image_params(params)
        sampling_model_nodes, model_ref = self._z_image_model_nodes(model, params)
        pixel_source: list[str | int] = ["10", 0]
        workflow: dict[str, Any] = {
            **sampling_model_nodes,
            "10": {"class_type": "LoadImage", "inputs": {"image": image_name}},
        }
        if encode_size is not None:
            enc_w, enc_h = encode_size
            workflow["15"] = {
                "class_type": "ImageScale",
                "inputs": {
                    "image": ["10", 0],
                    "upscale_method": "lanczos",
                    "width": enc_w,
                    "height": enc_h,
                    "crop": "disabled",
                },
            }
            pixel_source = ["15", 0]
        workflow["11"] = {
            "class_type": "VAEEncode",
            "inputs": {"pixels": pixel_source, "vae": ["41", 0]},
        }
        workflow.update(
            {
                "3": {
                    "class_type": "KSampler",
                    "inputs": {
                        "seed": seed,
                        "steps": params.steps,
                        "cfg": params.cfg_scale,
                        "sampler_name": params.sampler or "res_multistep",
                        "scheduler": params.scheduler or "simple",
                        "denoise": params.denoise,
                        "model": model_ref,
                        "positive": ["6", 0],
                        "negative": ["7", 0],
                        "latent_image": ["11", 0],
                    },
                },
                "6": {"class_type": "CLIPTextEncode", "inputs": {"text": params.prompt, "clip": ["40", 0]}},
                "8": {"class_type": "VAEDecode", "inputs": {"samples": ["3", 0], "vae": ["41", 0]}},
                "9": {"class_type": "SaveImage", "inputs": {"filename_prefix": "local_studio", "images": ["8", 0]}},
            }
        )
        if not self._object_info or "ConditioningZeroOut" in self._object_info:
            workflow["7"] = {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["6", 0]}}
        else:
            workflow["7"] = {
                "class_type": "CLIPTextEncode",
                "inputs": {"text": params.negative_prompt, "clip": ["40", 0]},
            }
        if faceid is not None and faceid.available and faceid.method == "faceswap" and faceid.swap_model:
            workflow["50"] = {
                "class_type": "ReActorFaceSwap",
                "inputs": {
                    "enabled": True,
                    "input_image": ["8", 0],
                    "source_image": ["10", 0],
                    "swap_model": faceid.swap_model,
                    "facedetection": "retinaface_resnet50",
                    "face_restore_model": "none",
                    "face_restore_visibility": 1.0,
                    "codeformer_weight": 0.5,
                    "detect_gender_input": "no",
                    "detect_gender_source": "no",
                    "input_faces_index": "0",
                    "source_faces_index": "0",
                    "console_log_level": 1,
                },
            }
            workflow["9"]["inputs"]["images"] = ["50", 0]
        return workflow

    def _build_img2img_workflow(
        self,
        params: GenerationParams,
        image_name: str,
        encode_size: tuple[int, int] | None = None,
        faceid: FacePreservePlan | None = None,
    ) -> dict[str, Any]:
        model = params.model or self._default_checkpoint()
        if is_z_image_name(model):
            return self._build_z_image_img2img_workflow(
                params,
                image_name,
                encode_size=encode_size,
                faceid=faceid,
            )
        seed = self._resolve_seed(params)
        pixel_source: list[str | int] = ["10", 0]
        workflow: dict[str, Any] = {
            "10": {"class_type": "LoadImage", "inputs": {"image": image_name}},
        }
        if encode_size is not None:
            enc_w, enc_h = encode_size
            workflow["15"] = {
                "class_type": "ImageScale",
                "inputs": {
                    "image": ["10", 0],
                    "upscale_method": "lanczos",
                    "width": enc_w,
                    "height": enc_h,
                    "crop": "disabled",
                },
            }
            pixel_source = ["15", 0]
        workflow["11"] = {
            "class_type": "VAEEncode",
            "inputs": {"pixels": pixel_source, "vae": ["4", 2]},
        }
        sampler_model: list[str | int] = ["4", 0]
        denoise = params.denoise
        if faceid is not None and faceid.available:
            workflow["20"] = {
                "class_type": "IPAdapterUnifiedLoaderFaceID",
                "inputs": {
                    "model": ["4", 0],
                    "preset": faceid.preset or "FACEID PLUS V2",
                    "lora_strength": faceid.lora_strength,
                    "provider": faceid.provider,
                },
            }
            workflow["21"] = {
                "class_type": "IPAdapterFaceID",
                "inputs": {
                    "model": ["20", 0],
                    "ipadapter": ["20", 1],
                    # Use the original upload so InsightFace sees the full-size face,
                    # even when VAEEncode uses a downscaled copy.
                    "image": ["10", 0],
                    "weight": faceid.weight,
                    "weight_faceidv2": faceid.weight_faceidv2,
                    "weight_type": "linear",
                    "combine_embeds": "concat",
                    "start_at": 0.0,
                    "end_at": 1.0,
                    "embeds_scaling": "V only",
                },
            }
            sampler_model = ["21", 0]
            denoise = faceid.denoise if faceid.denoise is not None else params.denoise
        workflow.update(
            {
            "3": {
                "class_type": "KSampler",
                "inputs": {
                    "seed": seed,
                    "steps": params.steps,
                    "cfg": params.cfg_scale,
                    "sampler_name": params.sampler or "euler",
                    "scheduler": params.scheduler or "normal",
                    "denoise": denoise,
                    "model": sampler_model,
                    "positive": ["6", 0],
                    "negative": ["7", 0],
                    "latent_image": ["11", 0],
                },
            },
            "4": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": model}},
            "6": {"class_type": "CLIPTextEncode", "inputs": {"text": params.prompt, "clip": ["4", 1]}},
            "7": {"class_type": "CLIPTextEncode", "inputs": {"text": params.negative_prompt, "clip": ["4", 1]}},
            "8": {"class_type": "VAEDecode", "inputs": {"samples": ["3", 0], "vae": ["4", 2]}},
            "9": {"class_type": "SaveImage", "inputs": {"filename_prefix": "local_studio", "images": ["8", 0]}},
            }
        )
        if faceid is not None and faceid.available and faceid.detail_denoise:
            workflow["30"] = {
                "class_type": "VAEEncode",
                "inputs": {"pixels": ["8", 0], "vae": ["4", 2]},
            }
            workflow["31"] = {
                "class_type": "KSampler",
                "inputs": {
                    "seed": seed,
                    "steps": params.steps,
                    "cfg": params.cfg_scale,
                    "sampler_name": params.sampler or "euler",
                    "scheduler": params.scheduler or "normal",
                    "denoise": faceid.detail_denoise,
                    "model": sampler_model,
                    "positive": ["6", 0],
                    "negative": ["7", 0],
                    "latent_image": ["30", 0],
                },
            }
            workflow["32"] = {
                "class_type": "VAEDecode",
                "inputs": {"samples": ["31", 0], "vae": ["4", 2]},
            }
            workflow["9"]["inputs"]["images"] = ["32", 0]
        self._apply_clip_skip(workflow, params)
        return workflow

    def _build_svd_workflow(self, params: GenerationParams, image_name: str) -> dict[str, Any]:
        seed = self._resolve_seed(params)
        svd_models = list_svd_checkpoints(self._object_info or {})
        requested = params.video_model if params.video_model and is_svd_checkpoint_name(params.video_model) else None
        video_model = requested or (svd_models[0] if svd_models else None)
        if not video_model:
            raise RuntimeError("No SVD checkpoint found. Install svd_xt in the checkpoints folder.")
        if video_model not in svd_models and svd_models:
            video_model = svd_models[0]
        # SVD works best at 1024x576; scale user request proportionally
        width = min(max(params.width, 256), 1024)
        height = min(max(params.height, 256), 576)
        if width / height > 1024 / 576:
            width = 1024
            height = 576
        else:
            height = min(height, 576)
            width = int(height * 1024 / 576)

        workflow: dict[str, Any] = {
            "1": {"class_type": "ImageOnlyCheckpointLoader", "inputs": {"ckpt_name": video_model}},
            "2": {"class_type": "LoadImage", "inputs": {"image": image_name}},
            "3": {
                "class_type": "SVD_img2vid_Conditioning",
                "inputs": {
                    "clip_vision": ["1", 1],
                    "init_image": ["2", 0],
                    "vae": ["1", 2],
                    "width": width,
                    "height": height,
                    "video_frames": params.frames,
                    "motion_bucket_id": params.motion_bucket_id,
                    "fps": params.fps,
                    "augmentation_level": 0.0,
                },
            },
            "4": {
                "class_type": "KSampler",
                "inputs": {
                    "seed": seed,
                    "steps": max(params.steps, 14),
                    "cfg": min(params.cfg_scale, 4.0) if params.cfg_scale > 4 else params.cfg_scale,
                    "sampler_name": params.sampler if params.sampler in ("euler", "euler_ancestral") else "euler",
                    "scheduler": params.scheduler if params.scheduler in ("karras", "normal", "simple") else "karras",
                    "denoise": 1.0,
                    "model": ["1", 0],
                    "positive": ["3", 0],
                    "negative": ["3", 1],
                    "latent_image": ["3", 2],
                },
            },
            "5": {"class_type": "VAEDecode", "inputs": {"samples": ["4", 0], "vae": ["1", 2]}},
        }

        if self._object_info and "CreateVideo" in self._object_info:
            workflow["6"] = {
                "class_type": "CreateVideo",
                "inputs": {"images": ["5", 0], "fps": params.fps},
            }
            workflow["7"] = {
                "class_type": "SaveVideo",
                "inputs": {"filename_prefix": "local_studio", "video": ["6", 0], "format": "mp4", "codec": "h264"},
            }
        elif self._object_info and "VHS_VideoCombine" in self._object_info:
            workflow["6"] = {
                "class_type": "VHS_VideoCombine",
                "inputs": {
                    "images": ["5", 0],
                    "frame_rate": params.fps,
                    "loop_count": 0,
                    "filename_prefix": "local_studio",
                    "format": "video/h264-mp4",
                    "pingpong": False,
                    "save_output": True,
                },
            }
        else:
            workflow["6"] = {
                "class_type": "SaveImage",
                "inputs": {"filename_prefix": "local_studio_frames", "images": ["5", 0]},
            }

        return workflow

    def _preferred_checkpoint(self, models: list[str]) -> str | None:
        return preferred_image_model(models)

    def _default_checkpoint(self) -> str:
        if self._object_info:
            chosen = self._preferred_checkpoint(list_image_models(self._object_info))
            if chosen:
                return chosen
        return "v1-5-pruned-emaonly.safetensors"

    def _default_video_model(self, mode: str = "img2video") -> str:
        if self._object_info:
            picked = default_video_model(self._object_info, mode)
            if picked:
                return picked
            models = list_svd_checkpoints(self._object_info)
            for preferred in ("svd_xt_1_1.safetensors", "svd_xt.safetensors", "svd.safetensors"):
                if preferred in models:
                    return preferred
            if models:
                return models[0]
        raise RuntimeError(
            "No video model found. Install Wan 2.2 I2V/T2V files in diffusion_models, "
            "or an SVD checkpoint such as svd_xt."
        )

    async def _generate_video(self, params: GenerationParams) -> GenerationResult:
        self._object_info = None
        object_info = await self._fetch_object_info()
        info = await self.get_info()

        if params.mode == "img2video" and not params.init_image:
            raise ValueError("Image-to-video requires a source image.")
        if params.mode not in info.capabilities:
            raise RuntimeError(
                "Video needs ComfyUI with Wan 2.2 models or an SVD checkpoint. "
                "Install the Wan 2.2 files, or svd_xt if you want Stable Video Diffusion."
            )

        if should_use_wan(object_info, params.video_model, params.mode):
            if params.mode == "img2video":
                resolve_wan_bundle(object_info, mode="img2video", video_model=params.video_model)
                prepared = prepare_source_image_b64(params.init_image or "")
                uploaded = await self._upload_image(prepared)
                workflow = self._build_wan_workflow(params, uploaded)
            elif has_wan_t2v(object_info) or (
                params.video_model and "t2v" in (params.video_model or "").lower()
            ):
                resolve_wan_bundle(object_info, mode="txt2video", video_model=params.video_model)
                workflow = self._build_wan_workflow(params)
            elif has_wan_i2v(object_info) or list_wan_unets(object_info):
                still = await self._run_workflow(self._build_txt2img_workflow(params), params)
                if not still.images:
                    raise RuntimeError("Failed to generate starting frame for video.")
                uploaded = await self._upload_image_ref(still.images[0])
                i2v_params = GenerationParams(**{**params.__dict__, "mode": "img2video"})
                workflow = self._build_wan_workflow(i2v_params, uploaded)
                video = await self._run_workflow(workflow, params, expect_video=True)
                video.images = still.images[:1]
                video.metadata["start_frame_seed"] = still.seeds[0] if still.seeds else params.seed
                video.metadata["video_backend"] = "wan"
                return video
            else:
                workflow = self._build_wan_workflow(params)
            result = await self._run_workflow(workflow, params, expect_video=True)
            result.metadata["video_backend"] = "wan"
            return result

        if not has_svd_pipeline(object_info):
            raise RuntimeError(
                "No SVD checkpoint found. Install svd_xt, or use the Wan 2.2 video models."
            )
        if params.mode == "img2video":
            prepared = prepare_source_image_b64(params.init_image or "")
            uploaded = await self._upload_image(prepared)
            result = await self._run_workflow(self._build_svd_workflow(params, uploaded), params, expect_video=True)
            result.metadata["video_backend"] = "svd"
            return result

        still = await self._run_workflow(self._build_txt2img_workflow(params), params)
        if not still.images:
            raise RuntimeError("Failed to generate starting frame for video.")
        uploaded = await self._upload_image_ref(still.images[0])
        video = await self._run_workflow(self._build_svd_workflow(params, uploaded), params, expect_video=True)
        video.images = still.images[:1]
        video.metadata["start_frame_seed"] = still.seeds[0] if still.seeds else params.seed
        video.metadata["video_backend"] = "svd"
        return video

    def _build_wan_workflow(self, params: GenerationParams, image_name: str | None = None) -> dict[str, Any]:
        info = self._object_info or {}
        bundle = resolve_wan_bundle(info, mode=params.mode, video_model=params.video_model)
        seed = self._resolve_seed(params)
        width, height = wan_dimensions(params.width, params.height)
        length = wan_length(params.frames)
        fps = wan_fps(params.fps)
        sampler = wan_sampler_settings(bool(bundle["lightning"]))

        workflow: dict[str, Any] = {
            "1": {
                "class_type": "UNETLoader",
                "inputs": {"unet_name": bundle["high"], "weight_dtype": "default"},
            },
            "2": {
                "class_type": "UNETLoader",
                "inputs": {"unet_name": bundle["low"], "weight_dtype": "default"},
            },
            "3": {
                "class_type": "CLIPLoader",
                # Keep the UMT5 encoder on CPU so a 12 GB card can hold a 14B expert.
                "inputs": {"clip_name": bundle["clip"], "type": "wan", "device": "cpu"},
            },
            "4": {"class_type": "VAELoader", "inputs": {"vae_name": bundle["vae"]}},
            "5": {
                "class_type": "CLIPTextEncode",
                "inputs": {"text": params.prompt or "natural motion, cinematic lighting", "clip": ["3", 0]},
            },
            "6": {
                "class_type": "CLIPTextEncode",
                "inputs": {
                    "text": params.negative_prompt or "low quality, blurry, static, jpeg artifacts",
                    "clip": ["3", 0],
                },
            },
        }

        high_model: list[str | int] = ["1", 0]
        low_model: list[str | int] = ["2", 0]
        lora_node = "LoraLoaderModelOnly" if "LoraLoaderModelOnly" in info else "LoraLoader"
        if bundle["high_lora"]:
            lora_inputs: dict[str, Any] = {
                "model": ["1", 0],
                "lora_name": bundle["high_lora"],
                "strength_model": 1.0,
            }
            if lora_node == "LoraLoader":
                lora_inputs.update({"clip": ["3", 0], "strength_clip": 0.0})
            workflow["7"] = {"class_type": lora_node, "inputs": lora_inputs}
            high_model = ["7", 0]
        if bundle["low_lora"]:
            lora_inputs = {
                "model": ["2", 0],
                "lora_name": bundle["low_lora"],
                "strength_model": 1.0,
            }
            if lora_node == "LoraLoader":
                lora_inputs.update({"clip": ["3", 0], "strength_clip": 0.0})
            workflow["8"] = {"class_type": lora_node, "inputs": lora_inputs}
            low_model = ["8", 0]

        workflow["9"] = {
            "class_type": "ModelSamplingSD3",
            "inputs": {"model": high_model, "shift": sampler["shift"]},
        }
        workflow["10"] = {
            "class_type": "ModelSamplingSD3",
            "inputs": {"model": low_model, "shift": sampler["shift"]},
        }

        if bundle["family"] == "i2v":
            if not image_name:
                raise ValueError("Image-to-video requires a source image.")
            workflow["11"] = {"class_type": "LoadImage", "inputs": {"image": image_name}}
            workflow["12"] = {
                "class_type": "WanImageToVideo",
                "inputs": {
                    "positive": ["5", 0],
                    "negative": ["6", 0],
                    "vae": ["4", 0],
                    "width": width,
                    "height": height,
                    "length": length,
                    "batch_size": 1,
                    "start_image": ["11", 0],
                },
            }
            positive, negative, latent = ["12", 0], ["12", 1], ["12", 2]
        else:
            workflow["12"] = {
                "class_type": "EmptyHunyuanLatentVideo",
                "inputs": {"width": width, "height": height, "length": length, "batch_size": 1},
            }
            positive, negative, latent = ["5", 0], ["6", 0], ["12", 0]

        workflow["13"] = {
            "class_type": "KSamplerAdvanced",
            "inputs": {
                "add_noise": "enable",
                "noise_seed": seed,
                "steps": sampler["steps"],
                "cfg": sampler["cfg"],
                "sampler_name": sampler["sampler"],
                "scheduler": sampler["scheduler"],
                "positive": positive,
                "negative": negative,
                "latent_image": latent,
                "start_at_step": 0,
                "end_at_step": sampler["split"],
                "return_with_leftover_noise": "enable",
            },
        }
        workflow["14"] = {
            "class_type": "KSamplerAdvanced",
            "inputs": {
                "add_noise": "disable",
                "noise_seed": seed,
                "steps": sampler["steps"],
                "cfg": sampler["cfg"],
                "sampler_name": sampler["sampler"],
                "scheduler": sampler["scheduler"],
                "positive": positive,
                "negative": negative,
                "latent_image": ["13", 0],
                "start_at_step": sampler["split"],
                "end_at_step": 10000,
                "model": ["10", 0],
                "return_with_leftover_noise": "disable",
            },
        }
        workflow["13"]["inputs"]["model"] = ["9", 0]
        workflow["15"] = {"class_type": "VAEDecode", "inputs": {"samples": ["14", 0], "vae": ["4", 0]}}
        self._attach_video_output(workflow, fps, "15")
        return workflow

    def _attach_video_output(self, workflow: dict[str, Any], fps: int, image_node: str) -> None:
        if self._object_info and "CreateVideo" in self._object_info:
            workflow["16"] = {
                "class_type": "CreateVideo",
                "inputs": {"images": [image_node, 0], "fps": fps},
            }
            workflow["17"] = {
                "class_type": "SaveVideo",
                "inputs": {"filename_prefix": "local_studio", "video": ["16", 0], "format": "mp4", "codec": "h264"},
            }
        elif self._object_info and "VHS_VideoCombine" in self._object_info:
            workflow["16"] = {
                "class_type": "VHS_VideoCombine",
                "inputs": {
                    "images": [image_node, 0],
                    "frame_rate": fps,
                    "loop_count": 0,
                    "filename_prefix": "local_studio",
                    "format": "video/h264-mp4",
                    "pingpong": False,
                    "save_output": True,
                },
            }
        else:
            workflow["16"] = {
                "class_type": "SaveImage",
                "inputs": {"filename_prefix": "local_studio_frames", "images": [image_node, 0]},
            }

    async def _upload_image(self, image_b64: str) -> str:
        raw = base64.b64decode(image_b64)
        filename = f"local_studio_{uuid.uuid4().hex}.png"
        files = {"image": (filename, raw, "image/png")}
        data = {"overwrite": "true"}
        async with httpx.AsyncClient(timeout=60.0) as client:
            response = await client.post(f"{self.base_url}/upload/image", files=files, data=data)
            response.raise_for_status()
            return response.json().get("name", filename)

    async def _upload_image_ref(self, ref: str) -> str:
        if ref.startswith("http"):
            async with httpx.AsyncClient(timeout=60.0) as client:
                resp = await client.get(ref)
                resp.raise_for_status()
                return await self._upload_image(base64.b64encode(resp.content).decode("ascii"))
        return await self._upload_image(ref)

    async def _run_workflow(
        self,
        workflow: dict[str, Any],
        params: GenerationParams,
        expect_video: bool = False,
    ) -> GenerationResult:
        seed = self._sampler_seed(workflow)
        client_id = str(uuid.uuid4())

        async with httpx.AsyncClient(timeout=900.0) as client:
            prompt_resp = await client.post(
                f"{self.base_url}/prompt",
                json={"prompt": workflow, "client_id": client_id},
            )
            if prompt_resp.status_code >= 400:
                detail = prompt_resp.text.strip() or prompt_resp.reason_phrase
                raise RuntimeError(f"ComfyUI rejected the workflow: {detail}")
            prompt_id = prompt_resp.json()["prompt_id"]

        progress_state.update(2, f"Queued in ComfyUI ({prompt_id[:8]}...)")
        media = await self._wait_for_outputs(client_id, prompt_id)
        images = media.get("images", [])
        videos = media.get("videos", [])

        if expect_video and not videos and images:
            videos = images
            images = []

        seeds = [seed + i for i in range(max(len(images), len(videos), 1))]
        return GenerationResult(
            images=images,
            videos=videos,
            seeds=seeds,
            metadata={"backend": "comfyui", "mode": params.mode, "prompt_id": prompt_id},
        )

    async def _wait_for_outputs(self, client_id: str, prompt_id: str) -> dict[str, list[str]]:
        ws_url = self.base_url.replace("http://", "ws://").replace("https://", "wss://")
        done = asyncio.Event()

        async def listen() -> None:
            try:
                async with websockets.connect(f"{ws_url}/ws?clientId={client_id}") as ws:
                    while not done.is_set():
                        try:
                            message = await asyncio.wait_for(ws.recv(), timeout=900.0)
                        except asyncio.TimeoutError:
                            break
                        if isinstance(message, bytes):
                            continue
                        data = json.loads(message)
                        msg_type = data.get("type")
                        payload = data.get("data", {})

                        if msg_type == "progress" and payload.get("prompt_id") == prompt_id:
                            value = int(payload.get("value", 0))
                            maximum = int(payload.get("max", 1)) or 1
                            percent = round((value / maximum) * 100)
                            node = payload.get("node") or "sampler"
                            progress_state.update(
                                percent,
                                f"Sampling step {value}/{maximum} (node {node})",
                            )
                        elif msg_type == "executing":
                            node = payload.get("node")
                            if node is None and payload.get("prompt_id") == prompt_id:
                                progress_state.update(100, "Finalizing output...")
                                done.set()
                                break
                            if node and payload.get("prompt_id") == prompt_id:
                                progress_state.update(
                                    max(progress_state.percent, 5),
                                    f"Running node {node}...",
                                )
                        elif msg_type == "execution_start" and payload.get("prompt_id") == prompt_id:
                            progress_state.update(3, "ComfyUI started workflow")
            except Exception:
                done.set()

        listener = asyncio.create_task(listen())
        try:
            for _ in range(900):
                if done.is_set():
                    break
                await asyncio.sleep(1)
                async with httpx.AsyncClient(timeout=30.0) as client:
                    history_resp = await client.get(f"{self.base_url}/history/{prompt_id}")
                    if history_resp.status_code == 200:
                        history = history_resp.json()
                        if prompt_id in history:
                            done.set()
                            entry = history[prompt_id]
                            error = self._history_error(entry)
                            if error:
                                raise RuntimeError(error)
                            return self._extract_outputs(entry)
            raise TimeoutError("ComfyUI generation timed out")
        finally:
            done.set()
            listener.cancel()

    @staticmethod
    def _history_error(history_entry: dict[str, Any]) -> str | None:
        status = history_entry.get("status") or {}
        if status.get("status_str") != "error":
            return None
        messages = status.get("messages") or []
        for item in messages:
            if isinstance(item, (list, tuple)) and item and item[0] == "execution_error":
                payload = item[1] if len(item) > 1 and isinstance(item[1], dict) else {}
                detail = payload.get("exception_message") or payload.get("exception_type")
                if detail:
                    return f"ComfyUI execution failed: {detail}"
        return "ComfyUI execution failed"

    def _extract_outputs(self, history_entry: dict[str, Any]) -> dict[str, list[str]]:
        images: list[str] = []
        videos: list[str] = []
        outputs = history_entry.get("outputs", {})

        for node_output in outputs.values():
            for image_info in node_output.get("images", []):
                url = self._media_url(image_info)
                fmt = image_info.get("format", "")
                if "video" in fmt or image_info.get("animated"):
                    videos.append(url)
                else:
                    images.append(url)

            for gif_info in node_output.get("gifs", []):
                videos.append(self._media_url(gif_info))

            for video_info in node_output.get("videos", []):
                videos.append(self._media_url(video_info))

        return {"images": images, "videos": videos}

    def _media_url(self, info: dict[str, Any]) -> str:
        filename = info["filename"]
        subfolder = info.get("subfolder", "")
        media_type = info.get("type", "output")
        return f"{self.base_url}/view?filename={filename}&subfolder={subfolder}&type={media_type}"
