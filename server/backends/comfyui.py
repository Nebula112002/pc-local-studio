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
        info = await self._fetch_object_info()
        models = [
            model
            for model in self._list_from_object_info(info, "CheckpointLoaderSimple", "ckpt_name")
            if not self._is_video_checkpoint_name(model)
        ]
        samplers = self._list_from_object_info(info, "KSampler", "sampler_name")
        schedulers = self._list_from_object_info(info, "KSampler", "scheduler")
        if not schedulers:
            schedulers = ["normal", "karras", "exponential", "sgm_uniform", "simple", "ddim_uniform"]
        video_models = self._list_from_object_info(info, "ImageOnlyCheckpointLoader", "ckpt_name")

        capabilities = ["txt2img", "img2img"]
        if "SVD_img2vid_Conditioning" in info:
            capabilities.extend(["img2video", "txt2video"])

        default_model = self._preferred_checkpoint(models)
        face_plan = plan_face_preserve(info, checkpoint=default_model, keep_face=True)
        sdxl_plan = plan_face_preserve(info, checkpoint="sdxl.safetensors", keep_face=True)
        sd15_plan = plan_face_preserve(info, checkpoint="sd15.safetensors", keep_face=True)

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
            },
        )

    async def generate(self, params: GenerationParams) -> GenerationResult:
        info = await self.get_info()

        if params.mode == "txt2img":
            return await self._run_workflow(self._build_txt2img_workflow(params), params)
        if params.mode == "img2img":
            if not params.init_image:
                raise ValueError("Image-to-image requires a source image.")
            prepared = prepare_source_image_b64(params.init_image)
            raw = decode_image_b64(prepared)
            encode_size = img2img_encode_size(raw, params.width, params.height)
            uploaded = await self._upload_image(prepared)
            return await self._generate_img2img(params, uploaded, encode_size)
        if params.mode == "img2video":
            if not params.init_image:
                raise ValueError("Image-to-video requires a source image.")
            if "img2video" not in info.capabilities:
                raise RuntimeError(
                    "Image-to-video needs ComfyUI with SVD nodes. "
                    "Install an SVD checkpoint (e.g. svd_xt) via Stability Matrix."
                )
            prepared = prepare_source_image_b64(params.init_image)
            uploaded = await self._upload_image(prepared)
            return await self._run_workflow(self._build_svd_workflow(params, uploaded), params, expect_video=True)
        if params.mode == "txt2video":
            if "txt2video" not in info.capabilities:
                raise RuntimeError(
                    "Text-to-video needs ComfyUI with SVD. "
                    "Install svd_xt via Stability Matrix, then use ComfyUI backend."
                )
            still = await self._run_workflow(self._build_txt2img_workflow(params), params)
            if not still.images:
                raise RuntimeError("Failed to generate starting frame for video.")
            uploaded = await self._upload_image_ref(still.images[0])
            video = await self._run_workflow(self._build_svd_workflow(params, uploaded), params, expect_video=True)
            video.images = still.images[:1]
            video.metadata["start_frame_seed"] = still.seeds[0] if still.seeds else params.seed
            return video

        raise ValueError(f"Unsupported mode: {params.mode}")

    @staticmethod
    def _resolve_seed(params: GenerationParams) -> int:
        return params.seed if params.seed >= 0 else random.randint(0, 2**32 - 1)

    @staticmethod
    def _sampler_seed(workflow: dict[str, Any]) -> int:
        for node in workflow.values():
            if node.get("class_type") == "KSampler":
                return int(node.get("inputs", {}).get("seed", 0))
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

    def _build_txt2img_workflow(self, params: GenerationParams) -> dict[str, Any]:
        seed = self._resolve_seed(params)
        model = params.model or self._default_checkpoint()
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
            result.metadata["face_preserve"] = "faceid"
            result.metadata["face_preserve_preset"] = plan.preset
            result.metadata["face_preserve_denoise"] = plan.denoise
            result.metadata["face_preserve_arch"] = "sdxl" if plan.is_sdxl else "sd15"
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

    def _build_img2img_workflow(
        self,
        params: GenerationParams,
        image_name: str,
        encode_size: tuple[int, int] | None = None,
        faceid: FacePreservePlan | None = None,
    ) -> dict[str, Any]:
        seed = self._resolve_seed(params)
        model = params.model or self._default_checkpoint()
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
        video_model = params.video_model or self._default_video_model()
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
        if not models:
            return None
        preferred = ("realisticvision", "juggernaut", "epicrealism", "realism")
        for needle in preferred:
            for model in models:
                if needle in model.lower():
                    return model
        return models[0]

    def _default_checkpoint(self) -> str:
        if self._object_info:
            models = [
                model
                for model in self._list_from_object_info(self._object_info, "CheckpointLoaderSimple", "ckpt_name")
                if not self._is_video_checkpoint_name(model)
            ]
            chosen = self._preferred_checkpoint(models)
            if chosen:
                return chosen
        return "v1-5-pruned-emaonly.safetensors"

    def _default_video_model(self) -> str:
        if self._object_info:
            models = self._list_from_object_info(self._object_info, "ImageOnlyCheckpointLoader", "ckpt_name")
            for preferred in ("svd_xt_1_1.safetensors", "svd_xt.safetensors", "svd.safetensors"):
                if preferred in models:
                    return preferred
            if models:
                return models[0]
        raise RuntimeError("No SVD video model found. Download svd_xt via Stability Matrix.")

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

        return {"images": images, "videos": videos}

    def _media_url(self, info: dict[str, Any]) -> str:
        filename = info["filename"]
        subfolder = info.get("subfolder", "")
        media_type = info.get("type", "output")
        return f"{self.base_url}/view?filename={filename}&subfolder={subfolder}&type={media_type}"
