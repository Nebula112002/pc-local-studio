"""Detect and plan SDXL/SD1.5 IP-Adapter FaceID for img2img identity lock."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from server.checkpoint_arch import detect_checkpoint_arch, looks_like_sdxl
from server.z_image import (
    ZIMAGE_FACE_PRESERVE_REASON,
    ZIMAGE_REACTOR_NODE,
    ZIMAGE_SWAP_MODEL,
    is_z_image_name,
)

# FaceID holds identity, so img2img can rewrite pose, clothes, scene, and weather.
FACE_PRESERVE_MIN_DENOISE = 0.82
# Low-denoise second pass restores facial detail after the scene rewrite.
FACE_DETAIL_DENOISE = 0.28

FACEID_NODES = ("IPAdapterUnifiedLoaderFaceID", "IPAdapterFaceID")

_PLUS_V2_MODEL = {
    True: re.compile(r"faceid[-_.]?plusv2[-_.]?sdxl\.(safetensors|bin)$", re.I),
    False: re.compile(r"faceid[-_.]?plusv2[-_.]?sd15\.(safetensors|bin)$", re.I),
}
_PLUS_V2_LORA = {
    True: re.compile(r"faceid[-_.]?plusv2[-_.]?sdxl[-_.]?lora\.safetensors$", re.I),
    False: re.compile(r"faceid[-_.]?plusv2[-_.]?sd15[-_.]?lora\.safetensors$", re.I),
}
_BASE_MODEL = {
    True: re.compile(r"faceid[-_.]?sdxl\.(safetensors|bin)$", re.I),
    False: re.compile(r"faceid[-_.]?sd15\.(safetensors|bin)$", re.I),
}
_BASE_LORA = {
    True: re.compile(r"faceid[-_.]?sdxl[-_.]?lora\.safetensors$", re.I),
    False: re.compile(r"faceid[-_.]?sd15[-_.]?lora\.safetensors$", re.I),
}
_CLIP_VISION_H = re.compile(r"(ViT[-_.]?H[-_.]?14.*s32B[-_.]?b79K|ipadapter.*sd15|sd1.?5.*model)\.(bin|safetensors)$", re.I)

SDXL_FACEID_FILES = (
    "ip-adapter-faceid-plusv2_sdxl.bin → Data/Models/IpAdapter (or ComfyUI/models/ipadapter)",
    "ip-adapter-faceid-plusv2_sdxl_lora.safetensors → Data/Models/Lora (or ComfyUI/models/loras)",
    "CLIP-ViT-H-14-laion2B-s32B-b79K.safetensors → Data/Models/ClipVision (or ComfyUI/models/clip_vision)",
    "InsightFace buffalo_l → ComfyUI/models/insightface/models/buffalo_l",
)
SD15_FACEID_FILES = (
    "ip-adapter-faceid-plusv2_sd15.bin → Data/Models/IpAdapter (or ComfyUI/models/ipadapter)",
    "ip-adapter-faceid-plusv2_sd15_lora.safetensors → Data/Models/Lora (or ComfyUI/models/loras)",
    "CLIP-ViT-H-14-laion2B-s32B-b79K.safetensors → Data/Models/ClipVision (or ComfyUI/models/clip_vision)",
    "InsightFace buffalo_l → ComfyUI/models/insightface/models/buffalo_l",
)


@dataclass(frozen=True)
class FacePreservePlan:
    available: bool
    preset: str | None = None
    is_sdxl: bool = True
    reason: str = ""
    denoise: float | None = None
    detail_denoise: float | None = None
    weight: float = 0.9
    weight_faceidv2: float = 1.2
    lora_strength: float = 0.6
    provider: str = "CPU"
    method: str = "faceid"
    swap_model: str | None = None


def combo_values(info: dict[str, Any] | None, node: str, field: str) -> list[str]:
    if not info:
        return []
    node_info = info.get(node, {}).get("input", {}).get("required", {})
    raw = node_info.get(field, [[]])
    values = raw[0] if isinstance(raw, list) and raw else raw
    if isinstance(values, list) and values and isinstance(values[0], list):
        values = values[0]
    return [str(item) for item in values] if isinstance(values, list) else []


def face_preserve_denoise(denoise: float) -> float:
    return max(float(denoise), FACE_PRESERVE_MIN_DENOISE)


def required_faceid_files(is_sdxl: bool) -> tuple[str, ...]:
    return SDXL_FACEID_FILES if is_sdxl else SD15_FACEID_FILES


def missing_faceid_reason(is_sdxl: bool, checkpoint: str | None = None) -> str:
    arch = "SDXL" if is_sdxl else "SD 1.5"
    files = "; ".join(required_faceid_files(is_sdxl))
    model_bit = f" {checkpoint} is {arch}." if checkpoint else f" This checkpoint is {arch}."
    return (
        f"Keep face cannot run.{model_bit} "
        f"ComfyUI FaceID needs the {arch} files, which were not found: {files}. "
        "Plain img2img will run instead. SDXL FaceID files cannot be used with an SD 1.5 checkpoint, and SD 1.5 FaceID files cannot be used with SDXL."
    )


def _first_match(names: list[str], pattern: re.Pattern[str]) -> str | None:
    for name in names:
        if pattern.search(name.replace("\\", "/").split("/")[-1]):
            return name
    return None


def _faceid_nodes_present(info: dict[str, Any] | None) -> bool:
    if not info:
        return False
    return all(node in info for node in FACEID_NODES)


def _plus_v2_plan(is_sdxl: bool, denoise: float) -> FacePreservePlan:
    # Plus V2 likeness is strongest with a high v2 weight; cubiq's FaceID tests
    # used about 2.0. LoRA stays at 0.6 so prompt adherence does not collapse.
    return FacePreservePlan(
        available=True,
        preset="FACEID PLUS V2",
        is_sdxl=is_sdxl,
        reason="IP-Adapter FaceID Plus V2",
        denoise=face_preserve_denoise(denoise),
        detail_denoise=FACE_DETAIL_DENOISE,
        weight=1.0,
        weight_faceidv2=2.0,
        lora_strength=0.6,
    )


def _z_image_swap_model(object_info: dict[str, Any] | None) -> str | None:
    names = combo_values(object_info, ZIMAGE_REACTOR_NODE, "swap_model")
    for name in names:
        if name.replace("\\", "/").split("/")[-1].lower() == ZIMAGE_SWAP_MODEL:
            return name
    for name in names:
        lowered = name.lower()
        if "inswapper" in lowered and lowered.endswith(".onnx"):
            return name
    return None


def plan_z_image_face_preserve(object_info: dict[str, Any] | None) -> FacePreservePlan:
    """Z-Image Turbo has no FaceID adapter. Keep face uses an uncensored ReActor swap."""
    if not object_info or ZIMAGE_REACTOR_NODE not in object_info:
        return FacePreservePlan(
            available=False,
            is_sdxl=False,
            method="faceswap",
            reason=ZIMAGE_FACE_PRESERVE_REASON,
        )
    swap_model = _z_image_swap_model(object_info)
    if not swap_model:
        return FacePreservePlan(
            available=False,
            is_sdxl=False,
            method="faceswap",
            reason=(
                "Keep face on Z-Image Turbo needs inswapper_128.onnx in ComfyUI/models/insightface. "
                "Download https://github.com/deepinsight/insightface/releases/download/model-zoo/inswapper_128.onnx "
                "and InsightFace buffalo_l from "
                "https://github.com/deepinsight/insightface/releases/download/model-zoo/buffalo_l.zip "
                "into ComfyUI/models/insightface/models/buffalo_l. "
                "Plain img2img will run until that file is installed."
            ),
        )
    return FacePreservePlan(
        available=True,
        preset="REACTOR",
        is_sdxl=False,
        method="faceswap",
        swap_model=swap_model,
        reason="ReActor copies the source face onto the Z-Image result.",
    )


def plan_face_preserve(
    object_info: dict[str, Any] | None,
    *,
    checkpoint: str | None = None,
    denoise: float = 0.55,
    keep_face: bool = True,
) -> FacePreservePlan:
    """Return a FaceID plan, or an unavailable plan that keeps vanilla img2img."""
    if not keep_face:
        return FacePreservePlan(available=False, reason="Face preservation is off.")
    if is_z_image_name(checkpoint):
        return plan_z_image_face_preserve(object_info)
    if not _faceid_nodes_present(object_info):
        return FacePreservePlan(
            available=False,
            reason=(
                "ComfyUI 0.49 has no built-in FaceID nodes. Install ComfyUI_IPAdapter_plus "
                "and the FaceID models for this checkpoint, then restart ComfyUI. "
                "Plain img2img will run until then."
            ),
        )

    is_sdxl = looks_like_sdxl(checkpoint)
    ipadapter_files = combo_values(object_info, "IPAdapterModelLoader", "ipadapter_file")
    lora_files = combo_values(object_info, "LoraLoader", "lora_name")
    clip_vision_files = combo_values(object_info, "CLIPVisionLoader", "clip_name")
    can_list_models = bool(ipadapter_files or lora_files or "IPAdapterModelLoader" in (object_info or {}))

    plus_model = _first_match(ipadapter_files, _PLUS_V2_MODEL[is_sdxl])
    plus_lora = _first_match(lora_files, _PLUS_V2_LORA[is_sdxl])
    clip_vision = _first_match(clip_vision_files, _CLIP_VISION_H)
    if plus_model and plus_lora and (clip_vision or not clip_vision_files):
        return _plus_v2_plan(is_sdxl, denoise)

    base_model = _first_match(ipadapter_files, _BASE_MODEL[is_sdxl])
    base_lora = _first_match(lora_files, _BASE_LORA[is_sdxl])
    if base_model and base_lora:
        return FacePreservePlan(
            available=True,
            preset="FACEID",
            is_sdxl=is_sdxl,
            reason="IP-Adapter FaceID",
            denoise=face_preserve_denoise(denoise),
            detail_denoise=FACE_DETAIL_DENOISE,
            weight=1.0,
            weight_faceidv2=1.0,
        )

    if not can_list_models:
        # Nodes exist but this ComfyUI build does not expose the file lists.
        # Unified Loader still picks SD 1.5 vs SDXL from the loaded checkpoint,
        # so a missing matching file fails at runtime and falls back.
        plan = _plus_v2_plan(is_sdxl, denoise)
        return FacePreservePlan(
            available=True,
            preset=plan.preset,
            is_sdxl=is_sdxl,
            reason="IP-Adapter FaceID nodes found; model files will be checked at runtime.",
            denoise=plan.denoise,
            detail_denoise=plan.detail_denoise,
            weight=plan.weight,
            weight_faceidv2=plan.weight_faceidv2,
            lora_strength=plan.lora_strength,
        )

    return FacePreservePlan(
        available=False,
        is_sdxl=is_sdxl,
        reason=missing_faceid_reason(is_sdxl, checkpoint),
    )


def architecture_label(checkpoint: str | None) -> str:
    arch = detect_checkpoint_arch(checkpoint)
    if arch == "zimage":
        return "Z-Image Turbo"
    return "SDXL" if arch == "sdxl" else "SD 1.5"
