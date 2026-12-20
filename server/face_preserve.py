"""Detect and plan SDXL/SD1.5 IP-Adapter FaceID for img2img identity lock."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

# FaceID holds identity, so img2img can rewrite pose, clothes, scene, and weather.
FACE_PRESERVE_MIN_DENOISE = 0.82

FACEID_NODES = ("IPAdapterUnifiedLoaderFaceID", "IPAdapterFaceID")

_SDXL_TOKENS = (
    "sdxl",
    "xl",
    "pony",
    "illustrious",
    "juggernaut",
    "noobai",
    "animagine",
)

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


@dataclass(frozen=True)
class FacePreservePlan:
    available: bool
    preset: str | None = None
    is_sdxl: bool = True
    reason: str = ""
    denoise: float | None = None
    weight: float = 0.9
    weight_faceidv2: float = 1.2
    lora_strength: float = 0.6
    provider: str = "CPU"


def combo_values(info: dict[str, Any] | None, node: str, field: str) -> list[str]:
    if not info:
        return []
    node_info = info.get(node, {}).get("input", {}).get("required", {})
    values = node_info.get(field, [[]])[0]
    return [str(item) for item in values] if isinstance(values, list) else []


def looks_like_sdxl(checkpoint: str | None) -> bool:
    if not checkpoint:
        return True
    lowered = checkpoint.lower()
    if any(token in lowered for token in ("sd15", "sd_15", "sd-1-5", "v1-5", "sd1.5")):
        return False
    if any(token in lowered for token in _SDXL_TOKENS):
        return True
    # Local Studio defaults to 1024px SDXL checkpoints such as Juggernaut.
    return True


def face_preserve_denoise(denoise: float) -> float:
    return max(float(denoise), FACE_PRESERVE_MIN_DENOISE)


def _first_match(names: list[str], pattern: re.Pattern[str]) -> str | None:
    for name in names:
        if pattern.search(name.replace("\\", "/").split("/")[-1]):
            return name
    return None


def _faceid_nodes_present(info: dict[str, Any] | None) -> bool:
    if not info:
        return False
    return all(node in info for node in FACEID_NODES)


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
    if not _faceid_nodes_present(object_info):
        return FacePreservePlan(
            available=False,
            reason=(
                "ComfyUI 0.49 has no built-in FaceID nodes. Install ComfyUI_IPAdapter_plus "
                "and the SDXL FaceID models, then restart ComfyUI."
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
        return FacePreservePlan(
            available=True,
            preset="FACEID PLUS V2",
            is_sdxl=is_sdxl,
            reason="IP-Adapter FaceID Plus V2",
            denoise=face_preserve_denoise(denoise),
            weight=0.85,
            weight_faceidv2=1.3,
        )

    base_model = _first_match(ipadapter_files, _BASE_MODEL[is_sdxl])
    base_lora = _first_match(lora_files, _BASE_LORA[is_sdxl])
    if base_model and base_lora:
        return FacePreservePlan(
            available=True,
            preset="FACEID",
            is_sdxl=is_sdxl,
            reason="IP-Adapter FaceID",
            denoise=face_preserve_denoise(denoise),
            weight=1.0,
            weight_faceidv2=1.0,
        )

    if not can_list_models:
        # Nodes exist but this ComfyUI build does not expose the file lists.
        return FacePreservePlan(
            available=True,
            preset="FACEID PLUS V2",
            is_sdxl=is_sdxl,
            reason="IP-Adapter FaceID nodes found; model files will be checked at runtime.",
            denoise=face_preserve_denoise(denoise),
        )

    arch = "SDXL" if is_sdxl else "SD1.5"
    return FacePreservePlan(
        available=False,
        is_sdxl=is_sdxl,
        reason=(
            f"FaceID nodes are installed, but the {arch} FaceID model and LoRA were not found. "
            "Vanilla img2img will run until those files are in place."
        ),
    )
