"""Z-Image Turbo model listing, loaders, and sampling defaults."""

from __future__ import annotations

from typing import Any

ZIMAGE_NSFW_MODEL = "zImageTurboNSFW_71FP8.safetensors"
ZIMAGE_NSFW_LORA = "NSFW_master_ZIT_000017532.safetensors"
ZIMAGE_NSFW_LORA_FOLDER = "loras"
ZIMAGE_NSFW_LORA_STRENGTH = 0.8
ZIMAGE_NSFW_LORA_MISSING = (
    "NSFW is on, but NSFW_master_ZIT_000017532.safetensors was not found in the LoRA folder "
    "(loras, or Stability Matrix Data/Models/Lora). Generation continues without that LoRA."
)
ZIMAGE_TEXT_ENCODER = "qwen_3_4b.safetensors"
ZIMAGE_TEXT_ENCODER_FOLDER = "text_encoders"
ZIMAGE_VAE = "ae.safetensors"
ZIMAGE_VAE_FOLDER = "vae"
ZIMAGE_DIFFUSION_FOLDER = "diffusion_models"
ZIMAGE_CLIP_TYPE = "lumina2"
ZIMAGE_SHIFT = 3.0
ZIMAGE_STEPS = 8
ZIMAGE_CFG = 1.0
ZIMAGE_SAMPLER = "res_multistep"
ZIMAGE_SCHEDULER = "simple"
ZIMAGE_REACTOR_NODE = "ReActorFaceSwap"
ZIMAGE_SWAP_MODEL = "inswapper_128.onnx"
ZIMAGE_FACE_PRESERVE_REASON = (
    "Keep face on Z-Image Turbo copies the source face onto the result with ReActor. "
    "SDXL FaceID cannot run on Z-Image. Install the uncensored ReActor node from "
    "https://codeberg.org/Gourieff/comfyui-reactor-node and inswapper_128.onnx "
    "(https://github.com/deepinsight/insightface/releases/download/model-zoo/inswapper_128.onnx) "
    "into ComfyUI/models/insightface, plus InsightFace buffalo_l "
    "(https://github.com/deepinsight/insightface/releases/download/model-zoo/buffalo_l.zip) "
    "unzipped into ComfyUI/models/insightface/models/buffalo_l. "
    "Do not use the GitHub ComfyUI-ReActor build; that build adds a content filter. "
    "Plain img2img will run until those files are installed."
)

HIDDEN_IMAGE_CHECKPOINTS = (
    "realisticvisionv60b1_v60b1vae.safetensors",
    "cyberrealistic_final.safetensors",
)

_ZIMAGE_TOKENS = ("z_image", "z-image", "zimage")


def _basename(name: str) -> str:
    return name.replace("\\", "/").split("/")[-1]


def _names(info: dict[str, Any] | None, node: str, field: str) -> list[str]:
    if not info:
        return []
    node_info = info.get(node, {}).get("input", {}).get("required", {})
    values = node_info.get(field, [[]])[0]
    return [str(item) for item in values] if isinstance(values, list) else []


def is_z_image_name(name: str | None) -> bool:
    if not name:
        return False
    lowered = _basename(name).lower()
    return any(token in lowered for token in _ZIMAGE_TOKENS)


def is_hidden_image_checkpoint(name: str | None) -> bool:
    if not name:
        return False
    lowered = name.replace("\\", "/").lower()
    base = _basename(name).lower()
    return any(hidden == base or hidden in lowered for hidden in HIDDEN_IMAGE_CHECKPOINTS)


def list_z_image_unets(info: dict[str, Any] | None) -> list[str]:
    return [name for name in _names(info, "UNETLoader", "unet_name") if is_z_image_name(name)]


def list_image_checkpoints(info: dict[str, Any] | None) -> list[str]:
    models = []
    for name in _names(info, "CheckpointLoaderSimple", "ckpt_name"):
        lowered = name.lower()
        if any(token in lowered for token in ("svd", "wan", "ti2v", "i2v", "video2")):
            continue
        if is_hidden_image_checkpoint(name):
            continue
        models.append(name)
    return models


def list_image_models(info: dict[str, Any] | None) -> list[str]:
    models: list[str] = []
    for name in list_z_image_unets(info):
        if name not in models:
            models.append(name)
    for name in list_image_checkpoints(info):
        if name not in models:
            models.append(name)
    return models


def preferred_image_model(models: list[str]) -> str | None:
    if not models:
        return None
    for model in models:
        if _basename(model).lower() == ZIMAGE_NSFW_MODEL.lower():
            return model
    z_image = [model for model in models if is_z_image_name(model)]
    if z_image:
        turbo = [model for model in z_image if "turbo" in model.lower()]
        return (turbo or z_image)[0]
    preferred = ("juggernaut", "epicrealism", "realism")
    for needle in preferred:
        for model in models:
            if needle in model.lower():
                return model
    return models[0]


def pick_name(names: list[str], *needles: str) -> str | None:
    lowered = [(name, name.lower()) for name in names]
    for needle in needles:
        token = needle.lower()
        for name, low in lowered:
            if token in low:
                return name
    return None


def missing_file_error(filename: str, folder: str) -> str:
    return f"Missing Z-Image file: {filename} (folder: {folder})"


def resolve_z_image_clip_type(info: dict[str, Any] | None) -> str:
    types = _names(info, "CLIPLoader", "type")
    if ZIMAGE_CLIP_TYPE in types or not types:
        return ZIMAGE_CLIP_TYPE
    if "z_image" in types:
        return "z_image"
    return ZIMAGE_CLIP_TYPE


def resolve_z_image_text_encoder(info: dict[str, Any] | None) -> str:
    clips = _names(info, "CLIPLoader", "clip_name")
    picked = pick_name(clips, "qwen_3_4b", "qwen3_4b", "qwen_3-4b")
    if picked:
        return picked
    raise RuntimeError(missing_file_error(ZIMAGE_TEXT_ENCODER, ZIMAGE_TEXT_ENCODER_FOLDER))


def _combo_names(info: dict[str, Any] | None, node: str, field: str) -> list[str]:
    if not info:
        return []
    node_info = info.get(node, {}).get("input", {}).get("required", {})
    raw = node_info.get(field, [[]])
    values = raw[0] if isinstance(raw, list) and raw else raw
    if isinstance(values, list) and values and isinstance(values[0], list):
        values = values[0]
    if isinstance(raw, list) and len(raw) > 1 and isinstance(raw[1], dict) and isinstance(raw[1].get("options"), list):
        values = raw[1]["options"]
    return [str(item) for item in values] if isinstance(values, list) else []


def list_z_image_loras(info: dict[str, Any] | None) -> list[str]:
    names = _combo_names(info, "LoraLoaderModelOnly", "lora_name")
    if not names:
        names = _combo_names(info, "LoraLoader", "lora_name")
    return names


def resolve_z_image_nsfw_lora(info: dict[str, Any] | None) -> str | None:
    wanted = ZIMAGE_NSFW_LORA.lower()
    for name in list_z_image_loras(info):
        if _basename(name).lower() == wanted:
            return name
    return None


def resolve_z_image_vae(info: dict[str, Any] | None) -> str:
    vaes = _names(info, "VAELoader", "vae_name")
    picked = pick_name(vaes, "ae.safetensors")
    if picked:
        return picked
    for name in vaes:
        if _basename(name).lower() in {"ae.safetensors", "ae.sft"}:
            return name
    raise RuntimeError(missing_file_error(ZIMAGE_VAE, ZIMAGE_VAE_FOLDER))


def z_image_weight_dtype(unet_name: str) -> str:
    return "fp8_e4m3fn" if "fp8" in unet_name.lower() else "default"


def z_image_sampling(
    steps: int | None,
    cfg_scale: float | None,
    sampler: str | None,
    scheduler: str | None,
) -> dict[str, Any]:
    step_count = int(steps or ZIMAGE_STEPS)
    if step_count < 8 or step_count > 9:
        step_count = ZIMAGE_STEPS
    sampler_name = sampler if sampler in ("res_multistep", "euler") else ZIMAGE_SAMPLER
    return {
        "steps": step_count,
        "cfg": ZIMAGE_CFG,
        "sampler": sampler_name or ZIMAGE_SAMPLER,
        "scheduler": ZIMAGE_SCHEDULER,
        "shift": ZIMAGE_SHIFT,
    }


def apply_z_image_sampling(params: Any) -> Any:
    sampling = z_image_sampling(params.steps, params.cfg_scale, params.sampler, params.scheduler)
    params.steps = sampling["steps"]
    params.cfg_scale = sampling["cfg"]
    params.sampler = sampling["sampler"]
    params.scheduler = sampling["scheduler"]
    return params
