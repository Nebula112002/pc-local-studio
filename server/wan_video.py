from __future__ import annotations

from typing import Any

WAN_TEXT_ENCODER = "umt5_xxl_fp8_e4m3fn_scaled.safetensors"
WAN_TEXT_ENCODER_FOLDER = "text_encoders"
WAN_VAE_14B = "wan_2.1_vae.safetensors"
WAN_VAE_FOLDER = "vae"
WAN_DIFFUSION_FOLDER = "diffusion_models"
WAN_LORA_FOLDER = "loras"

# 12 GB cards cannot keep a 14B fp8 expert resident; stay at 480p-class frames.
WAN_MAX_PIXELS = 832 * 480
WAN_MAX_FRAMES = 49
WAN_MIN_FRAMES = 9
WAN_ALIGN = 16


def _names(info: dict[str, Any], node: str, field: str) -> list[str]:
    node_info = info.get(node, {}).get("input", {}).get("required", {})
    values = node_info.get(field, [[]])[0]
    return list(values) if isinstance(values, list) else []


def pick_name(names: list[str], *needles: str) -> str | None:
    lowered = [(name, name.lower()) for name in names]
    for needle in needles:
        token = needle.lower()
        for name, low in lowered:
            if token in low:
                return name
    return None


def is_svd_checkpoint_name(name: str) -> bool:
    lowered = name.lower()
    return "svd" in lowered or "stable-video" in lowered or "stable_video" in lowered


def is_wan_name(name: str | None) -> bool:
    return bool(name) and "wan" in name.lower()


def wan_family(name: str | None) -> str:
    lowered = (name or "").lower()
    if "ti2v" in lowered:
        return "ti2v"
    if "i2v" in lowered:
        return "i2v"
    if "t2v" in lowered:
        return "t2v"
    return "wan"


def list_unet_names(info: dict[str, Any]) -> list[str]:
    return _names(info, "UNETLoader", "unet_name")


def list_lora_names(info: dict[str, Any]) -> list[str]:
    return _names(info, "LoraLoaderModelOnly", "lora_name") or _names(info, "LoraLoader", "lora_name")


def list_clip_names(info: dict[str, Any]) -> list[str]:
    return _names(info, "CLIPLoader", "clip_name")


def list_vae_names(info: dict[str, Any]) -> list[str]:
    return _names(info, "VAELoader", "vae_name")


def list_svd_checkpoints(info: dict[str, Any]) -> list[str]:
    names = _names(info, "ImageOnlyCheckpointLoader", "ckpt_name")
    return [name for name in names if is_svd_checkpoint_name(name)]


def list_wan_unets(info: dict[str, Any]) -> list[str]:
    return [name for name in list_unet_names(info) if is_wan_name(name)]


def _pair_for_family(unets: list[str], family: str) -> tuple[str | None, str | None]:
    family_unets = [name for name in unets if wan_family(name) == family]
    high = pick_name(family_unets, "high_noise", "high-noise", "highnoise")
    low = pick_name(family_unets, "low_noise", "low-noise", "lownoise")
    if high is None and family_unets:
        high = family_unets[0]
    return high, low


def list_video_models(info: dict[str, Any]) -> list[str]:
    models: list[str] = []
    unets = list_wan_unets(info)
    for family in ("i2v", "t2v", "ti2v"):
        high, _low = _pair_for_family(unets, family)
        if high and high not in models:
            models.append(high)
    for name in unets:
        if name not in models and "low_noise" not in name.lower() and "low-noise" not in name.lower():
            models.append(name)
    for name in list_svd_checkpoints(info):
        if name not in models:
            models.append(name)
    return models


def has_wan_nodes(info: dict[str, Any]) -> bool:
    needed = ("UNETLoader", "CLIPLoader", "VAELoader", "KSamplerAdvanced", "ModelSamplingSD3")
    return all(node in info for node in needed)


def has_wan_i2v(info: dict[str, Any]) -> bool:
    high, low = _pair_for_family(list_wan_unets(info), "i2v")
    return bool(high and low and "WanImageToVideo" in info and has_wan_nodes(info))


def has_wan_t2v(info: dict[str, Any]) -> bool:
    high, low = _pair_for_family(list_wan_unets(info), "t2v")
    return bool(high and low and "EmptyHunyuanLatentVideo" in info and has_wan_nodes(info))


def has_svd_pipeline(info: dict[str, Any]) -> bool:
    return "SVD_img2vid_Conditioning" in info and bool(list_svd_checkpoints(info))


def missing_file_error(filename: str, folder: str) -> str:
    return f"Missing Wan file: {filename} (folder: {folder})"


def resolve_text_encoder(info: dict[str, Any]) -> str:
    clips = list_clip_names(info)
    picked = pick_name(
        clips,
        "umt5_xxl_fp8_e4m3fn_scaled",
        "umt5_xxl_fp8",
        "umt5_xxl",
        "umt5",
    )
    if picked:
        return picked
    raise RuntimeError(missing_file_error(WAN_TEXT_ENCODER, WAN_TEXT_ENCODER_FOLDER))


def resolve_wan_vae(info: dict[str, Any]) -> str:
    vaes = list_vae_names(info)
    picked = pick_name(vaes, "wan_2.1_vae", "wan2.1_vae", "wan_2.1")
    if picked:
        return picked
    raise RuntimeError(missing_file_error(WAN_VAE_14B, WAN_VAE_FOLDER))


def _lora_for(loras: list[str], family: str, noise: str) -> str | None:
    family_loras = [
        name
        for name in loras
        if "lightx2v" in name.lower() and family in name.lower() and noise in name.lower()
    ]
    if family_loras:
        return family_loras[0]
    # Some installs ship a single t2v LoRA without i2v/t2v in the filename.
    generic = [
        name
        for name in loras
        if "lightx2v" in name.lower() and noise in name.lower() and "i2v" not in name.lower() and "t2v" not in name.lower()
    ]
    return generic[0] if generic else None


def resolve_wan_bundle(
    info: dict[str, Any],
    *,
    mode: str,
    video_model: str | None,
) -> dict[str, Any]:
    unets = list_wan_unets(info)
    if not unets:
        raise RuntimeError(
            "No Wan 2.2 diffusion models found in diffusion_models. "
            "Install wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors and "
            "wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors."
        )

    requested = video_model if is_wan_name(video_model) else None
    family = wan_family(requested) if requested else ("i2v" if mode == "img2video" else "t2v")
    if family not in ("i2v", "t2v"):
        family = "i2v" if mode == "img2video" else "t2v"

    high, low = _pair_for_family(unets, family)
    if requested:
        if "low_noise" in requested.lower() or "low-noise" in requested.lower():
            low = requested
            high = high or pick_name(unets, family, "high")
        else:
            high = requested
            paired_low = requested.lower().replace("high_noise", "low_noise").replace("high-noise", "low-noise")
            low = next((name for name in unets if name.lower() == paired_low), low)

    if mode == "img2video" and family != "i2v":
        high, low = _pair_for_family(unets, "i2v")
        family = "i2v"

    if not high:
        expected = (
            "wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors"
            if family == "i2v"
            else "wan2.2_t2v_high_noise_14B_fp8_scaled.safetensors"
        )
        raise RuntimeError(missing_file_error(expected, WAN_DIFFUSION_FOLDER))
    if not low:
        expected = high.replace("high_noise", "low_noise").replace("high-noise", "low-noise")
        if expected == high:
            expected = (
                "wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors"
                if family == "i2v"
                else "wan2.2_t2v_low_noise_14B_fp8_scaled.safetensors"
            )
        raise RuntimeError(missing_file_error(expected, WAN_DIFFUSION_FOLDER))

    if family == "i2v" and "WanImageToVideo" not in info:
        raise RuntimeError("ComfyUI is missing the WanImageToVideo node needed for Wan 2.2 image-to-video.")
    if family == "t2v" and "EmptyHunyuanLatentVideo" not in info:
        raise RuntimeError("ComfyUI is missing the EmptyHunyuanLatentVideo node needed for Wan 2.2 text-to-video.")
    if not has_wan_nodes(info):
        raise RuntimeError("ComfyUI is missing Wan loader or sampler nodes (UNETLoader, CLIPLoader, VAELoader).")

    loras = list_lora_names(info)
    high_lora = _lora_for(loras, family, "high")
    low_lora = _lora_for(loras, family, "low")
    use_lightning = bool(high_lora and low_lora)

    return {
        "family": family,
        "high": high,
        "low": low,
        "clip": resolve_text_encoder(info),
        "vae": resolve_wan_vae(info),
        "high_lora": high_lora if use_lightning else None,
        "low_lora": low_lora if use_lightning else None,
        "lightning": use_lightning,
    }


def align_dim(value: int, minimum: int = 256, maximum: int = 832) -> int:
    aligned = max(minimum, min(maximum, int(value)))
    aligned = aligned - (aligned % WAN_ALIGN)
    return max(minimum, aligned)


def wan_dimensions(width: int, height: int) -> tuple[int, int]:
    width = max(int(width or 832), 256)
    height = max(int(height or 480), 256)
    scale = min(1.0, (WAN_MAX_PIXELS / float(width * height)) ** 0.5)
    width = align_dim(round(width * scale), maximum=832)
    height = align_dim(round(height * scale), maximum=832)
    if width * height > WAN_MAX_PIXELS:
        if width >= height:
            width = align_dim(int(WAN_MAX_PIXELS / max(height, 1)), maximum=832)
        else:
            height = align_dim(int(WAN_MAX_PIXELS / max(width, 1)), maximum=832)
    return width, height


def wan_length(frames: int | None) -> int:
    length = int(frames or 25)
    length = max(WAN_MIN_FRAMES, min(WAN_MAX_FRAMES, length))
    # Wan length must be 4n+1.
    snapped = ((length - 1) // 4) * 4 + 1
    if snapped < WAN_MIN_FRAMES:
        snapped = WAN_MIN_FRAMES
    return snapped


def wan_fps(fps: int | None) -> int:
    value = int(fps or 16)
    return max(1, min(value, 30))


def wan_sampler_settings(lightning: bool) -> dict[str, Any]:
    if lightning:
        return {
            "steps": 4,
            "cfg": 1.0,
            "sampler": "euler",
            "scheduler": "simple",
            "shift": 5.0,
            "split": 2,
        }
    return {
        "steps": 20,
        "cfg": 3.5,
        "sampler": "euler",
        "scheduler": "simple",
        "shift": 8.0,
        "split": 10,
    }


def should_use_wan(info: dict[str, Any], video_model: str | None, mode: str) -> bool:
    if video_model and is_svd_checkpoint_name(video_model) and has_svd_pipeline(info):
        return False
    if mode == "img2video":
        return has_wan_i2v(info) or bool(list_wan_unets(info))
    return has_wan_t2v(info) or has_wan_i2v(info) or bool(list_wan_unets(info))


def default_video_model(info: dict[str, Any], mode: str = "img2video") -> str | None:
    models = list_video_models(info)
    if not models:
        return None
    if mode == "txt2video":
        preferred = pick_name(models, "t2v", "high_noise")
        if preferred:
            return preferred
    preferred = pick_name(models, "i2v", "high_noise")
    return preferred or models[0]
