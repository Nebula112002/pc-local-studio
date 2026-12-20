"""Detect SD 1.5 vs SDXL checkpoints from filenames and optional local files."""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

# Filename tokens that mean SDXL / SDXL-family even without the letters "sdxl".
_SDXL_TOKENS = (
    "sdxl",
    "pony",
    "illustrious",
    "juggernaut",
    "noobai",
    "animagine",
)

# Explicit SD 1.5 markers.
_SD15_TOKENS = (
    "sd15",
    "sd_15",
    "sd-15",
    "sd-1-5",
    "sd_1.5",
    "sd1.5",
    "v1-5",
    "v1.5",
    "sd_1_5",
)

# Checkpoints whose public names omit "sd15" but are SD 1.5.
_SD15_FAMILIES = (
    "realisticvision",
    "realistic_vision",
    "realistic-vision",
    "epicrealism",
    "deliberate",
    "dreamshaper",
    "chilloutmix",
    "majicmix",
    "revanimated",
    "rev_animated",
    "absolutereality",
    "cyberrealistic",
    "lyriel",
    "protogen",
    "counterfeit",
    "meinamix",
    "toonyou",
    "photon_v1",
    "anything-v3",
    "anythingv3",
    "anything-v5",
    "anythingv5",
)


def _basename(checkpoint: str) -> str:
    return checkpoint.replace("\\", "/").split("/")[-1].lower()


def _has_sdxl_marker(name: str) -> bool:
    if any(token in name for token in _SDXL_TOKENS):
        return True
    return bool(re.search(r"(^|[^a-z0-9])xl([^a-z0-9]|$)", name) or "xl_" in name or "_xl" in name or name.endswith("xl.safetensors") or name.endswith("xl.ckpt"))


def _has_sd15_marker(name: str) -> bool:
    if any(token in name for token in _SD15_TOKENS):
        return True
    if _has_sdxl_marker(name):
        return False
    return any(family in name for family in _SD15_FAMILIES)


def arch_from_safetensors_header(path: Path) -> str | None:
    """Read a .safetensors header and classify SDXL vs SD 1.5 from tensor names."""
    try:
        with path.open("rb") as handle:
            header_len = int.from_bytes(handle.read(8), "little")
            if header_len <= 0 or header_len > 100_000_000:
                return None
            header = json.loads(handle.read(header_len))
    except (OSError, ValueError, json.JSONDecodeError):
        return None
    if not isinstance(header, dict):
        return None
    keys = [str(key) for key in header if key != "__metadata__"]
    if any(key.startswith("conditioner.embedders.1") or ".label_emb." in key for key in keys):
        return "sdxl"
    if any("cond_stage_model" in key for key in keys):
        return "sd15"
    return None


def _candidate_dirs() -> list[Path]:
    dirs: list[Path] = []
    try:
        from server.stability_matrix import resolve_stability_matrix_paths

        paths = resolve_stability_matrix_paths()
    except Exception:
        paths = None
    if paths and paths.models_dir:
        models = Path(paths.models_dir)
        dirs.extend([models / "StableDiffusion", models / "Checkpoints", models])
    if paths and paths.comfyui_package:
        dirs.append(Path(paths.comfyui_package) / "models" / "checkpoints")
    return dirs


@lru_cache(maxsize=64)
def find_checkpoint_file(checkpoint: str) -> str | None:
    name = checkpoint.replace("\\", "/").split("/")[-1]
    direct = Path(checkpoint)
    if direct.is_file():
        return str(direct)
    for folder in _candidate_dirs():
        if not folder.is_dir():
            continue
        candidate = folder / name
        if candidate.is_file():
            return str(candidate)
        try:
            for match in folder.rglob(name):
                if match.is_file():
                    return str(match)
        except OSError:
            continue
    return None


def detect_checkpoint_arch(checkpoint: str | None, *, file_path: str | None = None) -> str:
    """Return ``zimage``, ``sdxl``, or ``sd15``. Unknown names keep the previous SDXL default."""
    from server.z_image import is_z_image_name

    if is_z_image_name(checkpoint):
        return "zimage"
    path_value = file_path
    if path_value is None and checkpoint:
        path_value = find_checkpoint_file(checkpoint)
    if path_value:
        inspected = arch_from_safetensors_header(Path(path_value))
        if inspected:
            return inspected
    if not checkpoint:
        return "sdxl"
    name = _basename(checkpoint)
    if _has_sd15_marker(name):
        return "sd15"
    if _has_sdxl_marker(name):
        return "sdxl"
    return "sdxl"


def looks_like_sdxl(checkpoint: str | None) -> bool:
    return detect_checkpoint_arch(checkpoint) == "sdxl"
