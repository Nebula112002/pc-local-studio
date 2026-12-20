"""Combine img2img clothing, scene, and action fields with the free-text prompt."""

from __future__ import annotations


def _clean(value: str | None) -> str:
    return " ".join((value or "").split())


def _already_present(haystack: str, needle: str) -> bool:
    if not haystack or not needle:
        return False
    return needle.casefold() in haystack.casefold()


def compose_img2img_prompt(
    prompt: str | None = "",
    *,
    outfit: str | None = "",
    scene: str | None = "",
    action: str | None = "",
) -> str:
    """Join optional img2img controls with the prompt box.

    Empty fields are skipped. A field already written in the prompt is not
    repeated, so character-profile scene fills stay intact.
    """
    base = _clean(prompt)
    extras: list[str] = []
    action_text = _clean(action)
    outfit_text = _clean(outfit)
    scene_text = _clean(scene)

    if action_text and not _already_present(base, action_text):
        extras.append(action_text)
    if outfit_text and not _already_present(base, outfit_text):
        wearing = outfit_text if outfit_text.casefold().startswith("wearing ") else f"wearing {outfit_text}"
        if not _already_present(base, wearing) and not _already_present(base, outfit_text):
            extras.append(wearing)
    if scene_text and not _already_present(base, scene_text):
        extras.append(scene_text)

    return ", ".join([*extras, base] if base else extras)
