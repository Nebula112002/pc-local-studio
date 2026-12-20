"""Compute img2img encode dimensions and read source image size from raw bytes."""

from __future__ import annotations

import struct


def round_down_to_multiple_of_8(value: int) -> int:
    return max(8, (int(value) // 8) * 8)


def compute_img2img_encode_dimensions(
    source_width: int,
    source_height: int,
    target_width: int,
    target_height: int,
) -> tuple[int, int] | None:
    """Return encode (width, height) when source must be downscaled, else None.

    The source is scaled down to fit inside the generation target box
    (``target_width`` × ``target_height`` from Local Studio), preserving aspect
    ratio. Dimensions are floored to multiples of 8 for the VAE. Smaller sources
    are never upscaled.
    """
    if source_width <= 0 or source_height <= 0:
        raise ValueError("Source image dimensions must be positive.")

    box_w = round_down_to_multiple_of_8(target_width)
    box_h = round_down_to_multiple_of_8(target_height)

    if source_width <= box_w and source_height <= box_h:
        return None

    scale = min(box_w / source_width, box_h / source_height)
    if scale >= 1.0:
        return None

    enc_w = round_down_to_multiple_of_8(source_width * scale)
    enc_h = round_down_to_multiple_of_8(source_height * scale)
    return enc_w, enc_h


def read_image_dimensions(image_bytes: bytes) -> tuple[int, int] | None:
    """Read width and height from common image headers.

    Returns None when the format is unsupported or the header is unreadable.
    Callers must treat None as "size unknown" and leave the upload unchanged.
    """
    try:
        if len(image_bytes) >= 24 and image_bytes[:8] == b"\x89PNG\r\n\x1a\n":
            width, height = struct.unpack(">II", image_bytes[16:24])
            if width > 0 and height > 0:
                return int(width), int(height)
            return None

        if len(image_bytes) >= 2 and image_bytes[:2] == b"\xff\xd8":
            return _jpeg_dimensions(image_bytes)

        if len(image_bytes) >= 30 and image_bytes[0:4] == b"RIFF" and image_bytes[8:12] == b"WEBP":
            return _webp_dimensions(image_bytes)

        if len(image_bytes) >= 10 and image_bytes[:6] in (b"GIF87a", b"GIF89a"):
            width, height = struct.unpack("<HH", image_bytes[6:10])
            if width > 0 and height > 0:
                return int(width), int(height)
            return None

        if len(image_bytes) >= 26 and image_bytes[:2] == b"BM":
            width, height = struct.unpack("<ii", image_bytes[18:26])
            width, height = abs(int(width)), abs(int(height))
            if width > 0 and height > 0:
                return width, height
            return None
    except (ValueError, struct.error, IndexError):
        return None

    return None


def img2img_encode_size(
    image_bytes: bytes,
    target_width: int,
    target_height: int,
) -> tuple[int, int] | None:
    """Return ImageScale size, or None to keep LoadImage → VAEEncode unchanged."""
    dims = read_image_dimensions(image_bytes)
    if dims is None:
        return None
    try:
        return compute_img2img_encode_dimensions(dims[0], dims[1], target_width, target_height)
    except ValueError:
        return None


def _jpeg_dimensions(data: bytes) -> tuple[int, int] | None:
    index = 2
    length = len(data)
    while index < length:
        if data[index] != 0xFF:
            index += 1
            continue
        while index < length and data[index] == 0xFF:
            index += 1
        if index >= length:
            break
        marker = data[index]
        index += 1
        if marker in (0xD8, 0xD9):
            continue
        if index + 1 >= length:
            break
        segment_length = struct.unpack(">H", data[index : index + 2])[0]
        if segment_length < 2:
            break
        if marker in (
            0xC0,
            0xC1,
            0xC2,
            0xC3,
            0xC5,
            0xC6,
            0xC7,
            0xC9,
            0xCA,
            0xCB,
            0xCD,
            0xCE,
            0xCF,
        ):
            if index + 7 > length:
                break
            height, width = struct.unpack(">HH", data[index + 3 : index + 7])
            if width > 0 and height > 0:
                return int(width), int(height)
            return None
        index += segment_length
    return None


def _webp_dimensions(data: bytes) -> tuple[int, int] | None:
    offset = 12
    length = len(data)
    while offset + 8 <= length:
        chunk_fourcc = data[offset : offset + 4]
        chunk_size = struct.unpack("<I", data[offset + 4 : offset + 8])[0]
        chunk_start = offset + 8
        chunk_end = chunk_start + chunk_size + (chunk_size & 1)
        if chunk_fourcc == b"VP8 " and chunk_start + 10 <= length:
            width, height = struct.unpack("<HH", data[chunk_start + 6 : chunk_start + 10])
            return (width & 0x3FFF), (height & 0x3FFF)
        if chunk_fourcc == b"VP8L" and chunk_start + 5 <= length:
            bits = struct.unpack("<I", data[chunk_start + 1 : chunk_start + 5])[0]
            width = (bits & 0x3FFF) + 1
            height = ((bits >> 14) & 0x3FFF) + 1
            return width, height
        if chunk_fourcc == b"VP8X" and chunk_start + 10 <= length:
            width = 1 + struct.unpack("<I", data[chunk_start + 4 : chunk_start + 7] + b"\x00")[0]
            height = 1 + struct.unpack("<I", data[chunk_start + 7 : chunk_start + 10] + b"\x00")[0]
            return width, height
        offset = chunk_end
    return None
