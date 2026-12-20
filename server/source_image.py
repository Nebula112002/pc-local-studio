"""Prepare uploaded source images for ComfyUI / Forge.

HEIC/HEIF (typical iPhone photos) is converted to PNG before upload. Other
formats are left unchanged. Conversion uses tools already expected on the
machine when possible, so Local Studio does not need a new Python package.
"""

from __future__ import annotations

import base64
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

# ISO BMFF brands used by HEIC/HEIF stills, including iPhone photos.
_HEIF_BRANDS = {
    b"heic",
    b"heix",
    b"hevc",
    b"hevx",
    b"heim",
    b"heis",
    b"hevm",
    b"hevs",
    b"mif1",
    b"msf1",
    b"miaf",
}


def decode_image_b64(image_b64: str) -> bytes:
    payload = image_b64.strip()
    if payload.startswith("data:") and "," in payload:
        payload = payload.split(",", 1)[1]
    return base64.b64decode(payload)


def is_heic(image_bytes: bytes) -> bool:
    """True when bytes look like a HEIF/HEIC container (ftyp brand)."""
    if len(image_bytes) < 12 or image_bytes[4:8] != b"ftyp":
        return False
    brands = {image_bytes[8:12]}
    # Compatible brands follow the ftyp box: size(4) + 'ftyp'(4) + major(4) + minor(4)
    box_size = int.from_bytes(image_bytes[0:4], "big")
    end = min(len(image_bytes), box_size if box_size >= 16 else 12)
    offset = 16
    while offset + 4 <= end:
        brands.add(image_bytes[offset : offset + 4])
        offset += 4
    return bool(brands & _HEIF_BRANDS)


def prepare_source_image_b64(image_b64: str) -> str:
    """Return base64 ComfyUI can load. HEIC/HEIF becomes PNG; other bytes pass through."""
    raw = decode_image_b64(image_b64)
    if not is_heic(raw):
        return image_b64
    png = convert_heic_to_png(raw)
    return base64.b64encode(png).decode("ascii")


def convert_heic_to_png(image_bytes: bytes) -> bytes:
    """Decode HEIC/HEIF to PNG, applying container/EXIF orientation."""
    errors: list[str] = []

    # Prefer decoders already on the machine. No network conversion.
    converters = (
        (
            _convert_with_windows_wic,
            _convert_with_ffmpeg,
            _convert_with_heif_convert,
            _convert_with_pillow_heif,
        )
        if sys.platform == "win32"
        else (
            _convert_with_heif_convert,
            _convert_with_pillow_heif,
            _convert_with_ffmpeg,
            _convert_with_windows_wic,
        )
    )
    for convert in converters:
        png = convert(image_bytes, errors)
        if png:
            return png

    detail = "; ".join(errors) if errors else "no local HEIC decoder available"
    raise RuntimeError(
        "Could not convert HEIC/HEIF source image to PNG on this PC. "
        "Install a local decoder: ffmpeg on PATH, or on Windows the HEVC Video "
        "Extensions codec (HEIF Image Extensions alone cannot decode iPhone HEVC photos). "
        f"Details: {detail}"
    )


def _convert_with_pillow_heif(image_bytes: bytes, errors: list[str]) -> bytes | None:
    try:
        import pillow_heif  # type: ignore
        from PIL import Image, ImageOps
    except ImportError:
        return None
    try:
        pillow_heif.register_heif_opener()
        from io import BytesIO

        with Image.open(BytesIO(image_bytes)) as image:
            # pillow-heif applies HEIF transforms by default; only transpose leftover EXIF.
            oriented = ImageOps.exif_transpose(image) if image.getexif().get(274, 1) != 1 else image
            out = BytesIO()
            oriented.save(out, format="PNG")
            return out.getvalue()
    except Exception as exc:  # noqa: BLE001 — try the next decoder
        errors.append(f"pillow-heif: {exc}")
        return None


def _convert_with_ffmpeg(image_bytes: bytes, errors: list[str]) -> bytes | None:
    tool = shutil.which("ffmpeg")
    if not tool:
        return None
    try:
        with tempfile.TemporaryDirectory(prefix="local_studio_heic_") as tmp:
            src = Path(tmp) / "source.heic"
            dst = Path(tmp) / "converted.png"
            src.write_bytes(image_bytes)
            # Default autorotation stays on so the display-matrix rotation is applied.
            completed = subprocess.run(
                [
                    tool,
                    "-hide_banner",
                    "-y",
                    "-i",
                    str(src),
                    "-frames:v",
                    "1",
                    "-update",
                    "1",
                    str(dst),
                ],
                check=False,
                capture_output=True,
                text=True,
                timeout=60,
            )
            stderr = (completed.stderr or completed.stdout or "").strip()
            if completed.returncode != 0 or not dst.exists():
                errors.append("ffmpeg: " + (stderr or f"exit {completed.returncode}"))
                return None
            png = dst.read_bytes()
            if png[:8] != b"\x89PNG\r\n\x1a\n":
                errors.append("ffmpeg: output was not PNG" + (f" ({stderr})" if stderr else ""))
                return None
            return png
    except Exception as exc:  # noqa: BLE001
        errors.append(f"ffmpeg: {exc}")
        return None


def _convert_with_heif_convert(image_bytes: bytes, errors: list[str]) -> bytes | None:
    tool = shutil.which("heif-convert")
    if not tool:
        return None
    try:
        with tempfile.TemporaryDirectory(prefix="local_studio_heic_") as tmp:
            src = Path(tmp) / "source.heic"
            dst = Path(tmp) / "converted.png"
            src.write_bytes(image_bytes)
            completed = subprocess.run(
                [tool, str(src), str(dst)],
                check=False,
                capture_output=True,
                text=True,
                timeout=60,
            )
            if completed.returncode != 0 or not dst.exists():
                errors.append(
                    "heif-convert: "
                    + (completed.stderr or completed.stdout or f"exit {completed.returncode}").strip()
                )
                return None
            png = dst.read_bytes()
            if png[:8] != b"\x89PNG\r\n\x1a\n":
                errors.append("heif-convert: output was not PNG")
                return None
            return png
    except Exception as exc:  # noqa: BLE001
        errors.append(f"heif-convert: {exc}")
        return None


_WINDOWS_WIC_SCRIPT = r"""
param(
    [Parameter(Mandatory = $true)][string]$InPath,
    [Parameter(Mandatory = $true)][string]$OutPath
)
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Runtime.WindowsRuntime | Out-Null

function Await-Op($WinRtTask, [Type]$ResultType) {
    $asTask = [System.WindowsRuntimeSystemExtensions].GetMethods() |
        Where-Object {
            $_.Name -eq 'AsTask' -and
            $_.GetParameters().Count -eq 1 -and
            $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'
        } |
        Select-Object -First 1
    $netTask = $asTask.MakeGenericMethod($ResultType).Invoke($null, @($WinRtTask))
    $netTask.Wait(-1) | Out-Null
    return $netTask.Result
}

function Await-Action($WinRtTask) {
    $asTask = [System.WindowsRuntimeSystemExtensions].GetMethods() |
        Where-Object {
            $_.Name -eq 'AsTask' -and
            $_.GetParameters().Count -eq 1 -and
            -not $_.IsGenericMethod
        } |
        Select-Object -First 1
    $netTask = $asTask.Invoke($null, @($WinRtTask))
    $netTask.Wait(-1) | Out-Null
}

[Windows.Storage.StorageFile,Windows.Storage,ContentType=WindowsRuntime] | Out-Null
[Windows.Storage.FileAccessMode,Windows.Storage,ContentType=WindowsRuntime] | Out-Null
[Windows.Graphics.Imaging.BitmapDecoder,Windows.Graphics,ContentType=WindowsRuntime] | Out-Null
[Windows.Graphics.Imaging.BitmapEncoder,Windows.Graphics,ContentType=WindowsRuntime] | Out-Null
[Windows.Graphics.Imaging.BitmapPixelFormat,Windows.Graphics,ContentType=WindowsRuntime] | Out-Null
[Windows.Graphics.Imaging.BitmapAlphaMode,Windows.Graphics,ContentType=WindowsRuntime] | Out-Null
[Windows.Graphics.Imaging.BitmapTransform,Windows.Graphics,ContentType=WindowsRuntime] | Out-Null
[Windows.Graphics.Imaging.ExifOrientationMode,Windows.Graphics,ContentType=WindowsRuntime] | Out-Null
[Windows.Graphics.Imaging.ColorManagementMode,Windows.Graphics,ContentType=WindowsRuntime] | Out-Null
[Windows.Storage.Streams.IRandomAccessStream,Windows.Storage.Streams,ContentType=WindowsRuntime] | Out-Null
[Windows.Storage.Streams.InMemoryRandomAccessStream,Windows.Storage.Streams,ContentType=WindowsRuntime] | Out-Null

$file = Await-Op ([Windows.Storage.StorageFile]::GetFileFromPathAsync($InPath)) ([Windows.Storage.StorageFile])
$inStream = Await-Op ($file.OpenAsync([Windows.Storage.FileAccessMode]::Read)) ([Windows.Storage.Streams.IRandomAccessStream])
$decoder = Await-Op ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($inStream)) ([Windows.Graphics.Imaging.BitmapDecoder])

$transform = New-Object Windows.Graphics.Imaging.BitmapTransform
$pixelData = Await-Op ($decoder.GetPixelDataAsync(
    [Windows.Graphics.Imaging.BitmapPixelFormat]::Bgra8,
    [Windows.Graphics.Imaging.BitmapAlphaMode]::Premultiplied,
    $transform,
    [Windows.Graphics.Imaging.ExifOrientationMode]::RespectExifOrientation,
    [Windows.Graphics.Imaging.ColorManagementMode]::DoNotColorManage
)) ([Windows.Graphics.Imaging.PixelDataProvider])

$width = [uint32]$decoder.OrientedPixelWidth
$height = [uint32]$decoder.OrientedPixelHeight
$pixels = $pixelData.DetachPixelData()

$outStream = New-Object Windows.Storage.Streams.InMemoryRandomAccessStream
$encoder = Await-Op ([Windows.Graphics.Imaging.BitmapEncoder]::CreateAsync(
    [Windows.Graphics.Imaging.BitmapEncoder]::PngEncoderId,
    $outStream
)) ([Windows.Graphics.Imaging.BitmapEncoder])
$encoder.SetPixelData(
    [Windows.Graphics.Imaging.BitmapPixelFormat]::Bgra8,
    [Windows.Graphics.Imaging.BitmapAlphaMode]::Premultiplied,
    $width,
    $height,
    96,
    96,
    $pixels
)
Await-Action ($encoder.FlushAsync())

$outStream.Seek(0)
$reader = New-Object Windows.Storage.Streams.DataReader($outStream.GetInputStreamAt(0))
[void](Await-Op ($reader.LoadAsync([uint32]$outStream.Size)) ([uint32]))
$bytes = New-Object byte[] $outStream.Size
$reader.ReadBytes($bytes)
[System.IO.File]::WriteAllBytes($OutPath, $bytes)
$reader.Dispose()
$outStream.Dispose()
$inStream.Dispose()
"""


def _convert_with_windows_wic(image_bytes: bytes, errors: list[str]) -> bytes | None:
    if sys.platform != "win32":
        return None
    powershell = shutil.which("powershell") or shutil.which("pwsh")
    if not powershell:
        errors.append("Windows WIC: PowerShell not found")
        return None
    try:
        with tempfile.TemporaryDirectory(prefix="local_studio_heic_") as tmp:
            src = Path(tmp) / "source.heic"
            dst = Path(tmp) / "converted.png"
            script = Path(tmp) / "convert_heic.ps1"
            src.write_bytes(image_bytes)
            script.write_text(_WINDOWS_WIC_SCRIPT, encoding="utf-8")
            completed = subprocess.run(
                [
                    powershell,
                    "-NoProfile",
                    "-NonInteractive",
                    "-ExecutionPolicy",
                    "Bypass",
                    "-File",
                    str(script),
                    "-InPath",
                    str(src),
                    "-OutPath",
                    str(dst),
                ],
                check=False,
                capture_output=True,
                text=True,
                timeout=60,
            )
            if completed.returncode != 0 or not dst.exists():
                errors.append(
                    "Windows WIC: "
                    + (completed.stderr or completed.stdout or f"exit {completed.returncode}").strip()
                )
                return None
            png = dst.read_bytes()
            if png[:8] != b"\x89PNG\r\n\x1a\n":
                errors.append("Windows WIC: output was not PNG")
                return None
            return png
    except Exception as exc:  # noqa: BLE001
        errors.append(f"Windows WIC: {exc}")
        return None


def heic_decoder_available() -> bool:
    if shutil.which("ffmpeg") or shutil.which("heif-convert"):
        return True
    try:
        import pillow_heif  # noqa: F401
        from PIL import Image  # noqa: F401

        return True
    except ImportError:
        pass
    if sys.platform == "win32" and (shutil.which("powershell") or shutil.which("pwsh")):
        return True
    return False
