"""
image_processing.py
===================
Everything that touches an uploaded file *before* it reaches the model:

* validation  (extension, size, real image content, pixel dimensions)
* secure storage in a temporary folder (random UUID names, never the client's)
* preprocessing (EXIF rotation fix, RGB conversion, optional downscale)
* image statistics and a small thumbnail for the history page (OpenCV)
* temporary file cleanup

Pillow is used for decoding/validation and OpenCV for analysis/thumbnails.
"""
from __future__ import annotations

import base64
import io
import os
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from werkzeug.utils import secure_filename

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png"}
ALLOWED_FORMATS = {"JPEG", "PNG"}          # what Pillow reports for the real content
MAX_FILE_BYTES = 10 * 1024 * 1024          # 10 MB
MIN_SIDE = 32                              # px
MAX_SIDE = 8000                            # px (guards against decompression bombs)
MODEL_MAX_SIDE = 1024                      # larger images are downscaled first
UPLOAD_TTL_SECONDS = 15 * 60               # abandoned uploads are deleted after this

# Pillow already warns on huge images; make it a hard error instead.
Image.MAX_IMAGE_PIXELS = MAX_SIDE * MAX_SIDE


class ImageValidationError(ValueError):
    """Raised for any problem with a user supplied image (maps to HTTP 400/413/415)."""

    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


@dataclass
class ImageInfo:
    original_name: str
    format: str
    width: int
    height: int
    size_bytes: int
    mode: str
    brightness: float      # 0-255 mean gray level (OpenCV)
    sharpness: float       # variance of Laplacian (OpenCV); higher = sharper

    def to_dict(self) -> dict:
        return {
            "filename": self.original_name,
            "format": self.format,
            "width": self.width,
            "height": self.height,
            "size_bytes": self.size_bytes,
            "size_readable": human_size(self.size_bytes),
            "mode": self.mode,
            "brightness": round(self.brightness, 1),
            "sharpness": round(self.sharpness, 1),
        }


def human_size(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n} B"


# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #
def validate_upload(file_storage) -> Tuple[bytes, str]:
    """Validate a werkzeug FileStorage. Returns (raw_bytes, safe_original_name)."""
    if file_storage is None or not getattr(file_storage, "filename", ""):
        raise ImageValidationError("No image was uploaded. Please choose a JPG or PNG file.")

    safe_name = secure_filename(file_storage.filename) or "image"
    ext = safe_name.rsplit(".", 1)[-1].lower() if "." in safe_name else ""
    if ext not in ALLOWED_EXTENSIONS:
        raise ImageValidationError(
            f"Unsupported file type '.{ext or '?'}'. Only JPG, JPEG and PNG are allowed.", 415)

    # Read at most MAX+1 bytes so an oversized upload never fills memory.
    raw = file_storage.stream.read(MAX_FILE_BYTES + 1)
    if len(raw) == 0:
        raise ImageValidationError("The uploaded file is empty.")
    if len(raw) > MAX_FILE_BYTES:
        raise ImageValidationError(
            f"File is too large. Maximum size is {MAX_FILE_BYTES // (1024 * 1024)} MB.", 413)

    # Check the real content, not just the extension.
    try:
        with Image.open(io.BytesIO(raw)) as im:
            fmt = (im.format or "").upper()
            im.verify()
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, SyntaxError):
        raise ImageValidationError(
            "This file is not a valid image or is corrupted.", 415)
    if fmt not in ALLOWED_FORMATS:
        raise ImageValidationError(
            f"File content is {fmt or 'unknown'}, not JPEG/PNG. Please upload a real JPG or PNG.", 415)
    return raw, safe_name


# --------------------------------------------------------------------------- #
# Loading / preprocessing
# --------------------------------------------------------------------------- #
def load_rgb(path_or_bytes) -> Image.Image:
    """Decode, apply EXIF orientation, convert to RGB (handles PNG alpha on white)."""
    src = io.BytesIO(path_or_bytes) if isinstance(path_or_bytes, (bytes, bytearray)) else path_or_bytes
    with Image.open(src) as im:
        im = ImageOps.exif_transpose(im)
        if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
            rgba = im.convert("RGBA")
            background = Image.new("RGB", rgba.size, (255, 255, 255))
            background.paste(rgba, mask=rgba.split()[-1])
            im = background
        else:
            im = im.convert("RGB")
        im.load()
        w, h = im.size
        if w < MIN_SIDE or h < MIN_SIDE:
            raise ImageValidationError(f"Image is too small ({w}x{h}). Minimum is {MIN_SIDE}px per side.")
        if max(w, h) > MAX_SIDE:
            raise ImageValidationError(f"Image is too large ({w}x{h}). Maximum is {MAX_SIDE}px per side.")
        return im.copy()


def preprocess_for_model(image: Image.Image) -> Image.Image:
    """Downscale very large images (the BLIP processor resizes to 384x384 anyway)."""
    w, h = image.size
    longest = max(w, h)
    if longest > MODEL_MAX_SIDE:
        scale = MODEL_MAX_SIDE / longest
        image = image.resize((round(w * scale), round(h * scale)), Image.LANCZOS)
    return image


# --------------------------------------------------------------------------- #
# OpenCV helpers
# --------------------------------------------------------------------------- #
def _pil_to_bgr(image: Image.Image) -> np.ndarray:
    return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)


def analyse(image: Image.Image, original_name: str, fmt: str, size_bytes: int) -> ImageInfo:
    bgr = _pil_to_bgr(image)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return ImageInfo(
        original_name=original_name,
        format=fmt,
        width=image.width,
        height=image.height,
        size_bytes=size_bytes,
        mode=image.mode,
        brightness=float(gray.mean()),
        sharpness=float(cv2.Laplacian(gray, cv2.CV_64F).var()),
    )


def make_thumbnail_data_url(image: Image.Image, max_side: int = 320, quality: int = 80) -> str:
    """Small JPEG data-URL used by the history page (so full uploads need not be kept)."""
    bgr = _pil_to_bgr(image)
    h, w = bgr.shape[:2]
    scale = max_side / max(h, w)
    if scale < 1:
        bgr = cv2.resize(bgr, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise ImageValidationError("Could not create a thumbnail for this image.")
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


# --------------------------------------------------------------------------- #
# Temporary storage
# --------------------------------------------------------------------------- #
def save_temp(raw: bytes, upload_dir: Path, ext: str) -> str:
    """Store validated bytes under a random id (client-supplied names are never used on disk)."""
    upload_dir.mkdir(parents=True, exist_ok=True)
    upload_id = uuid.uuid4().hex
    (upload_dir / f"{upload_id}.{ext}").write_bytes(raw)
    return upload_id


def find_temp(upload_id: str, upload_dir: Path) -> Path | None:
    if not upload_id or not upload_id.isalnum() or len(upload_id) != 32:
        return None                                   # blocks path traversal
    for ext in ALLOWED_EXTENSIONS:
        p = upload_dir / f"{upload_id}.{ext}"
        if p.is_file():
            return p
    return None


def delete_temp(upload_id: str, upload_dir: Path) -> bool:
    p = find_temp(upload_id, upload_dir)
    if p:
        try:
            p.unlink()
            return True
        except OSError:
            return False
    return False


def cleanup_expired(upload_dir: Path, ttl: int = UPLOAD_TTL_SECONDS) -> int:
    """Delete temp files older than ``ttl`` seconds. Returns how many were removed."""
    if not upload_dir.is_dir():
        return 0
    now, removed = time.time(), 0
    for p in upload_dir.iterdir():
        if p.is_file() and p.suffix.lstrip(".").lower() in ALLOWED_EXTENSIONS:
            try:
                if now - p.stat().st_mtime > ttl:
                    p.unlink()
                    removed += 1
            except OSError:
                pass
    return removed
