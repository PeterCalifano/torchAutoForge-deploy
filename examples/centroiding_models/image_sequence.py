"""Image selection and annotation for Python demo applications."""

from __future__ import annotations

from pathlib import Path

import autoforge_deploy as ptaf
import numpy as np
from PIL import Image


def select_frames(path: Path) -> list[Path]:
    """Select images directly or from a dataset root's ``images/`` directory.

    Args:
        path: Image or directory supplied by the caller.

    Returns:
        Naturally ordered paths, with no retained image data.

    Raises:
        FileNotFoundError: If the input is absent.
        ValueError: If a directory contains no supported images.
        OSError: If filesystem inspection fails.
        RuntimeError: If the native selector cannot read the directory.
    """
    if not path.is_file() and not path.is_dir():
        raise FileNotFoundError(f"Missing input: {path}")
    try:
        frames = ptaf.CSelectedFramePaths(str(path))
    except ValueError:
        nested = path / "images"
        if not nested.is_dir():
            raise
        frames = ptaf.CSelectedFramePaths(str(nested))
    return [Path(frames.get(index)) for index in range(frames.size())]


def convert_to_grayscale(image: Image.Image) -> tuple[Image.Image, int]:
    """Convert an open image to the grayscale samples used for inference.

    Integer images keep their 16-bit depth as float samples. Other modes use
    Pillow's L conversion, which applies palette colors and ignores alpha.

    Args:
        image: Pillow image open for decoding.

    Returns:
        Grayscale image and its full-intensity sample value: an L image with
        255, or an F image with 65535.

    Raises:
        ValueError: If the image holds floating-point samples or integer
            samples outside the unsigned 16-bit range.
    """
    if image.mode == "F":
        raise ValueError("Floating-point images have no defined sample range. Use uint8 or uint16")
    if image.mode.startswith("I"):
        samples = np.asarray(image)
        if samples.size and (samples.min() < 0 or samples.max() > 65535):
            raise ValueError("Integer grayscale images must hold unsigned 16-bit samples")
        return Image.fromarray(samples.astype(np.float32)), 65535
    return image.convert("L"), 255


def save_overlay(source: Path, destination: Path, x: float, y: float) -> None:
    """Save an overlay with naturally clipped contrasting crosshair strokes.

    Args:
        source: Original image; source bytes remain unchanged.
        destination: Reserved PNG path.
        x: Finite zero-origin horizontal coordinate, without clamping.
        y: Finite zero-origin vertical coordinate, without clamping.

    Raises:
        ValueError: If image samples cannot be preserved in the supported PNG modes.
        OSError: If image decoding or writing fails.
    """
    with Image.open(source) as image:
        # Preserve high-bit-depth grayscale samples and RGB/RGBA appearance.
        if image.mode in ("I", "I;16", "I;16B"):
            values = np.asarray(image)
            if np.any(values < 0) or np.any(values > 65535):
                raise ValueError("PNG overlays require unsigned 8-bit or 16-bit image samples")
            pixels = values.astype(np.uint16, copy=True)
            white = 65535
        elif image.mode == "F":
            raise ValueError("PNG overlays require unsigned 8-bit or 16-bit image samples")
        else:
            pixels = np.array(
                image.convert(
                    "RGBA" if "A" in image.getbands() or "transparency" in image.info else "RGB"
                )
            )
            white = 255
    height, width = pixels.shape[:2]
    if -10 <= x < width + 10 and -10 <= y < height + 10:
        x, y = int(np.floor(x + 0.5)), int(np.floor(y + 0.5))
        for value, radius, half_width in [(0, 9, 1), (white, 8, 0)]:
            horizontal = pixels[
                max(0, y - half_width) : max(0, min(height, y + half_width + 1)),
                max(0, x - radius) : max(0, min(width, x + radius + 1)),
            ]
            vertical = pixels[
                max(0, y - radius) : max(0, min(height, y + radius + 1)),
                max(0, x - half_width) : max(0, min(width, x + half_width + 1)),
            ]
            horizontal[...] = value
            vertical[...] = value
            if pixels.ndim == 3 and pixels.shape[2] == 4:
                horizontal[..., 3] = 255
                vertical[..., 3] = 255
    Image.fromarray(pixels).save(destination)
