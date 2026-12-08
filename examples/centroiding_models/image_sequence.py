"""Image selection and annotation for Python demo applications."""

from __future__ import annotations

import math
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


def labels_directory(frame: Path, explicit: Path | None) -> Path:
    """Return the directory with one YAML label per image stem.

    Args:
        frame: First selected image.
        explicit: Directory given with ``--labels``, or None to search the dataset.

    Returns:
        The explicit directory, or ``labels/`` in the dataset root.

    Raises:
        ValueError: If the explicit path is not a directory or the dataset has no labels.
    """
    if explicit is not None:
        if not explicit.is_dir():
            raise ValueError(f"Expected a YAML labels directory: {explicit}")
        return explicit

    # The dataset root is the parent of an images/ directory, else the directory of the
    # images. Searching no higher keeps labels of a neighboring dataset out.
    image_directory = frame.parent
    is_images_folder = image_directory.name == "images"
    dataset_root = image_directory.parent if is_images_folder else image_directory
    labels = dataset_root / "labels"
    if not labels.is_dir():
        raise ValueError(f"No labels directory for {frame}. Supply one with --labels")
    return labels


def _read_label(directory: Path, frame: Path) -> dict[str, object]:
    """Read the YAML document whose stem matches the selected frame."""
    label = directory / f"{frame.stem}.yaml"
    if not label.is_file():
        label = label.with_suffix(".yml")
    if not label.is_file():
        raise ValueError(f"No YAML label for {frame.name} in {directory}")

    # Import PyYAML here so that Plain models run without it.
    try:
        import yaml
    except ImportError as error:
        raise RuntimeError("Install PyYAML to read centroiding labels") from error

    try:
        document = yaml.safe_load(label.read_text(encoding="utf-8"))
    except yaml.YAMLError as error:
        raise ValueError(f"Could not parse YAML label {label}: {error}") from error
    if not isinstance(document, dict):
        raise ValueError(f"Expected a mapping in YAML label {label}")
    return document


def _label_section(document: dict[str, object], name: str) -> dict[str, object]:
    """Read a named mapping from the dataset schema."""
    section = document.get(name)
    if not isinstance(section, dict):
        raise ValueError(f"Expected a {name} mapping")
    return section


def _read_finite_number(value: object, field: str) -> float:
    """Read a finite numeric YAML scalar."""
    # YAML true and false load as bool, which Python also accepts as int.
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"Label {field} must be a finite number")
    return float(value)


def load_prior_data(directory: Path, frame: Path) -> tuple[float, float, float]:
    """Read the FiLM prior of one frame from its Zenodo YAML label.

    Args:
        directory: Directory with one YAML label per image stem.
        frame: Selected image whose stem names the label.

    Returns:
        Phase angle in radians, sun direction angle in radians, and the
        reference radius normalized to [0, 1].

    Raises:
        ValueError: If the label is missing or malformed, or a value is not finite.
        RuntimeError: If PyYAML is not installed.
    """
    labels = _label_section(_read_label(directory, frame), "image_labels")
    phase = _read_finite_number(labels.get("phase_angle_rad"), "phase_angle_rad")
    sun = _read_finite_number(
        labels.get("sun_direction_angle_in_C_rad"), "sun_direction_angle_in_C_rad"
    )
    radius = _read_finite_number(
        labels.get("target_reference_radius_m"), "target_reference_radius_m"
    )
    # FiLM training maps log(radius) from [100 m, 1e7 m] to [0, 1], clamps values outside,
    # and raises the result to the power 0.85.
    size = ptaf.NormalizeLogFixedBounds(radius, 1.0e2, 1.0e7, 0.85)
    return phase, sun, size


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
