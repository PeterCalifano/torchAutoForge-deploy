"""Image selection and annotation for Python demo applications."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import autoforge_deploy as ptaf
import numpy as np
from PIL import Image


@dataclass(frozen=True)
class FrameLabels:
    """Optional model prior and truth in source-image pixels."""

    prior: tuple[float, float, float] | None
    centre_of_figure_px: tuple[float, float] | None
    centre_of_brightness_px: tuple[float, float] | None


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


def require_labels_directory(labels_path: Path | None) -> Path:
    """Return the directory given with ``--labels``.

    Labels match images by file stem, so a labels folder found by searching could
    belong to another dataset and still give plausible priors. The caller must name
    the directory.

    Args:
        labels_path: Directory given with ``--labels``, or None.

    Returns:
        The labels directory.

    Raises:
        ValueError: If ``--labels`` is missing or is not a directory.
    """
    if labels_path is None:
        raise ValueError("FiLM priors need --labels with one YAML label per image stem")
    if not labels_path.is_dir():
        raise ValueError(f"Expected a YAML labels directory for --labels: {labels_path}")
    return labels_path


def _read_label(directory: Path, frame: Path, require_prior: bool) -> dict[str, object] | None:
    """Read the unique YAML document whose stem matches the selected frame."""
    candidates = (directory / f"{frame.stem}.yaml", directory / f"{frame.stem}.yml")
    matches = [path for path in candidates if path.is_file()]
    if len(matches) > 1:
        raise ValueError(f"Ambiguous YAML labels for {frame.name} in {directory}")
    if not matches:
        if require_prior:
            raise ValueError(f"No YAML label for {frame.name} in {directory}")
        return None
    label = matches[0]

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


def _read_pixel_point(section: dict[str, object], name: str) -> tuple[float, float] | None:
    """Read an optional x/y pair in source-image pixels."""
    point = section.get(name)
    if point is None:
        return None
    if not isinstance(point, list) or len(point) != 2:
        raise ValueError(f"Label {name} must contain two pixel coordinates")
    return _read_finite_number(point[0], name), _read_finite_number(point[1], name)


def _make_film_prior(
    phase_rad: float, sun_rad: float, radius_m: float
) -> tuple[float, float, float]:
    """Return the FiLM prior row with the reference radius normalized."""
    # Both datasets use the FiLM training normalization. It maps log(radius) from
    # [100 m, 1e7 m] to [0, 1], clamps values outside, and raises the result to the
    # power 0.85.
    return phase_rad, sun_rad, ptaf.NormalizeLogFixedBounds(radius_m, 1.0e2, 1.0e7, 0.85)


def read_frame_labels(directory: Path, frame: Path, *, require_prior: bool) -> FrameLabels | None:
    """Read the Zenodo or ABRAM YAML label of one frame.

    Args:
        directory: Directory with one YAML label per image stem.
        frame: Selected image whose stem names the label.
        require_prior: Whether the label must exist and hold the FiLM prior fields.

    Returns:
        The optional centre-of-figure and centre-of-brightness points in source-image
        pixels and, when required, the FiLM prior: phase angle in radians, sun direction
        angle in radians, and the reference radius normalized to [0, 1]. None if the
        frame has no label and the prior is not required.

    Raises:
        ValueError: If the label is missing when required, ambiguous or malformed, or a
            value is not finite.
        RuntimeError: If PyYAML is not installed.
    """
    document = _read_label(directory, frame, require_prior)
    if document is None:
        return None

    prior = None
    if "image_labels" in document:
        geometry = _label_section(document, "image_labels")
        centre_of_figure = _read_pixel_point(geometry, "centre_of_figure_px")
        centre_of_brightness = _read_pixel_point(geometry, "centre_of_brightness_px")
        if require_prior:
            prior = _make_film_prior(
                _read_finite_number(geometry.get("phase_angle_rad"), "phase_angle_rad"),
                _read_finite_number(
                    geometry.get("sun_direction_angle_in_C_rad"), "sun_direction_angle_in_C_rad"
                ),
                _read_finite_number(
                    geometry.get("target_reference_radius_m"), "target_reference_radius_m"
                ),
            )
    else:
        geometry = _label_section(document, "geometric")
        centre_of_figure = _read_pixel_point(geometry, "dCentreOfFigure")
        centre_of_brightness = _read_pixel_point(geometry, "dCentreOfBrightness")
        if require_prior:
            auxiliary = _label_section(document, "auxiliary")
            prior = _make_film_prior(
                math.radians(
                    _read_finite_number(auxiliary.get("dPhaseAngleInDeg"), "dPhaseAngleInDeg")
                ),
                _read_finite_number(
                    auxiliary.get("dLightDirectionRadAngleFromX"), "dLightDirectionRadAngleFromX"
                ),
                _read_finite_number(geometry.get("dObjectReferenceSize"), "dObjectReferenceSize"),
            )
    return FrameLabels(prior, centre_of_figure, centre_of_brightness)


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
