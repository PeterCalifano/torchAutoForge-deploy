"""Application metadata for native centroiding sequence reports."""

from pathlib import Path

import PIL


def metadata(source: Path, count: int, requested_model: Path) -> dict[str, object]:
    """Describe the selected input and preprocessing before model loading.

    Args:
        source: Supplied input location.
        count: Number of selected frames.
        requested_model: Supplied manifest or artifact path.

    Returns:
        Application metadata ready for the native report.
    """
    return {
        "model": None,
        "requested_model_path": str(requested_model),
        "input": {
            "path": str(source),
            "kind": "directory" if source.is_dir() else "image",
            "ordering": "natural_filename",
            "selected_frame_count": count,
        },
        "preprocessing": {
            "library": f"Pillow {PIL.__version__}",
            "grayscale": "L uint8 or unsigned 16-bit grayscale resized in float",
            "resize": "bilinear",
            "scale": 1.0 / 255.0,
            "uint16_scale": 1.0 / 65535.0,
        },
    }
