"""Observable sequence and publication checks; run with the generated Python wrapper."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import image_sequence as images
import run_centroiding as demo


def test_selection(tmp_path: Path) -> None:
    """Order filenames naturally and exclude nested outputs from the fixed selection."""
    source = tmp_path / "images"
    source.mkdir()
    for name in ["frame10.PNG", "frame2.png", "frame02.png"]:
        Image.new("L", (8, 6)).save(source / name)
    (source / "nested").mkdir()
    Image.new("L", (8, 6)).save(source / "nested" / "frame1.png")
    assert [p.name for p in images.select_frames(tmp_path)] == [
        "frame02.png",
        "frame2.png",
        "frame10.PNG",
    ]
    direct = tmp_path / "direct.JPG"
    direct.touch()
    assert images.select_frames(tmp_path) == images.select_frames(direct) == [direct]
    with pytest.raises(FileNotFoundError, match="Missing input:"):
        images.select_frames(source / "absent")


def test_frame_paths_reject_past_end(tmp_path: Path) -> None:
    """Reject the first index outside a single-file selection."""
    first = tmp_path / "frame2.png"
    first.touch()
    paths = demo.ptaf.CSelectedFramePaths(str(first))
    with pytest.raises(ValueError, match="Selected frame index is out of range"):
        paths.get(1)


def test_overlay_preserves_surrounding_pixels(tmp_path: Path) -> None:
    """Drawing retains dimensions and original 16-bit pixels outside the crosshair."""
    pixels = np.full((64, 64), 12345, dtype=np.uint16)
    source, destination = tmp_path / "source.png", tmp_path / "overlay.png"
    Image.fromarray(pixels).save(source)
    images.save_overlay(source, destination, 32.0, 32.0)
    with Image.open(destination) as image:
        actual = np.asarray(image)
    assert actual.shape == pixels.shape
    assert np.array_equal(actual[:20], pixels[:20])
    assert actual[32, 32] == 65535


@pytest.fixture
def image_model() -> SimpleNamespace:
    """Supply the explicitly nonsquare metadata used by the sample checks."""
    info = SimpleNamespace(
        name="image", dtype=demo.ptaf.ETensorElementType.float32, shape=[1, 1, 2, 3]
    )
    return SimpleNamespace(GetInputDescriptor=lambda _: info)


@pytest.mark.parametrize(
    ("samples", "expected"),
    [
        (
            np.array([[0, 128, 255], [153, 204, 51]], dtype=np.uint8),
            [0.0, 0.5019608, 1.0, 0.6, 0.8, 0.2],
        ),
        (np.array([[0, 32768, 65535]], dtype=">u2"), [0.0, 0.50000763, 1.0] * 2),
        (np.array([[0, 65535]], dtype=np.uint16), [0.0, 0.5, 1.0] * 2),
    ],
)
def test_prepare_image_samples(
    tmp_path: Path, image_model: SimpleNamespace, samples: np.ndarray, expected: list[float]
) -> None:
    """Check byte ordering, full-depth samples and the float interpolation midpoint."""
    source = tmp_path / "samples.tiff"
    Image.fromarray(samples).save(source)
    tensor, _ = demo.prepare_image(image_model, source)
    assert demo.ptaf.GetTensorShapeInt64Vector(tensor).tolist() == [1, 1, 2, 3]
    values = demo.ptaf.GetTensorValuesFloat32Vector(tensor).tolist()
    assert values == pytest.approx(expected, abs=1e-6)


def test_prepare_image_rejects_float_range(tmp_path: Path, image_model: SimpleNamespace) -> None:
    """Reject a floating-point image with no declared intensity range."""
    source = tmp_path / "float.tiff"
    Image.fromarray(np.array([[0.5]], dtype=np.float32)).save(source)
    with pytest.raises(ValueError, match="Floating-point images have no defined sample range"):
        demo.prepare_image(image_model, source)


@pytest.mark.parametrize(
    ("use_manifest", "target", "device"),
    [(True, "manifest", None), (True, "manifest", 1), (True, "cpu", None), (False, "cpu", 1)],
)
def test_runtime_selection(
    tmp_path: Path, use_manifest: bool, target: str, device: int | None
) -> None:
    """Merge CLI overrides into the loaded model's runtime policy."""
    model_path = (
        Path(__file__).resolve().parents[3] / "tests/matlab/testSamples/tracedSampleModel.onnx"
    )
    if use_manifest:
        manifest = tmp_path / "model.ptafmodel"
        manifest.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "artifact_path": str(model_path),
                    "task": "centroiding",
                    "execution_target_priority": ["cpu", "cuda"],
                    "device_id": 7,
                    "intra_op_num_threads": 2,
                    "inter_op_num_threads": 3,
                    "allow_fallback": True,
                    "log_id": "centroiding_manifest_policy",
                    "max_allocation_bytes": 1048576,
                }
            )
        )
        model_path = manifest

    arguments = [str(model_path), "unused.png", "--target", target]
    if device is not None:
        arguments += ["--device", str(device)]

    contract = demo.load_model(demo.parse_arguments(arguments)).GetContract()
    runtime = contract.runtime
    assert runtime.GetDeviceId() == (device if device is not None else 7)
    assert runtime.GetAllowFallback() is (target == "manifest")
    serialized = json.loads(demo.ptaf.SerializeModelContractJson(contract))
    expected_priority = ["cpu", "cuda"] if target == "manifest" else ["cpu"]
    assert serialized["runtime"]["execution_target_priority"] == expected_priority
    if use_manifest:
        assert runtime.GetIntraOpNumThreads() == 2
        assert runtime.GetInterOpNumThreads() == 3
        assert runtime.GetLogId() == "centroiding_manifest_policy"
        assert runtime.GetMaxAllocationBytes() == 1048576


def test_raw_engine_dispatch(tmp_path: Path) -> None:
    """Load a target-built engine and check its backend and fallback policy."""
    engine_path = tmp_path / "model.engine"
    engine_path.write_bytes(Path(os.environ["PTAFDEPLOY_TENSORRT_TEST_ENGINE"]).read_bytes())
    options = demo.parse_arguments([str(engine_path), "unused", "--target=tensorrt", "--device=0"])
    model = demo.load_model(options)
    contract = json.loads(demo.ptaf.SerializeModelContractJson(model.GetContract()))
    assert contract["backend_detail"].startswith("backend=tensorrt_engine;")
    assert contract["runtime"]["allow_fallback"] is False


@pytest.mark.skipif(not hasattr(demo.ptaf, "CJsonReport"), reason="requires CJsonReport")
class TestNativeReport:
    """Exercise the optional native sequence report."""

    @pytest.mark.parametrize("fail", [False, True])
    def test_native_report_sequence(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fail: bool
    ) -> None:
        """Publish a complete run or the exact prefix preceding an invalid image."""
        monkeypatch.chdir(tmp_path)
        source, output = Path("input"), Path("new/run")
        source.mkdir()
        Image.fromarray(np.full((6, 8), 32768, dtype=np.uint16)).save(source / "frame1.png")
        if fail:
            (source / "frame2.png").write_bytes(b"not an image")
            output.mkdir(parents=True)

        fixtures = Path(__file__).resolve().parents[3] / "tests/inference/model_configs"
        model = fixtures / "cpu_tree_centroid.ptafmodel"
        status = demo.main([str(model), str(source), "--output", str(output), "--overlays"])
        assert status == (1 if fail else 0)

        report = json.loads((output / "predictions.json").read_text())
        model = report["model"]
        assert model["task"] == "centroiding"

        assert len(report["frames"]) == 1
        frame = report["frames"][0]
        assert (frame["index"], frame["source"]) == (0, "frame1.png")
        assert frame["centroid"]["image_pixels"] == {"x": 2.0, "y": 4.5}
        assert frame["overlay"] == "overlays/000000_frame1.png"
        assert (output / frame["overlay"]).is_file()
        if fail:
            assert report["status"] == "incomplete"
            error = report["error"]
            assert (error["stage"], error["frame_index"], error["source"]) == (
                "preprocessing",
                1,
                "frame2.png",
            )
        else:
            assert report["status"] == "complete"
            assert "error" not in report
