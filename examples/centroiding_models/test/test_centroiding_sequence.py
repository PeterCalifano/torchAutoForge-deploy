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
import inference_output as reports
import run_centroiding as demo
from centroiding_metadata import metadata


def test_selection_and_collision(tmp_path: Path) -> None:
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
    output = source / "results"
    reports.prepare_output(output, source)
    (output / "existing.txt").write_text("keep")
    with pytest.raises(ValueError):
        reports.prepare_output(output, source)
    with pytest.raises(ValueError):
        reports.prepare_output(source, source)


def test_frame_paths_reject_past_end(tmp_path: Path) -> None:
    """Reject the first index outside a single-file selection."""
    first = tmp_path / "frame2.png"
    first.touch()
    paths = demo.ptaf.CSelectedFramePaths(str(first))
    with pytest.raises(ValueError, match="Selected frame index is out of range"):
        paths.get(1)


def test_partial_report(tmp_path: Path) -> None:
    """A failed run keeps completed records and an explicit incomplete status."""
    report = reports.Report(tmp_path, metadata(tmp_path, 2))
    report.append({"index": 0, "source": "frame1.png"})
    with (tmp_path / "frames.jsonl").open("a") as spool:
        spool.write("{uncommitted partial write")
    report.publish(False, {"stage": "decode", "frame_index": 1, "message": "unreadable"})
    report.close(False)
    data = json.loads((tmp_path / "predictions.json").read_text())
    assert data["status"] == "incomplete"
    assert data["frames"] == [{"index": 0, "source": "frame1.png"}]
    assert data["error"]["frame_index"] == 1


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


def test_single_load_and_partial_decode_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Load once and retain the first frame when the next selected image cannot decode."""
    source, output = tmp_path / "input", tmp_path / "output"
    source.mkdir()
    Image.new("L", (8, 6)).save(source / "frame1.png")
    (source / "frame2.png").write_bytes(b"not an image")
    loads: list[bool] = []

    class FakeModel:
        """Expose only the facade calls needed by the sequence loop."""

        def infer(self, _inputs: demo.ptaf.CTensorTuple) -> demo.ptaf.CTensorTuple:
            outputs = demo.ptaf.CTensorTuple()
            outputs.append(demo.ptaf.SFloatTensor("prediction", [1, 2], [0.5, 0.5]))
            return outputs

        InferTensors = infer

    def load_model(options: demo.DemoOptions) -> FakeModel:
        loads.append(True)
        return FakeModel()

    def prepare(model: FakeModel, path: Path) -> tuple[demo.ptaf.STensorBuffer, tuple[int, int]]:
        with Image.open(path) as image:
            size = image.size
        values = np.zeros(48, dtype=np.float32)
        return demo.ptaf.MakeTensorFromFloat32Vector("image", values, [1, 1, 6, 8]), size

    monkeypatch.setattr(demo, "load_model", load_model)
    monkeypatch.setattr(demo, "prepare_image", prepare)
    monkeypatch.setattr(demo, "print_result", lambda *args: None)
    original_metadata = metadata
    monkeypatch.setattr(
        demo,
        "metadata",
        lambda path, count, model=None, requested_model=None: original_metadata(path, count),
    )
    with pytest.raises(OSError):
        demo.run_demo(demo.DemoOptions(tmp_path / "model.onnx", source, "manifest", 0, output))
    assert len(loads) == 1
    data = json.loads((output / "predictions.json").read_text())
    assert data["status"] == "incomplete"
    assert len(data["frames"]) == 1
    assert data["frames"][0]["centroid"]["image_pixels"] == {"x": 4.0, "y": 3.0}


def test_cpu_typed_image_run(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Run the typed image path with the tracked CPU centroid fixture."""
    source = tmp_path / "frame.png"
    Image.new("L", (8, 6), color=51).save(source)
    fixtures = Path(__file__).resolve().parents[3] / "tests/inference/model_configs"
    model_path = fixtures / "cpu_tree_centroid.ptafmodel"
    assert demo.main([str(model_path), str(source), "--target=cpu", "--device=0"]) == 0
    stdout = capsys.readouterr().out
    assert ";applied_ort_providers=cpu;" in stdout
    assert "input_shape=[1, 1, 2, 2]" in stdout
    assert "centroid.original_x_px=2\ncentroid.original_y_px=4.5\n" in stdout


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
