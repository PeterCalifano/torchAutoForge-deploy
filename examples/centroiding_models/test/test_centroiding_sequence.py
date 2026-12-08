"""Observable sequence and publication checks; run with the generated Python wrapper."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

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
def test_prepare_image_samples(tmp_path: Path, samples: np.ndarray, expected: list[float]) -> None:
    """Check byte ordering, full-depth samples and the float interpolation midpoint."""
    source = tmp_path / "samples.tiff"
    Image.fromarray(samples).save(source)
    tensor, _ = demo.prepare_image("image", (3, 2), source)
    assert demo.ptaf.GetTensorShapeInt64Vector(tensor).tolist() == [1, 1, 2, 3]
    values = demo.ptaf.GetTensorValuesFloat32Vector(tensor).tolist()
    assert values == pytest.approx(expected, abs=1e-6)


def test_prepare_image_rejects_float_range(tmp_path: Path) -> None:
    """Reject a floating-point image with no declared intensity range."""
    source = tmp_path / "float.tiff"
    Image.fromarray(np.array([[0.5]], dtype=np.float32)).save(source)
    with pytest.raises(ValueError, match="Floating-point images have no defined sample range"):
        demo.prepare_image("image", (3, 2), source)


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


def _write_zenodo_label(path: Path, phase_rad: float, sun_rad: float, radius_m: float) -> None:
    """Write a Zenodo YAML label with the three FiLM prior fields."""
    path.write_text(
        "image_labels:\n"
        f"  phase_angle_rad: {phase_rad}\n"
        f"  sun_direction_angle_in_C_rad: {sun_rad}\n"
        f"  target_reference_radius_m: {radius_m}\n",
        encoding="utf-8",
    )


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
            # Reuse an existing empty directory here; the passing run creates a new one.
            output.mkdir(parents=True)

        fixtures = Path(__file__).resolve().parents[3] / "tests/inference/model_configs"
        model = fixtures / "cpu_tree_centroid.ptafmodel"
        status = demo.main([str(model), str(source), "--output", str(output), "--overlays"])
        assert status == (1 if fail else 0)

        report = json.loads((output / "predictions.json").read_text())
        assert report["model"]["task"] == "centroiding"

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

    @pytest.mark.parametrize("labels_mode", ["sibling", "explicit", "missing"])
    def test_native_report_film_sequence(self, tmp_path: Path, labels_mode: str) -> None:
        """Check named FiLM results and per-stem priors with a real CPU model."""
        pytest.importorskip("yaml")
        dataset = tmp_path / "dataset"
        source = dataset / "images"
        source.mkdir(parents=True)
        labels = tmp_path / "explicit" if labels_mode == "explicit" else dataset / "labels"
        labels.mkdir()
        Image.new("L", (8, 6), color=153).save(source / "frame10.png")
        Image.new("L", (8, 6), color=51).save(source / "frame2.png")
        _write_zenodo_label(labels / "frame2.yaml", 0.375, 0.125, 31622.776601683792)
        if labels_mode != "missing":
            _write_zenodo_label(labels / "frame10.yml", 0.625, -0.25, 1.0e7)

        fixture = Path(__file__).resolve().parents[3] / "tests/inference/model_configs"
        model = fixture / "centroiding_film_prior.ptafmodel"
        output = tmp_path / "result"
        arguments = [str(model), str(dataset), "--output", str(output)]
        if labels_mode == "explicit":
            arguments += ["--labels", str(labels)]
        assert demo.main(arguments) == (1 if labels_mode == "missing" else 0)

        report = json.loads((output / "predictions.json").read_text())
        first = report["frames"][0]
        assert first["source"] == "frame2.png"
        # The reference radius is halfway between the log bounds, giving 2 ** -0.85.
        # The fixture returns prediction = [mean image value, normalized radius] and
        # centre_of_brightness = [phase, sun direction]; the mean of 51 / 255 is 0.2.
        assert first["prior_vector"] == pytest.approx([0.375, 0.125, 0.554784736])
        assert first["raw_output"]["name"] == "prediction"
        assert first["raw_output"]["values"] == pytest.approx([0.2, 0.554784736])
        assert first["raw_centre_of_brightness"]["values"] == [0.375, 0.125]
        assert first["centre_of_brightness"]["image_pixels"] == {"x": 3.0, "y": 0.75}
        if labels_mode == "missing":
            assert len(report["frames"]) == 1
            assert report["error"]["source"] == "frame10.png"
            assert "No YAML label for frame10.png" in report["error"]["message"]
        else:
            second = report["frames"][1]
            assert second["source"] == "frame10.png"
            assert second["prior_vector"] == [0.625, -0.25, 1.0]
            assert second["raw_output"]["values"] == pytest.approx([0.6, 1.0])

    @pytest.mark.parametrize("image_folder", ["images", "."])
    def test_native_report_film_ignores_labels_above_dataset(
        self, tmp_path: Path, image_folder: str
    ) -> None:
        """Refuse priors from a labels directory beside the selected dataset."""
        datasets = tmp_path / "datasets"
        dataset = datasets / "setA"
        image_dir = dataset / image_folder
        image_dir.mkdir(parents=True)
        Image.new("L", (8, 6), color=51).save(image_dir / "000001.png")
        labels = datasets / "labels"
        labels.mkdir()
        _write_zenodo_label(labels / "000001.yaml", 0.375, 0.125, 31622.776601683792)

        fixture = Path(__file__).resolve().parents[3] / "tests/inference/model_configs"
        model = fixture / "centroiding_film_prior.ptafmodel"
        output = tmp_path / "report"
        assert demo.main([str(model), str(dataset), "--output", str(output)]) == 1
        report = json.loads((output / "predictions.json").read_text(encoding="utf-8"))
        assert report["frames"] == []
        assert "No labels directory" in report["error"]["message"]
