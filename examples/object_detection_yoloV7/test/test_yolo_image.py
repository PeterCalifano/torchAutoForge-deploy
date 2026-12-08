"""Check the RGB tensor passed by the Python YOLO example."""

from pathlib import Path
from unittest.mock import Mock

import autoforge_deploy as ptaf
import numpy as np
import pytest
from PIL import Image


def test_yolo_passes_planar_rgb_to_inference(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Send a typed, scaled RGB input and decode one detection row."""
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    import run_object_detection as demo

    source = tmp_path / "rgb.png"
    pixels = np.array([[[0, 51, 102], [255, 153, 204]]], dtype=np.uint8)
    Image.fromarray(pixels).save(source)
    manifest = tmp_path / "model.ptafmodel"
    manifest.touch()

    descriptor = ptaf.STensorDescriptor()
    descriptor.name = "images"
    descriptor.shape = [1, 3, 1, 2]
    descriptor.dtype = ptaf.ETensorElementType.float32
    row = ptaf.SFloatTensor("predictions", [1, 1, 6], [1.0, 0.5, 2.0, 1.0, 0.5, 0.75])
    outputs = ptaf.CTensorTuple()
    outputs.append(row)
    model = Mock(spec=ptaf.CModelFacade)
    model.GetInputDescriptor.return_value = descriptor
    model.InferTensors.return_value = outputs
    monkeypatch.setattr(demo, "load_model", lambda _options: model)

    options = demo.DemoOptions(manifest, source, "cpu", 0, 0.25, 1)
    demo.run_demo(options)

    model.InferTensors.assert_called_once()
    tensor = model.InferTensors.call_args.args[0].get(0)
    assert ptaf.GetTensorName(tensor) == "images"
    assert ptaf.GetTensorShapeInt64Vector(tensor).tolist() == [1, 3, 1, 2]
    values = ptaf.GetTensorValuesFloat32Vector(tensor).tolist()
    assert values == pytest.approx([0.0, 1.0, 0.2, 0.6, 0.4, 0.8], abs=1e-6)
    assert "detection[0]=class=0,score=0.375000," in capsys.readouterr().out
