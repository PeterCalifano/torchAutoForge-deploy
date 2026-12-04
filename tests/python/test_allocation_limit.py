"""Exercise the allocation limit for one native buffer request through the public wrapper.

Fixtures contain only an Identity node and at most five float values. Tests never rely on
physical-memory exhaustion or on a replacement allocator.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

np = pytest.importorskip("numpy")
ptaf = pytest.importorskip("autoforge_deploy")
if not ptaf.HAS_WRAPPER:
    pytest.skip(str(ptaf.WRAPPER_IMPORT_ERROR), allow_module_level=True)

requires_ort = pytest.mark.skipif(
    not ptaf.IsOrtExecutionTargetAvailable(ptaf.EExecutionTarget.cpu),
    reason="ONNX Runtime CPU backend is not built",
)


def write_identity(path: Path) -> None:
    """Write a tiny Identity model with a dynamic length, whose result is its input."""
    onnx = pytest.importorskip("onnx")
    graph = onnx.helper.make_graph(
        [onnx.helper.make_node("Identity", ["values"], ["result"])],
        "allocation_limit_identity",
        [onnx.helper.make_tensor_value_info("values", onnx.TensorProto.FLOAT, ["count"])],
        [onnx.helper.make_tensor_value_info("result", onnx.TensorProto.FLOAT, ["count"])],
    )
    model = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, path)


def make_runtime(limit: int) -> Any:
    """Set every runtime choice the tests rely on explicitly."""
    runtime = ptaf.SRuntimeConfig()
    runtime.SetBackend(ptaf.EInferenceBackend.onnxruntime)
    runtime.SetArtifact(ptaf.EModelArtifact.onnx)
    runtime.UseCpuOnly()
    runtime.SetAllowFallback(True)
    runtime.SetThreadCounts(1, 1)
    runtime.SetMaxAllocationBytes(limit)
    return runtime


def infer_values(manager: Any, values: list[float]) -> list[float]:
    """Run one float32 input through the public facade and read its result."""
    inputs = ptaf.CTensorTuple()
    inputs.append(
        ptaf.MakeTensorFromFloat32Vector(
            "values", np.array(values, dtype=np.float32), [len(values)]
        )
    )
    outputs = manager.InferTensors(inputs)
    return list(np.asarray(ptaf.GetTensorValuesFloat32Vector(outputs.getByName("result"))).ravel())


def write_manifest(path: Path, limit: object) -> None:
    """Write a manifest whose artifact is never loaded."""
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "artifact_path": "absent.onnx",
                "task": "raw_tensor",
                "max_allocation_bytes": limit,
            }
        )
    )


@pytest.mark.parametrize("limit", [0, 256, 2**64 - 1])
def test_allocation_limit_round_trips_through_the_wrapper(limit: int) -> None:
    """Catch a missing setter or a narrowed integer type in the wrapper."""
    assert make_runtime(limit).GetMaxAllocationBytes() == limit


@pytest.mark.parametrize("limit", [0, 256, 2**64 - 1])
def test_manifest_preserves_allocation_limit(limit: int, tmp_path: Path) -> None:
    """Read the unsigned byte limit from a manifest without loading an artifact."""
    path = tmp_path / "model.ptafmodel"
    write_manifest(path, limit)
    assert ptaf.ReadPtafModelRuntimeConfig(str(path)).GetMaxAllocationBytes() == limit


@pytest.mark.parametrize("value", [True, False, -1, 1.5, None, "256", 2**64])
def test_manifest_rejects_non_uint64_limits(value: object, tmp_path: Path) -> None:
    """Reject ambiguous or overflowing limits before loading a model."""
    path = tmp_path / "model.ptafmodel"
    write_manifest(path, value)
    with pytest.raises((ValueError, RuntimeError)):
        ptaf.ReadPtafModelRuntimeConfig(str(path))


@requires_ort
def test_refused_output_logs_and_leaves_the_session_usable(
    tmp_path: Path, capfd: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Log the 20-byte refusal under a 16-byte limit and keep using the session."""
    monkeypatch.setenv("PTAFDEPLOY_LOG_LEVEL", "error")
    model = tmp_path / "dynamic.onnx"
    write_identity(model)
    manager = ptaf.CInferenceManager()
    manager.LoadModelWithRuntimeConfig(str(model), make_runtime(16))
    capfd.readouterr()
    assert infer_values(manager, [4.0, -2.0]) == [4.0, -2.0]
    assert capfd.readouterr().err == ""
    refusal = (
        "Native allocation refused for ONNX Runtime output copy: "
        "requested_bytes=20, max_allocation_bytes=16"
    )
    with pytest.raises(RuntimeError, match=refusal):
        infer_values(manager, [1.0, 2.0, 3.0, 4.0, 5.0])
    assert f"[inference_common][ERROR] {refusal}" in capfd.readouterr().err.splitlines()
    assert infer_values(manager, []) == []
    assert infer_values(manager, [-3.0]) == [-3.0]
    assert capfd.readouterr().err == ""


@requires_ort
def test_failed_reload_keeps_the_previous_model_and_limit(tmp_path: Path) -> None:
    """An invalid replacement artifact leaves the previous model and its 16-byte limit."""
    dynamic = tmp_path / "dynamic.onnx"
    invalid = tmp_path / "invalid.onnx"
    write_identity(dynamic)
    invalid.write_bytes(b"not an ONNX protobuf")
    manager = ptaf.CInferenceManager()
    manager.LoadModelWithRuntimeConfig(str(dynamic), make_runtime(16))
    with pytest.raises(RuntimeError):
        manager.LoadModelWithRuntimeConfig(str(invalid), make_runtime(4))
    assert infer_values(manager, [7.0, -4.0]) == [7.0, -4.0]
    with pytest.raises(RuntimeError, match="max_allocation_bytes"):
        infer_values(manager, [1.0, 2.0, 3.0, 4.0, 5.0])
