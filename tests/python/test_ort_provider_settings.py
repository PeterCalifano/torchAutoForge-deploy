"""Check ONNX Runtime provider settings read through the public wrapper."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

ptaf = pytest.importorskip("autoforge_deploy")
if not ptaf.HAS_WRAPPER:
    pytest.skip(str(ptaf.WRAPPER_IMPORT_ERROR), allow_module_level=True)


def write_manifest(path: Path, settings: dict[str, object]) -> None:
    """Write a manifest for configuration parsing without loading an artifact."""
    manifest = {"schema_version": 1, "artifact_path": "absent.onnx", "task": "raw_tensor"}
    path.write_text(json.dumps(manifest | settings), encoding="utf-8")


def test_manifest_resolves_relative_cache_path(tmp_path: Path) -> None:
    """Resolve the path from the manifest directory."""
    path = tmp_path / "model.ptafmodel"
    write_manifest(path, {"ort_tensorrt_engine_cache_path": "cache/model_a"})

    runtime = ptaf.ReadPtafModelRuntimeConfig(str(path))

    assert Path(runtime.GetOrtTensorRtEngineCachePath()) == tmp_path.resolve() / "cache/model_a"


def test_manifest_reads_tf32_opt_out(tmp_path: Path) -> None:
    """Read an explicit CUDA TF32 opt-out."""
    path = tmp_path / "model.ptafmodel"
    write_manifest(path, {"ort_cuda_disable_tf32": True})

    runtime = ptaf.ReadPtafModelRuntimeConfig(str(path))

    assert runtime.GetOrtCudaDisableTf32() is True
