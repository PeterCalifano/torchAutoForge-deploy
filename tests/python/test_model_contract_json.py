"""Check the model contract JSON through the public wrapper.

The contract is filled by hand, so no model is loaded.
"""

from __future__ import annotations

import json

import pytest

ptaf = pytest.importorskip("autoforge_deploy")
if not ptaf.HAS_WRAPPER:
    pytest.skip(str(ptaf.WRAPPER_IMPORT_ERROR), allow_module_level=True)


def test_contract_json_decodes_to_the_values_set_on_the_contract() -> None:
    """Compare decoded metadata with an explicit contract across the wrapper."""
    serialize_contract = ptaf.SerializeModelContractJson

    runtime = ptaf.SRuntimeConfig()
    runtime.SetBackend(ptaf.EInferenceBackend.onnxruntime)
    runtime.SetArtifact(ptaf.EModelArtifact.onnx)
    runtime.SetAllowFallback(False)
    runtime.ClearExecutionTargetPriority()
    runtime.AddExecutionTarget(ptaf.EExecutionTarget.cuda)
    runtime.AddExecutionTarget(ptaf.EExecutionTarget.cpu)
    runtime.SetDeviceId(2)
    runtime.SetThreadCounts(3, 4)
    runtime.SetEnableProfiling(True)
    runtime.SetLogId("run")
    runtime.SetTensorRtOptimizationProfileIndex(5)
    runtime.SetMaxAllocationBytes(2**64 - 1)
    runtime.SetOrtTensorRtEngineCachePath("/cache/a")
    runtime.SetOrtCudaDisableTf32(True)
    ptaf.AddTensorRtInputShape(runtime, "image", [2, 1, 3, 4])

    image = ptaf.STensorDescriptor()
    image.name = "image"
    image.dtype = ptaf.ETensorElementType.uint8
    image.shape = [-1, 1, 3, 4]
    image.location = ptaf.EMemoryLocation.host
    xy = ptaf.STensorDescriptor()
    xy.name = "xy"
    xy.dtype = ptaf.ETensorElementType.boolean
    xy.shape = [1, 2]
    xy.location = ptaf.EMemoryLocation.device_cuda

    contract = ptaf.SModelContract()
    contract.config_path = "/models/model.ptafmodel"
    contract.artifact_path = "/models/model.onnx"
    contract.role = ptaf.EModelRole.centroiding
    contract.preprocessing = "external"
    contract.postprocessing = "normalized_xy"
    contract.backend_detail = 'say "é"\\\n'
    contract.runtime = runtime
    contract.inputs = [image]
    contract.outputs = [xy]

    assert json.loads(serialize_contract(contract)) == {
        "config_path": "/models/model.ptafmodel",
        "artifact_path": "/models/model.onnx",
        "task": "centroiding",
        "preprocessing": "external",
        "postprocessing": "normalized_xy",
        "backend_detail": 'say "é"\\\n',
        "runtime": {
            "backend": "onnxruntime",
            "artifact": "onnx",
            "allow_fallback": False,
            "execution_target_priority": ["cuda", "cpu"],
            "device_id": 2,
            "intra_op_num_threads": 3,
            "inter_op_num_threads": 4,
            "enable_profiling": True,
            "log_id": "run",
            "tensorrt_optimization_profile_index": 5,
            "max_allocation_bytes": 2**64 - 1,
            "ort_tensorrt_engine_cache_path": "/cache/a",
            "ort_cuda_disable_tf32": True,
            "tensorrt_input_shapes": {"image": [2, 1, 3, 4]},
        },
        "inputs": [{"name": "image", "dtype": "uint8", "shape": [-1, 1, 3, 4], "location": "host"}],
        "outputs": [{"name": "xy", "dtype": "bool", "shape": [1, 2], "location": "device_cuda"}],
    }
