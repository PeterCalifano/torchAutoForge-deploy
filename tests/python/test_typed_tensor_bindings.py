"""Exercise the typed tensor, tensor tuple and mixed-dtype matcher Python bindings.

Every array is created with an explicit dtype and every read checks the numpy
dtype, because ``numpy.array_equal`` ignores dtypes and pybind11 would
otherwise hide a conversion.
"""

from __future__ import annotations

import importlib.util
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

np = pytest.importorskip("numpy")
ptaf = pytest.importorskip("autoforge_deploy")
if not ptaf.HAS_WRAPPER:
    pytest.skip(
        f"autoforge_deploy imported without its extension: {ptaf.WRAPPER_IMPORT_ERROR}",
        allow_module_level=True,
    )

INFERENCE_TEST_DIR = Path(__file__).resolve().parents[1] / "inference"
MATCHER_CONFIG = INFERENCE_TEST_DIR / "model_configs" / "mixed_dtype_matcher.ptafmodel"
MATCHER_FIXTURE = INFERENCE_TEST_DIR / "test_data" / "mixed_dtype_matcher.onnx"
MATCHER_GENERATOR = INFERENCE_TEST_DIR / "test_data" / "make_mixed_dtype_matcher.py"

requires_ort = pytest.mark.skipif(
    not ptaf.IsOrtExecutionTargetAvailable(ptaf.EExecutionTarget.cpu),
    reason="ONNX Runtime CPU backend is not compiled into this build",
)

# Case A: N = 3, M = 2, D = 2, listed in an order different from the model's inputs.
CASE_A_INPUTS = (
    ("scores1", [1, 2], [1.0, 4.0]),
    ("descriptors0", [1, 2, 3], [1.0, 0.0, 1.0, 0.0, 1.0, 1.0]),
    ("keypoints1", [1, 2, 2], [1.0, 1.0, 0.0, -1.0]),
    ("scores0", [1, 3], [1.0, 2.0, 0.5]),
    ("keypoints0", [1, 3, 2], [1.0, 0.0, 0.0, 1.0, 2.0, 2.0]),
    ("descriptors1", [1, 2, 2], [1.0, 0.0, 0.0, 2.0]),
)

# Case B: N = 1, M = 3, D = 2, in model order.
CASE_B_INPUTS = (
    ("keypoints0", [1, 1, 2], [1.0, 1.0]),
    ("keypoints1", [1, 3, 2], [0.0, 0.0, 1.0, 0.0, 0.0, -3.0]),
    ("descriptors0", [1, 2, 1], [2.0, 1.0]),
    ("descriptors1", [1, 2, 3], [1.0, 0.0, 1.0, 0.0, 1.0, 1.0]),
    ("scores0", [1, 1], [2.0]),
    ("scores1", [1, 3], [1.0, 3.0, 5.0]),
)


# The wrapper ships no type stubs, so wrapped objects are typed as Any.
def make_float32_tuple(inputs: tuple[tuple[str, list[int], list[float]], ...]) -> Any:
    """Build a tensor tuple of float32 tensors.

    Args:
        inputs: Name, shape and flat row-major values of each tensor.

    Returns:
        Wrapped ``CTensorTuple`` holding one tensor per input.
    """

    tensor_tuple = ptaf.CTensorTuple()
    for name, shape, values in inputs:
        values_array = np.array(values, dtype=np.float32)
        tensor_tuple.append(ptaf.MakeTensorFromFloat32Vector(name, values_array, shape))
    return tensor_tuple


def read_exact(reader: Callable[[Any], Any], tensor: Any, dtype: type) -> Any:
    """Read tensor values and check that they arrive with the expected numpy dtype.

    Args:
        reader: Wrapped typed reader, such as ``GetTensorValuesInt64Vector``.
        tensor: Wrapped ``STensorBuffer``.
        dtype: Expected numpy scalar type.

    Returns:
        Flat numpy array of the tensor values.
    """

    values = np.asarray(reader(tensor)).reshape(-1)
    assert values.dtype == dtype
    return values


def load_generator() -> ModuleType:
    """Import the fixture generator from its file without changing ``sys.path``.

    Returns:
        Loaded generator module.
    """

    spec = importlib.util.spec_from_file_location("make_mixed_dtype_matcher", MATCHER_GENERATOR)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_typed_makers_round_trip_exact_dtypes() -> None:
    """Each maker tags its dtype and each reader returns the exact values."""

    # Values that change if they pass through float32 or double.
    int64_values = np.array([2**53 + 1, -7, np.iinfo(np.int64).max], dtype=np.int64)
    int64_tensor = ptaf.MakeTensorFromInt64Vector("matches0", int64_values, [1, 3])
    assert ptaf.GetTensorName(int64_tensor) == "matches0"
    assert ptaf.GetTensorDtypeName(int64_tensor) == "int64"
    read = read_exact(ptaf.GetTensorValuesInt64Vector, int64_tensor, np.int64)
    assert read.tolist() == int64_values.tolist()
    shape = read_exact(ptaf.GetTensorShapeInt64Vector, int64_tensor, np.int64)
    assert shape.tolist() == [1, 3]

    int32_values = np.array([2**24 + 1, -1], dtype=np.int32)
    int32_tensor = ptaf.MakeTensorFromInt32Vector("ids", int32_values, [2])
    assert ptaf.GetTensorDtypeName(int32_tensor) == "int32"
    read = read_exact(ptaf.GetTensorValuesInt32Vector, int32_tensor, np.int32)
    assert read.tolist() == int32_values.tolist()

    uint8_values = np.array([0, 7, 255], dtype=np.uint8)
    uint8_tensor = ptaf.MakeTensorFromUint8Vector("mask", uint8_values, [3])
    assert ptaf.GetTensorDtypeName(uint8_tensor) == "uint8"
    read = read_exact(ptaf.GetTensorValuesUint8Vector, uint8_tensor, np.uint8)
    assert read.tolist() == [0, 7, 255]

    float_values = np.array([16777216.0, -0.5], dtype=np.float32)
    float_tensor = ptaf.MakeTensorFromFloat32Vector("scores", float_values, [1, 2])
    assert ptaf.GetTensorDtypeName(float_tensor) == "float32"
    read = read_exact(ptaf.GetTensorValuesFloat32Vector, float_tensor, np.float32)
    assert read.tolist() == float_values.tolist()

    float_copy = ptaf.MakeFloatTensorFromTensor(float_tensor)
    assert float_copy.name == "scores"
    assert list(float_copy.shape) == [1, 2]
    assert list(float_copy.values) == float_values.tolist()


def test_typed_readers_never_convert() -> None:
    """Readers and the float bridge reject a tensor of another dtype."""

    tensor = ptaf.MakeTensorFromInt64Vector("matches0", np.array([1, 2], dtype=np.int64), [2])
    with pytest.raises(ValueError, match="holds int64 values; requested float32"):
        ptaf.GetTensorValuesFloat32Vector(tensor)
    with pytest.raises(ValueError, match="int64"):
        ptaf.MakeFloatTensorFromTensor(tensor)
    with pytest.raises(ValueError, match=r"has 2 values; shape \[3\] needs 3"):
        ptaf.MakeTensorFromInt64Vector("matches0", np.array([1, 2], dtype=np.int64), [3])


def test_typed_makers_reject_arrays_of_another_dtype() -> None:
    """The makers accept only arrays of their exact dtype, as MATLAB does."""

    with pytest.raises(TypeError, match="incompatible function arguments"):
        ptaf.MakeTensorFromInt64Vector("x", np.array([1.0, 2.0], dtype=np.float64), [2])
    with pytest.raises(TypeError, match="incompatible function arguments"):
        ptaf.MakeTensorFromInt64Vector("x", [1, 2], [2])
    with pytest.raises(TypeError, match="incompatible function arguments"):
        ptaf.MakeTensorFromFloat32Vector("x", np.array([1, 2], dtype=np.int64), [2])
    with pytest.raises(TypeError, match="incompatible function arguments"):
        ptaf.MakeTensorFromInt32Vector("x", np.array([1, 2], dtype=np.int64), [2])
    with pytest.raises(TypeError, match="incompatible function arguments"):
        ptaf.MakeTensorFromUint8Vector("x", np.array([1, 2], dtype=np.int32), [2])


def test_tensor_tensor_tupleshares_tensors() -> None:
    """append, get and getByName pass the same tensor object without copying it."""

    keypoints = ptaf.MakeTensorFromFloat32Vector(
        "keypoints0", np.array([1.0, 0.0], dtype=np.float32), [1, 1, 2]
    )
    tensor_tuple = ptaf.CTensorTuple()
    tensor_tuple.append(keypoints)
    tensor_tuple.append(ptaf.SFloatTensor("prior_vector", [1, 3], [0.1, 0.2, 0.3]))

    assert tensor_tuple.size() == 2
    assert tensor_tuple.get(0) is keypoints
    assert tensor_tuple.getByName("keypoints0") is keypoints
    assert ptaf.GetTensorDtypeName(tensor_tuple.get(1)) == "float32"
    assert list(tensor_tuple.names()) == ["keypoints0", "prior_vector"]
    assert tensor_tuple.contains("prior_vector")
    assert not tensor_tuple.contains("missing")


def test_tensor_tensor_tuplerejects_invalid_operations() -> None:
    """Duplicates, null tensors, unknown names and bad positions raise."""

    tensor = ptaf.MakeTensorFromInt64Vector("matches0", np.array([1], dtype=np.int64), [1])
    tensor_tuple = ptaf.CTensorTuple()
    tensor_tuple.append(tensor)

    with pytest.raises(ValueError, match="already holds a tensor named 'matches0'"):
        tensor_tuple.append(tensor)
    with pytest.raises(ValueError, match="null tensor"):
        tensor_tuple.append(None)
    with pytest.raises(ValueError, match="no tensor named 'missing'"):
        tensor_tuple.getByName("missing")
    with pytest.raises(IndexError, match="outside a tuple of 1 tensor"):
        tensor_tuple.get(1)
    assert tensor_tuple.size() == 1


def test_hwc_image_tensor_converts_to_nchw_float32() -> None:
    """A uint8 HWC image becomes a float32 NCHW tensor with swapped colour channels."""

    # Pixel 0 is (10, 20, 30) and pixel 1 is (40, 50, 60) in HWC order.
    hwc = np.array([10, 20, 30, 40, 50, 60], dtype=np.uint8)
    image = ptaf.MakeTensorFromUint8Vector("hwc", hwc, [1, 2, 3])
    tensor = ptaf.MakeNchwFloat32TensorFromHwcTensor("image", image, 0.5, True)

    assert ptaf.GetTensorName(tensor) == "image"
    assert read_exact(ptaf.GetTensorShapeInt64Vector, tensor, np.int64).tolist() == [1, 3, 1, 2]
    values = read_exact(ptaf.GetTensorValuesFloat32Vector, tensor, np.float32)
    assert values.tolist() == [15.0, 30.0, 10.0, 25.0, 5.0, 20.0]

    int_image = ptaf.MakeTensorFromInt64Vector("hwc", np.array([1, 2], dtype=np.int64), [1, 2])
    with pytest.raises(ValueError, match="expected uint8 or float32"):
        ptaf.MakeNchwFloat32TensorFromHwcTensor("image", int_image, 1.0, False)


@requires_ort
def test_mixed_dtype_matcher_runs_through_the_facade() -> None:
    """The SuperGlue-like fixture returns float32 scores and int64 matches."""

    model = ptaf.CModelFacade()
    model.LoadModelConfig(str(MATCHER_CONFIG))
    assert model.GetRole() == "feature_matching"
    assert model.GetOutputInfo(1).dtype == "int64"

    outputs = model.InferTensors(make_float32_tuple(CASE_A_INPUTS))
    assert list(outputs.names()) == ["scores", "matches0", "matching_scores0"]
    scores = outputs.getByName("scores")
    assert read_exact(ptaf.GetTensorShapeInt64Vector, scores, np.int64).tolist() == [1, 3, 2]
    scores_values = read_exact(ptaf.GetTensorValuesFloat32Vector, scores, np.float32)
    assert scores_values.tolist() == [2.0, 0.0, 2.0, 8.0, 2.5, 0.0]
    matches = outputs.getByName("matches0")
    assert ptaf.GetTensorDtypeName(matches) == "int64"
    assert read_exact(ptaf.GetTensorValuesInt64Vector, matches, np.int64).tolist() == [0, 1, 0]
    matching_scores = outputs.getByName("matching_scores0")
    matching_values = read_exact(ptaf.GetTensorValuesFloat32Vector, matching_scores, np.float32)
    assert matching_values.tolist() == [2.0, 8.0, 2.5]

    # Dynamic sizes change on the same loaded model.
    outputs = model.InferTensors(make_float32_tuple(CASE_B_INPUTS))
    scores = outputs.getByName("scores")
    scores_values = read_exact(ptaf.GetTensorValuesFloat32Vector, scores, np.float32)
    assert scores_values.tolist() == [4.0, 12.0, 0.0]
    matches = outputs.getByName("matches0")
    assert read_exact(ptaf.GetTensorValuesInt64Vector, matches, np.int64).tolist() == [1]


@requires_ort
def test_mixed_dtype_matcher_rejects_float_helpers_and_wrong_dtypes() -> None:
    """The float helpers point to InferTensors and inputs keep their dtype contract."""

    model = ptaf.CModelFacade()
    model.LoadModelConfig(str(MATCHER_CONFIG))
    float_inputs = [ptaf.SFloatTensor(name, shape, values) for name, shape, values in CASE_A_INPUTS]
    with pytest.raises(RuntimeError, match=r"Output 'matches0' is int64.*Use InferTensors"):
        model.InferFloatTensors(float_inputs)

    wrong_dtype = make_float32_tuple(tuple(i for i in CASE_A_INPUTS if i[0] != "scores0"))
    wrong_dtype.append(
        ptaf.MakeTensorFromInt64Vector("scores0", np.array([1, 2, 0], dtype=np.int64), [1, 3])
    )
    with pytest.raises(ValueError, match="Input dtype mismatch for tensor: scores0"):
        model.InferTensors(wrong_dtype)


def test_committed_matcher_fixture_matches_its_generator() -> None:
    """The committed model has the structure its generator builds today."""

    onnx = pytest.importorskip("onnx")
    numpy_helper = pytest.importorskip("onnx.numpy_helper")
    generated = load_generator().make_mixed_dtype_matcher()
    committed = onnx.load(str(MATCHER_FIXTURE))

    def describe_values(values: Any) -> list[tuple[str, int, list[Any]]]:
        return [
            (
                value.name,
                value.type.tensor_type.elem_type,
                [d.dim_param or d.dim_value for d in value.type.tensor_type.shape.dim],
            )
            for value in values
        ]

    assert committed.ir_version == generated.ir_version
    assert [(o.domain, o.version) for o in committed.opset_import] == [
        (o.domain, o.version) for o in generated.opset_import
    ]
    assert [n.op_type for n in committed.graph.node] == [n.op_type for n in generated.graph.node]
    assert [list(n.input) for n in committed.graph.node] == [
        list(n.input) for n in generated.graph.node
    ]
    assert [list(n.attribute) for n in committed.graph.node] == [
        list(n.attribute) for n in generated.graph.node
    ]
    assert describe_values(committed.graph.input) == describe_values(generated.graph.input)
    assert describe_values(committed.graph.output) == describe_values(generated.graph.output)
    assert [(i.name, numpy_helper.to_array(i).tolist()) for i in committed.graph.initializer] == [
        (i.name, numpy_helper.to_array(i).tolist()) for i in generated.graph.initializer
    ]
