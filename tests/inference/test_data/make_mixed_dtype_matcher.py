"""Generate the mixed-dtype matcher fixture used by the typed-tensor tests.

The model mirrors the SuperGlue input and output contract with plain ONNX
operators: six float32 inputs with dynamic sizes ``N``, ``M`` and ``D``, a
float32 score matrix, int64 match indices and float32 matching scores. Every
input contributes to ``scores``, so a misrouted named input changes the result.

Run it from the repository root to rewrite the committed fixture::

    python tests/inference/test_data/make_mixed_dtype_matcher.py
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, checker, helper, numpy_helper

FIXTURE_NAME = "mixed_dtype_matcher.onnx"
OPSET_VERSION = 13
IR_VERSION = 8


def make_mixed_dtype_matcher() -> onnx.ModelProto:
    """Build the mixed-dtype matcher model.

    Returns:
        Checked ONNX model with opset 13 and IR version 8.
    """

    float32 = TensorProto.FLOAT
    int64 = TensorProto.INT64
    info = helper.make_tensor_value_info
    inputs = [
        info("keypoints0", float32, [1, "N", 2]),
        info("keypoints1", float32, [1, "M", 2]),
        info("descriptors0", float32, [1, "D", "N"]),
        info("descriptors1", float32, [1, "D", "M"]),
        info("scores0", float32, [1, "N"]),
        info("scores1", float32, [1, "M"]),
    ]
    outputs = [
        info("scores", float32, [1, "N", "M"]),
        info("matches0", int64, [1, "N"]),
        info("matching_scores0", float32, [1, "N"]),
    ]
    initializers = [
        numpy_helper.from_array(np.array([2], dtype=np.int64), "axis_2"),
        numpy_helper.from_array(np.array([1], dtype=np.int64), "axis_1"),
    ]
    node = helper.make_node
    nodes = [
        node("Transpose", ["descriptors0"], ["descriptors0_nd"], perm=[0, 2, 1]),
        node("MatMul", ["descriptors0_nd", "descriptors1"], ["descriptor_similarity"]),
        node("Transpose", ["keypoints1"], ["keypoints1_2m"], perm=[0, 2, 1]),
        node("MatMul", ["keypoints0", "keypoints1_2m"], ["keypoint_similarity"]),
        node("Add", ["descriptor_similarity", "keypoint_similarity"], ["similarity"]),
        node("Unsqueeze", ["scores0", "axis_2"], ["scores0_n1"]),
        node("Unsqueeze", ["scores1", "axis_1"], ["scores1_1m"]),
        node("Mul", ["scores0_n1", "scores1_1m"], ["confidence"]),
        node("Mul", ["similarity", "confidence"], ["scores"]),
        node("ArgMax", ["scores"], ["matches0"], axis=2, keepdims=0),
        node("ReduceMax", ["scores"], ["matching_scores0"], axes=[2], keepdims=0),
    ]
    graph = helper.make_graph(nodes, "mixed_dtype_matcher", inputs, outputs, initializers)
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", OPSET_VERSION)],
        producer_name="ptafdeploy-test-fixture",
    )
    model.ir_version = IR_VERSION
    checker.check_model(model, full_check=True)
    return model


def main(argv: Sequence[str] | None = None) -> None:
    """Write the fixture to the requested path.

    Args:
        argv: Optional argument vector excluding the program name.
    """

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / FIXTURE_NAME,
        help="Destination ONNX file.",
    )
    arguments = parser.parse_args(argv)
    onnx.save(make_mixed_dtype_matcher(), arguments.output)
    print(f"Wrote {arguments.output}")


if __name__ == "__main__":
    main()
