"""Generate the one-input, two-output fixture used by the single-float helper tests.

The single-float helpers accept models with exactly one output. This model has
one float32 input ``x`` of shape ``[1, 2]`` and two float32 outputs ``y`` and
``z``, both copies of ``x``, so a correct single-input call reaches the output
cardinality check instead of failing input validation or dtype conversion.

Run it from the repository root to rewrite the committed fixture::

    python tests/inference/test_data/make_one_input_two_outputs.py
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import onnx
from onnx import TensorProto, checker, helper

FIXTURE_NAME = "one_input_two_outputs.onnx"
OPSET_VERSION = 13
IR_VERSION = 8


def make_one_input_two_outputs() -> onnx.ModelProto:
    """Build the one-input, two-output model.

    Returns:
        Checked ONNX model with opset 13 and IR version 8.
    """

    float32 = TensorProto.FLOAT
    info = helper.make_tensor_value_info
    graph = helper.make_graph(
        [
            helper.make_node("Identity", ["x"], ["y"]),
            helper.make_node("Identity", ["x"], ["z"]),
        ],
        "one_input_two_outputs",
        [info("x", float32, [1, 2])],
        [info("y", float32, [1, 2]), info("z", float32, [1, 2])],
    )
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
    onnx.save(make_one_input_two_outputs(), arguments.output)
    print(f"Wrote {arguments.output}")


if __name__ == "__main__":
    main()
