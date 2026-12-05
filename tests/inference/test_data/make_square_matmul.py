"""Regenerate the 512-by-512 MatMul fixture beside this script."""

from pathlib import Path

import onnx
from onnx import TensorProto, checker, helper


def main() -> None:
    """Write the two-input float32 MatMul model."""
    shape = [512, 512]
    graph = helper.make_graph(
        [helper.make_node("MatMul", ["left", "right"], ["product"])],
        "square_matmul",
        [
            helper.make_tensor_value_info(name, TensorProto.FLOAT, shape)
            for name in ("left", "right")
        ],
        [helper.make_tensor_value_info("product", TensorProto.FLOAT, shape)],
    )
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 13)],
        producer_name="ptafdeploy-test-fixture",
    )
    model.ir_version = 8
    checker.check_model(model, full_check=True)
    onnx.save(model, Path(__file__).with_name("square_matmul.onnx"))


if __name__ == "__main__":
    main()
