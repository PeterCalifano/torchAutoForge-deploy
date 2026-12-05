"""Generate the ONNX fixture with a dense input and a sequence output.

Regenerate the fixture from the repository root::

    python tests/inference/test_data/make_sequence_ports.py
"""

from pathlib import Path

import onnx
from onnx import TensorProto, checker, helper


def main() -> None:
    """Check and write the sequence-output fixture."""
    dense = helper.make_tensor_value_info("dense", TensorProto.FLOAT, [1, 2])
    sequence = helper.make_tensor_sequence_value_info("items", TensorProto.FLOAT, [1, 2])
    graph = helper.make_graph(
        [helper.make_node("SequenceConstruct", ["dense"], ["items"])],
        "sequence_output",
        [dense],
        [sequence],
    )
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 13)],
        producer_name="ptafdeploy-test-fixture",
    )
    model.ir_version = 8
    checker.check_model(model, full_check=True)
    onnx.save(model, Path(__file__).with_name("sequence_output.onnx"))


if __name__ == "__main__":
    main()
