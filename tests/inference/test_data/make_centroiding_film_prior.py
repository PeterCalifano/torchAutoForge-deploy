"""Generate the tiny two-input ONNX fixture for centroiding wrapper tests."""

from pathlib import Path

import onnx
from onnx import TensorProto, helper


def main() -> None:
    """Write the deterministic fixture beside this script.

    The model returns ``prediction`` = [mean image value, prior[2]] and
    ``centre_of_brightness`` = [prior[0], prior[1]]. It lists
    ``centre_of_brightness`` first, so a caller must find ``prediction`` by name.
    """
    info = helper.make_tensor_value_info
    float32 = TensorProto.FLOAT
    graph = helper.make_graph(
        [
            helper.make_node("GlobalAveragePool", ["image"], ["pooled"]),
            helper.make_node("Flatten", ["pooled"], ["mean"], axis=1),
            helper.make_node("Gather", ["prior_vector", "size_index"], ["size"], axis=1),
            helper.make_node("Concat", ["mean", "size"], ["prediction"], axis=1),
            helper.make_node(
                "Gather", ["prior_vector", "angle_indices"], ["centre_of_brightness"], axis=1
            ),
        ],
        "centroiding_film_prior",
        [info("image", float32, [1, 1, 4, 6]), info("prior_vector", float32, [1, 3])],
        [
            info("centre_of_brightness", float32, [1, 2]),
            info("prediction", float32, [1, 2]),
        ],
        [
            helper.make_tensor("size_index", TensorProto.INT64, [1], [2]),
            helper.make_tensor("angle_indices", TensorProto.INT64, [2], [0, 1]),
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, Path(__file__).with_name("centroiding_film_prior.onnx"))


if __name__ == "__main__":
    main()
