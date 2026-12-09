"""Build the TensorRT runtime fixtures on the test machine."""

from __future__ import annotations

import argparse
from pathlib import Path

import tensorrt as trt


def _populate_network(
    kind: str,
    builder: trt.Builder,
    network: trt.INetworkDefinition,
    config: trt.IBuilderConfig,
) -> None:
    if kind == "dense_sum":
        left = network.add_input("left", trt.float32, (-1,))
        right = network.add_input("right", trt.float32, (-1,))
        total = network.add_elementwise(left, right, trt.ElementWiseOperation.SUM).get_output(0)
        total.name = "sum"
        network.mark_output(total)
        for optimum_length, maximum_length in ((4, 8), (8, 16)):
            profile = builder.create_optimization_profile()
            for name in ("left", "right"):
                profile.set_shape(name, (0,), (optimum_length,), (maximum_length,))
            if config.add_optimization_profile(profile) < 0:
                raise RuntimeError("TensorRT rejected a dense_sum optimization profile")
    elif kind == "packed_input":
        value = network.add_input("value", trt.float16, (1, 3, 2, 2))
        copy = network.add_identity(value).get_output(0)
        copy.name = "copy"
        copy.dtype = trt.float16
        network.mark_output(copy)
        value.allowed_formats = 1 << int(trt.TensorFormat.HWC8)
        copy.allowed_formats = 1 << int(trt.TensorFormat.LINEAR)
        config.set_flag(trt.BuilderFlag.FP16)

    elif kind == "mixed_size_outputs":
        values = network.add_input("values", trt.float32, (-1, 1))
        offsets = network.add_input("offsets", trt.float32, (1, 1024))
        wide = network.add_elementwise(values, offsets, trt.ElementWiseOperation.SUM).get_output(0)
        wide.name = "wide"
        network.mark_output(wide)
        first_offsets = network.add_slice(offsets, (0, 0), (1, 2), (1, 1)).get_output(0)
        copy = network.add_cast(first_offsets, trt.int32).get_output(0)
        copy.name = "count_copy"
        network.mark_output(copy)
        profile = builder.create_optimization_profile()
        profile.set_shape("values", (0, 1), (801, 1), (1025, 1))
        if config.add_optimization_profile(profile) < 0:
            raise RuntimeError("TensorRT rejected the mixed_size_outputs optimization profile")

    else:
        values = network.add_input("values", trt.float32, (-1,))
        as_row = network.add_shuffle(values)
        as_row.reshape_dims = (1, -1)
        row = as_row.get_output(0)
        zeros = network.add_elementwise(row, row, trt.ElementWiseOperation.SUB).get_output(0)
        negative = network.add_elementwise(row, zeros, trt.ElementWiseOperation.LESS)
        outputs = {
            "indices": network.add_non_zero(row).get_output(0),
            "negative_indices": network.add_non_zero(negative.get_output(0)).get_output(0),
            "echo": network.add_identity(values).get_output(0),
        }
        for name, tensor in outputs.items():
            tensor.name = name
            network.mark_output(tensor)
        profile = builder.create_optimization_profile()
        profile.set_shape("values", (1,), (8,), (16384,))
        if config.add_optimization_profile(profile) < 0:
            raise RuntimeError("TensorRT rejected the nonzero optimization profile")


def main() -> None:
    """Write the fixtures to the requested directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    output_dir = parser.parse_args().output_dir.expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)

    logger = trt.Logger(trt.Logger.WARNING)
    for kind in ("dense_sum", "packed_input", "nonzero", "mixed_size_outputs"):
        builder = trt.Builder(logger)
        network = builder.create_network(0)
        config = builder.create_builder_config()
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 64 * 1024 * 1024)
        _populate_network(kind, builder, network, config)
        serialized = builder.build_serialized_network(network, config)
        if serialized is None:
            raise RuntimeError(f"TensorRT failed to build {kind}")

        engine_bytes = bytes(serialized)
        if kind == "packed_input":
            engine = trt.Runtime(logger).deserialize_cuda_engine(engine_bytes)
            if engine is None or engine.get_tensor_format("value", 0) != trt.TensorFormat.HWC8:
                raise RuntimeError("TensorRT did not build the packed input fixture")
        (output_dir / f"{kind}.engine").write_bytes(engine_bytes)


if __name__ == "__main__":
    main()
