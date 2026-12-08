"""Run independent image frames through the generated centroiding Python wrapper."""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import autoforge_deploy as ptaf
import image_sequence as images
import numpy as np
from centroiding_metadata import metadata
from PIL import Image


@dataclass(frozen=True)
class DemoOptions:
    """Validated options for one wrapper-backed centroiding run."""

    model_path: Path
    image_path: Path
    target: str
    device_id: int | None
    output_path: Path | None = None
    overlays: bool = False


@dataclass(frozen=True)
class CentroidResult:
    """One normalized centroid mapped into model and source-image pixels."""

    normalized_x: float
    normalized_y: float
    model_input_x_px: float
    model_input_y_px: float
    original_x_px: float
    original_y_px: float


def parse_arguments(arguments: Sequence[str] | None = None) -> DemoOptions:
    """Parse and validate command-line arguments.

    Args:
        arguments: Optional arguments excluding the executable name.

    Returns:
        Validated demo options.
    """
    parser = argparse.ArgumentParser(
        description=(
            "Run an image, image directory, or dataset root through a centroiding manifest "
            "or raw ONNX or TensorRT artifact using the generated autoforge_deploy wrapper."
        )
    )
    parser.add_argument("model_path", type=Path)
    parser.add_argument("image_path", metavar="input_path", type=Path)
    parser.add_argument("--output", type=Path, dest="output_path")
    parser.add_argument("--overlays", action="store_true")
    parser.add_argument(
        "--target",
        choices=("manifest", "cpu", "cuda", "tensorrt"),
        default="manifest",
        help="Keep the configured policy or request CPU, CUDA, or TensorRT priority.",
    )
    parser.add_argument("--device", type=int, default=None, dest="device_id")
    parsed = parser.parse_args(arguments)

    if parsed.overlays and parsed.output_path is None:
        parser.error("--overlays requires --output")
    if parsed.device_id is not None and parsed.device_id < 0:
        parser.error("--device must be non-negative")

    return DemoOptions(
        model_path=parsed.model_path,
        image_path=parsed.image_path,
        target=parsed.target,
        device_id=parsed.device_id,
        output_path=parsed.output_path,
        overlays=parsed.overlays,
    )


def make_runtime(options: DemoOptions) -> ptaf.SRuntimeConfig:
    """Apply target and device overrides to the configured runtime.

    Args:
        options: Validated target and device selection.

    Returns:
        Backend-neutral runtime configuration.
    """
    runtime = (
        ptaf.ReadPtafModelRuntimeConfig(str(options.model_path))
        if options.model_path.suffix.lower() == ".ptafmodel"
        else ptaf.SRuntimeConfig()
    )
    if options.device_id is not None:
        runtime.SetDeviceId(options.device_id)

    if options.target != "manifest":
        execution_target = ptaf.EExecutionTarget
        priorities = {
            "cpu": (execution_target.cpu,),
            "cuda": (execution_target.cuda,),
            "tensorrt": (execution_target.tensorrt, execution_target.cuda, execution_target.cpu),
        }
        runtime.ClearExecutionTargetPriority()
        for target in priorities[options.target]:
            runtime.AddExecutionTarget(target)
        runtime.SetAllowFallback(False)
    return runtime


def load_model(options: DemoOptions) -> ptaf.CModelFacade:
    """Load a centroiding manifest or raw ONNX or TensorRT artifact.

    Args:
        options: Validated model and runtime selection.

    Returns:
        Loaded role-level facade.

    Raises:
        ValueError: If the artifact extension is unsupported.
        RuntimeError: If the loaded model contract is not image-only centroiding.
    """
    model = ptaf.CModelFacade()
    extension = options.model_path.suffix.lower()
    has_override = options.target != "manifest" or options.device_id is not None

    if extension == ".ptafmodel":
        if has_override:
            model.LoadModelConfigWithRuntimeConfig(str(options.model_path), make_runtime(options))
        else:
            model.LoadModelConfig(str(options.model_path))
    elif extension in (".onnx", ".engine", ".plan"):
        if has_override:
            model.LoadModelWithRoleAndRuntimeConfig(
                str(options.model_path),
                ptaf.EModelRole.centroiding,
                make_runtime(options),
            )
        else:
            model.LoadModelWithRole(str(options.model_path), ptaf.EModelRole.centroiding)
    else:
        raise ValueError("Expected a .ptafmodel manifest or .onnx, .engine, or .plan artifact")

    if model.GetContract().role != ptaf.EModelRole.centroiding:
        raise RuntimeError("Centroiding requires task=centroiding")
    if model.GetNumInputs() != 1 or model.GetNumOutputs() != 1:
        raise RuntimeError("Centroiding requires exactly one input and one output")
    return model


def prepare_image(
    model: ptaf.CModelFacade, image_path: Path
) -> tuple[ptaf.STensorBuffer, tuple[int, int]]:
    """Decode, resize, and convert one image to a wrapper-owned NCHW tensor.

    Args:
        model: Loaded single-input centroiding facade.
        image_path: Image path understood by Pillow.

    Returns:
        Prepared tensor and original ``(width, height)``.

    Raises:
        RuntimeError: If the input tensor contract is unsupported.
        ValueError: If the source intensity range is unsupported.
    """
    input_info = model.GetInputDescriptor(0)
    shape = list(input_info.shape)
    if (
        input_info.dtype != ptaf.ETensorElementType.float32
        or len(shape) != 4
        or shape[0] not in (-1, 1)
        or shape[1] != 1
        or shape[2] <= 0
        or shape[3] <= 0
    ):
        raise RuntimeError("Centroiding expects float32 input [N,1,H,W] with concrete H/W")

    height, width = int(shape[2]), int(shape[3])
    with Image.open(image_path) as source_image:
        original_size = source_image.size
        grayscale, full_scale = images.convert_to_grayscale(source_image)
        samples = np.asarray(grayscale.resize((width, height), Image.Resampling.BILINEAR))

    values = np.multiply(samples, np.float32(1 / full_scale), dtype=np.float32).ravel()
    tensor = ptaf.MakeTensorFromFloat32Vector(input_info.name, values, [1, 1, height, width])
    return tensor, original_size


def decode_centroid(
    output: ptaf.SFloatTensor,
    model_input_size: tuple[int, int],
    original_size: tuple[int, int],
) -> CentroidResult:
    """Decode and map one normalized wrapper output.

    Args:
        output: Sole model output with concrete shape ``[1,2]``.
        model_input_size: Model ``(width, height)``.
        original_size: Decoded image ``(width, height)``.

    Returns:
        Validated coordinates in all supported spaces.

    Raises:
        RuntimeError: If the selected output contract is invalid.
    """
    if list(output.shape) != [1, 2]:
        raise RuntimeError("Centroiding expects output shape [1,2]")

    schema = ptaf.SFeatureRowSchema()
    features = ptaf.DecodeFeatureRows(output, schema)
    if len(features) != 1:
        raise RuntimeError("Centroiding must produce exactly one feature")

    normalized_x = float(features[0].position.x)
    normalized_y = float(features[0].position.y)
    if not np.isfinite(normalized_x) or not np.isfinite(normalized_y):
        raise RuntimeError("Centroiding coordinates must be finite")

    model_width, model_height = model_input_size
    original_width, original_height = original_size
    return CentroidResult(
        normalized_x=normalized_x,
        normalized_y=normalized_y,
        model_input_x_px=normalized_x * model_width,
        model_input_y_px=normalized_y * model_height,
        original_x_px=normalized_x * original_width,
        original_y_px=normalized_y * original_height,
    )


def print_result(
    model: ptaf.CModelFacade,
    input_tensor: ptaf.STensorBuffer,
    output_tensor: ptaf.SFloatTensor,
    original_size: tuple[int, int],
    result: CentroidResult,
) -> None:
    """Print stable fields shared with the native and MATLAB demos.

    Args:
        model: Loaded role-level facade.
        input_tensor: Prepared model input.
        output_tensor: Raw model output.
        original_size: Decoded image ``(width, height)``.
        result: Validated centroid coordinates.
    """
    print(f"task={model.GetRole()}")
    print(f"backend={model.GetBackendDetail()}")
    print(f"input_name={ptaf.GetTensorName(input_tensor)}")
    print(f"input_shape={ptaf.GetTensorShapeInt64Vector(input_tensor).tolist()}")
    print(f"image_size={list(original_size)}")
    print(f"output_name={output_tensor.name}")
    print(f"output_shape={list(output_tensor.shape)}")
    print(f"centroid.normalized_x={result.normalized_x:.9g}")
    print(f"centroid.normalized_y={result.normalized_y:.9g}")
    print(f"centroid.model_input_x_px={result.model_input_x_px:.9g}")
    print(f"centroid.model_input_y_px={result.model_input_y_px:.9g}")
    print(f"centroid.original_x_px={result.original_x_px:.9g}")
    print(f"centroid.original_y_px={result.original_y_px:.9g}")


def run_demo(options: DemoOptions) -> None:
    """Run one model load and independent frame inferences with optional reports.

    Args:
        options: Validated demo options.

    Raises:
        FileNotFoundError: If the model or image does not exist.
    """
    output = options.output_path
    if output is not None and not hasattr(ptaf, "CJsonReport"):
        raise RuntimeError("--output requires autoforge_deploy_ENABLE_INFERENCE_OUTPUT=ON")

    frames = images.select_frames(options.image_path)
    report = None
    stage = None
    if output is not None:
        ptaf.PrepareReportOutput(str(output), str(options.image_path))
        fields = metadata(options.image_path, len(frames), options.model_path)
        report = ptaf.CJsonReport(str(output), json.dumps(fields))
        stage = ptaf.EReportStage.model_load

    index = source = None
    try:
        model = load_model(options)
        if report is not None:
            stage = ptaf.EReportStage.metadata
            fields["model"] = json.loads(ptaf.SerializeModelContractJson(model.GetContract()))
            report.setMetadataJson(json.dumps(fields))
        if options.overlays:
            if output is None:
                raise ValueError("--overlays requires --output")
            stage = ptaf.EReportStage.output_directory
            (output / "overlays").mkdir()

        for index, source in enumerate(frames):
            if report is not None:
                stage = ptaf.EReportStage.preprocessing
            input_tensor, original_size = prepare_image(model, source)
            inputs = ptaf.CTensorTuple()
            inputs.append(input_tensor)
            if report is not None:
                stage = ptaf.EReportStage.inference
            start = time.perf_counter()
            outputs = model.InferTensors(inputs)
            inference_ms = (time.perf_counter() - start) * 1000.0
            if report is not None:
                stage = ptaf.EReportStage.decoding_output
            output_tensor = ptaf.MakeFloatTensorFromTensor(outputs.get(0))
            input_shape = ptaf.GetTensorShapeInt64Vector(input_tensor)
            model_size = (int(input_shape[3]), int(input_shape[2]))
            result = decode_centroid(output_tensor, model_size, original_size)
            print(f"frame.index={index}\nframe.source={source.name}\ninference_ms={inference_ms}")
            print_result(model, input_tensor, output_tensor, original_size, result)

            overlay = None
            if options.overlays and output is not None:
                stage = ptaf.EReportStage.overlay
                overlay = f"overlays/{index:06d}_{source.stem}.png"
                images.save_overlay(
                    source, output / overlay, result.original_x_px, result.original_y_px
                )
            if report is not None:
                stage = ptaf.EReportStage.report
                frame_fields = {
                    "image_size": {"width": original_size[0], "height": original_size[1]},
                    "raw_output": {
                        "name": output_tensor.name,
                        "shape": list(output_tensor.shape),
                        "values": [float(value) for value in output_tensor.values],
                    },
                    "centroid": {
                        "normalized": {"x": result.normalized_x, "y": result.normalized_y},
                        "model_pixels": {
                            "x": result.model_input_x_px,
                            "y": result.model_input_y_px,
                        },
                        "image_pixels": {"x": result.original_x_px, "y": result.original_y_px},
                        "inside_image": (
                            0 <= result.original_x_px < original_size[0]
                            and 0 <= result.original_y_px < original_size[1]
                        ),
                    },
                    "overlay": overlay,
                }
                report.appendFrame(index, source.name, inference_ms, json.dumps(frame_fields))

        if report is not None:
            index = source = None
            stage = ptaf.EReportStage.report
            report.publish(True, "null")
    except Exception as error:
        if report is not None:
            failure = {
                "stage": ptaf.ReportStageName(stage),
                "frame_index": index,
                "source": source.name if source is not None else None,
                "message": str(error),
            }
            try:
                report.publish(False, json.dumps(failure))
            except (OSError, RuntimeError, ValueError) as publication:
                print(
                    f"Report publication failed: {publication}; retained files in {output}",
                    file=sys.stderr,
                )
        raise


def main(arguments: Sequence[str] | None = None) -> int:
    """Run the command-line demo and translate failures to process status.

    Args:
        arguments: Optional arguments excluding the executable name.

    Returns:
        Zero on success and one on a model, image, or runtime failure.
    """
    try:
        run_demo(parse_arguments(arguments))
    except (OSError, RuntimeError, ValueError, TypeError) as error:
        print(f"run_centroiding.py failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
