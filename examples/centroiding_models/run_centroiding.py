"""Run independent image frames through the generated centroiding Python wrapper."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import autoforge_deploy as ptaf
import image_sequence as images
import numpy as np
import PIL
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
    labels_path: Path | None = None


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
        "--labels", type=Path, help="Per-image YAML labels directory, required for FiLM."
    )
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
        labels_path=parsed.labels,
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

    return model


def _select_image_and_prior_inputs(
    contract: ptaf.SModelContract,
) -> tuple[ptaf.STensorDescriptor, ptaf.STensorDescriptor | None]:
    """Check the centroiding contract and return its image and optional prior inputs.

    A Plain model has one image input and one output. A FiLM model adds a float32
    prior row of three values and may add a ``centre_of_brightness`` output.

    Args:
        contract: Contract of the loaded model.

    Returns:
        Image input descriptor and FiLM prior descriptor, or None for Plain.

    Raises:
        RuntimeError: If the role, the port counts or the prior descriptor do not match.
    """
    if contract.role != ptaf.EModelRole.centroiding:
        raise RuntimeError("Centroiding requires task=centroiding")
    inputs = contract.inputs
    if (len(inputs), len(contract.outputs)) not in ((1, 1), (2, 1), (2, 2)):
        raise RuntimeError("Centroiding expects one image input with an optional FiLM prior")
    if len(inputs) == 1:
        return inputs[0], None

    prior_input = inputs[1]
    prior_shape = list(prior_input.shape)
    if prior_input.dtype != ptaf.ETensorElementType.float32 or prior_shape not in ([-1, 3], [1, 3]):
        raise RuntimeError("FiLM prior must be float32 with shape [-1,3] or [1,3]")
    return inputs[0], prior_input


def _image_input_size(input_info: ptaf.STensorDescriptor) -> tuple[int, int]:
    """Validate the image contract and return its concrete width and height."""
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

    return int(shape[3]), int(shape[2])


def prepare_image(
    input_name: str, model_size: tuple[int, int], image_path: Path
) -> tuple[ptaf.STensorBuffer, tuple[int, int]]:
    """Decode and resize one image as an owned float32 NCHW tensor.

    Args:
        input_name: Name of the validated image port.
        model_size: Concrete model width and height.
        image_path: Input image understood by Pillow.

    Returns:
        Prepared tensor and source width and height.

    Raises:
        ValueError: If the source intensity range is unsupported.
    """
    width, height = model_size
    with Image.open(image_path) as source_image:
        original_size = source_image.size
        grayscale, full_scale = images.convert_to_grayscale(source_image)
        samples = np.asarray(grayscale.resize((width, height), Image.Resampling.BILINEAR))

    # 8-bit frames go through the native converter, which scales and lays out the
    # bytes faster than NumPy. 16-bit frames are scaled in NumPy.
    if full_scale == 255:
        image = ptaf.MakeTensorFromUint8Vector(input_name, samples.ravel(), [height, width])
        tensor = ptaf.MakeNchwFloat32TensorFromHwcTensor(input_name, image, 1.0 / 255.0, False)
    else:
        values = np.multiply(samples, np.float32(1 / full_scale), dtype=np.float32).ravel()
        tensor = ptaf.MakeTensorFromFloat32Vector(input_name, values, [1, 1, height, width])
    return tensor, original_size


def decode_centroid(
    output: ptaf.SFloatTensor,
    model_input_size: tuple[int, int],
    original_size: tuple[int, int],
) -> CentroidResult:
    """Decode and map one normalized wrapper output.

    Args:
        output: Model output with concrete shape ``[1,2]``.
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


def _tensor_fields(tensor: ptaf.SFloatTensor) -> dict[str, object]:
    """Describe the named output tensor and its decoded float elements."""
    return {"name": tensor.name, "shape": list(tensor.shape), "values": list(tensor.values)}


def _centroid_fields(result: CentroidResult, size: tuple[int, int]) -> dict[str, object]:
    """Describe normalized, model and source-image coordinates."""
    return {
        "normalized": {"x": result.normalized_x, "y": result.normalized_y},
        "model_pixels": {"x": result.model_input_x_px, "y": result.model_input_y_px},
        "image_pixels": {"x": result.original_x_px, "y": result.original_y_px},
        "inside_image": (
            0 <= result.original_x_px < size[0] and 0 <= result.original_y_px < size[1]
        ),
    }


def _truth_fields(
    labels: images.FrameLabels, prediction: CentroidResult, brightness: CentroidResult | None
) -> dict[str, object]:
    """Describe labelled points and available distances in source-image pixels."""
    fields: dict[str, object] = {}
    figure = labels.centre_of_figure_px
    if figure is not None:
        fields["ground_truth_cof_px"] = {"x": figure[0], "y": figure[1]}
        predicted = (prediction.original_x_px, prediction.original_y_px)
        fields["cof_error_px"] = math.dist(predicted, figure)
    brightness_truth = labels.centre_of_brightness_px
    if brightness_truth is not None:
        fields["ground_truth_cob_px"] = {"x": brightness_truth[0], "y": brightness_truth[1]}
        if brightness is not None:
            predicted = (brightness.original_x_px, brightness.original_y_px)
            fields["cob_error_px"] = math.dist(predicted, brightness_truth)
    return fields


def make_report_metadata(
    source: Path, count: int, requested_model: Path, labels: Path | None
) -> dict[str, object]:
    """Describe the selected input and preprocessing before model loading.

    Args:
        source: Supplied input location.
        count: Number of selected frames.
        requested_model: Supplied manifest or artifact path.
        labels: Directory given with ``--labels``, or None.

    Returns:
        Report metadata whose model entry stays null until the model loads.
    """
    return {
        "model": None,
        "requested_model_path": str(requested_model),
        "input": {
            "path": str(source),
            "kind": "directory" if source.is_dir() else "image",
            "ordering": "natural_filename",
            "selected_frame_count": count,
            "labels_path": str(labels) if labels is not None else None,
        },
        "preprocessing": {
            "library": f"Pillow {PIL.__version__}",
            "grayscale": "L uint8 or unsigned 16-bit grayscale resized in float",
            "resize": "bilinear",
            "scale": 1.0 / 255.0,
            "uint16_scale": 1.0 / 65535.0,
        },
    }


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
    # The wrapper defines EReportStage only with the report component, so the stage is
    # tracked only when a report is written. It names the step that was running on failure.
    report = None
    stage = None
    if output is not None:
        ptaf.PrepareReportOutput(str(output), str(options.image_path))
        fields = make_report_metadata(
            options.image_path, len(frames), options.model_path, options.labels_path
        )
        report = ptaf.CJsonReport(str(output), json.dumps(fields))
        stage = ptaf.EReportStage.model_load

    index = source = None
    try:
        model = load_model(options)
        contract = model.GetContract()
        if report is not None:
            stage = ptaf.EReportStage.metadata
            # Replace the null model entry with the loaded contract before any check can fail.
            fields["model"] = json.loads(ptaf.SerializeModelContractJson(contract))
            report.setMetadataJson(json.dumps(fields))

        # Check the contract after recording it, so a rejected model still appears in the report.
        image_input, prior_input = _select_image_and_prior_inputs(contract)
        model_size = _image_input_size(image_input)
        # FiLM needs --labels for its prior. Plain reads labels only when --labels is
        # given, for optional truth.
        label_dir = None
        if prior_input is not None or options.labels_path is not None:
            label_dir = images.require_labels_directory(options.labels_path)
            print(f"labels_path={label_dir}")

        if options.overlays:
            if output is None:
                raise ValueError("--overlays requires --output")
            stage = ptaf.EReportStage.output_directory
            (output / "overlays").mkdir()

        for index, source in enumerate(frames):
            if report is not None:
                stage = ptaf.EReportStage.preprocessing
            input_tensor, original_size = prepare_image(image_input.name, model_size, source)
            inputs = ptaf.CTensorTuple()
            inputs.append(input_tensor)
            labels = None
            if label_dir is not None:
                labels = images.read_frame_labels(
                    label_dir, source, require_prior=prior_input is not None
                )
            # A FiLM model also takes a [1,3] prior row read from this frame's label.
            prior_vector = None
            if labels is not None and prior_input is not None:
                prior_vector = np.asarray(labels.prior, dtype=np.float32)
                inputs.append(
                    ptaf.MakeTensorFromFloat32Vector(prior_input.name, prior_vector, [1, 3])
                )
            if report is not None:
                stage = ptaf.EReportStage.inference
            start = time.perf_counter()
            outputs = model.InferTensors(inputs)
            inference_ms = (time.perf_counter() - start) * 1000.0
            if report is not None:
                stage = ptaf.EReportStage.decoding_output
            # A Plain model has a single output. FiLM outputs are looked up by name
            # because the model contract does not fix their order.
            prediction = outputs.get(0) if prior_input is None else outputs.getByName("prediction")
            output_tensor = ptaf.MakeFloatTensorFromTensor(prediction)
            result = decode_centroid(output_tensor, model_size, original_size)
            # Decode the optional FiLM centre of brightness into the same coordinates.
            brightness = None
            if prior_input is not None and outputs.contains("centre_of_brightness"):
                brightness_tensor = ptaf.MakeFloatTensorFromTensor(
                    outputs.getByName("centre_of_brightness")
                )
                brightness = decode_centroid(brightness_tensor, model_size, original_size)

            print(f"frame.index={index}\nframe.source={source.name}\ninference_ms={inference_ms}")
            print_result(model, input_tensor, output_tensor, original_size, result)
            if brightness is not None:
                print(f"centre_of_brightness.original_x_px={brightness.original_x_px:.9g}")
                print(f"centre_of_brightness.original_y_px={brightness.original_y_px:.9g}")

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
                    "raw_output": _tensor_fields(output_tensor),
                    "centroid": _centroid_fields(result, original_size),
                    "overlay": overlay,
                }
                if prior_vector is not None:
                    frame_fields["prior_vector"] = prior_vector.tolist()
                if brightness is not None:
                    frame_fields["raw_centre_of_brightness"] = _tensor_fields(brightness_tensor)
                    frame_fields["centre_of_brightness"] = _centroid_fields(
                        brightness, original_size
                    )
                if labels is not None:
                    frame_fields.update(_truth_fields(labels, result, brightness))
                report.appendFrame(index, source.name, inference_ms, json.dumps(frame_fields))

        if report is not None:
            index = source = None
            stage = ptaf.EReportStage.report
            # The JSON text "null" publishes a complete report without an error object.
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
