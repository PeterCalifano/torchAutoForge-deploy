# Move dataset labels and prior normalization to pyTorchAutoForge

Status: approved, not started. Recorded 2026-12-08.
Statements about the Python example describe it at the end of the centroiding
series that adds this note; some of them take effect in later commits of that
series.

The Python centroiding example reads dataset labels and computes the FiLM prior
itself. Both belong to the datasets of pyTorchAutoForge, which trains the models.
This plan moves them there and keeps everything the C++ and MATLAB examples also
implement in this repository. The section
[Requirements for pyTorchAutoForge work](#requirements-for-pytorchautoforge-work)
lists what any change in pyTorchAutoForge must keep compatible with this
repository, including work that is not part of this move.

## Decision

Split the Python data handling between the two packages.

Moves to pyTorchAutoForge, as modules that import only numpy and PyYAML:

- ABRAM and Zenodo label reading with strict checks, including the centre of
  brightness
- the log normalization with fixed bounds (`NormalizeLogFixedBounds` in C++)
- the FiLM prior bounds 1e2 m and 1e7 m and the exponent 0.85, as named
  constants

Stays in `autoforge_deploy` and its examples:

- frame selection in natural order (`CSelectedFramePaths`, shared with the C++
  runner)
- the `--labels` option and matching label files to images by file stem
- image decoding, grayscale conversion, resizing and scaling
- tensor building, output decoding, overlays, the native report and the CLI

The C++ and MATLAB examples cannot import Python, so the preprocessing they
share with Python stays here.

## Why

- pyTorchAutoForge already has the ABRAM schema (`LabelsContainer` in
  `pyTorchAutoForge/datasets/LabelsClasses.py`). The example reimplements it
  with stricter checks. The Zenodo schema exists in neither package.
- The prior normalization exists four times: in training
  (`build_prior_vector` in ml-based-centroiding, with torch), in C++, in the
  Python example through the wrapper, and as an inline copy in
  `examples/model_qualification/vision_model_preparation_and_metrics.py` of
  the model-qualification branch.
- The upgrade plan already states that Python work belongs in pyTorchAutoForge.

## Requirements for pyTorchAutoForge work

### Ownership

The split recorded in the
[decision record](model_export_and_python_consolidation_plan.md#decision-record)
stays:

- pyTorchAutoForge owns PyTorch and TorchScript loading, generic export from
  PyTorch to ONNX, and its own TensorRT exporter API.
- ml-based-centroiding owns the exact architecture of the centroiding models
  and the numerical equivalence checks between PyTorch, ONNX and TensorRT.
- This repository starts from ONNX: conversion to TensorRT with `trtexec`,
  runtime loading and inference. It does not import pyTorchAutoForge's
  TensorRT exporter.

### Import and install

- The modules this repository imports (labels, prior normalization) load with
  numpy and PyYAML only. Importing them must not load torch, torchvision,
  kornia, cv2, scikit-learn, pandas or matplotlib. A test runs the import in a
  subprocess and checks `sys.modules`.
- `from pyTorchAutoForge.datasets import X` keeps working for training code.
  Make `datasets/__init__.py` lazy instead of removing names.
- Declare PyYAML as a dependency. The labels code uses it and it is not
  declared today.
- On the Jetson (aarch64, JetPack 6) torch and OpenCV come from NVIDIA builds.
  A dependency that installs a PyPI torch, `opencv-python` or
  `opencv-python-headless` replaces them. Until the dependency split of step
  4, this repository installs pyTorchAutoForge with
  `pip install --no-deps pyTorchAutoForge numpy PyYAML`, so the moved modules
  may not need anything else at runtime.
- Python 3.12 is the version used on the Jetson.

### Label files

One YAML file per image, named `<image stem>.yaml` or `<image stem>.yml`;
both present is an error. The deploy example takes the directory from `--labels`
and never searches for it: matching by stem in a wrong directory gives
plausible values without an error.

| Dataset | Section | Field | Unit |
|---|---|---|---|
| Zenodo | `image_labels` | `phase_angle_rad` | rad |
| Zenodo | `image_labels` | `sun_direction_angle_in_C_rad` | rad |
| Zenodo | `image_labels` | `target_reference_radius_m` | m |
| Zenodo | `image_labels` | `centre_of_figure_px`, `centre_of_brightness_px` | `[x, y]`, source image pixels |
| ABRAM | `auxiliary` | `dPhaseAngleInDeg` | deg |
| ABRAM | `auxiliary` | `dLightDirectionRadAngleFromX` | rad |
| ABRAM | `geometric` | `dObjectReferenceSize` | m, radius (see owner answers) |
| ABRAM | `geometric` | `dCentreOfFigure`, `dCentreOfBrightness` | `[x, y]`, source image pixels |

A document with `image_labels` is Zenodo; any other document is read as
ABRAM.

Reading rules:

- A missing section or a missing required field is an error that names the
  field and the file. No defaults: today `LabelsContainer.from_dict` fills
  missing fields with defaults (phase -1.0 deg, size 0.0).
- A number must be a finite int or float. YAML booleans are rejected, because
  `bool` is a subclass of `int` in Python. A point is a list of two finite
  numbers; an absent point means no truth for that frame.
- The prior fields are required when a FiLM model runs. A Plain run reads
  only the optional truth (the two centres), and a frame without a label file
  has no truth.

### FiLM prior

The prior is a float32 row of shape `[1, 3]`:

1. phase angle in rad (ABRAM degrees are converted)
2. Sun direction angle in rad
3. reference radius in m, normalized with
   `NormalizeLogFixedBounds(radius, 1e2, 1e7, 0.85)`

`NormalizeLogFixedBounds(value, min, max, gamma)` in
`src/inference/task_adapters.cpp`:

- rejects non-finite arguments, `value <= 0`, `min <= 0`, `max <= min` and
  `gamma <= 0`
- clips `value` to `[min, max]`
- computes `t = (ln value - ln min) / (ln max - ln min)`; when
  `max - min < min` it uses `log1p((value - min) / min) / log1p((max - min) / min)`
  instead, because nearby bounds can round to the same logarithm
- returns `clamp(t, 0, 1) ** gamma`

Reference values with bounds 1e2 and 1e7 and exponent 0.85, computed in
double:

| Radius (m) | Normalized |
|---|---|
| 50 | 0 (clipped) |
| 1e2 | 0 |
| 161.915 | 0.0673762072 |
| 1320 | 0.2804787311 |
| 31622.776601683792 | 0.5547847360 |
| 1e7 | 1 |
| 2e7 | 1 (clipped) |

This repository computes in double and rounds once to float32. Training
computes in float32. The two differ by at most 1.2e-7 over [50, 2e7] m, so a
comparison test needs a tolerance of about 2e-7.

### Image preprocessing

The deploy examples prepare the image input like this. Training must keep the
same rule, and a change must change both sides:

- one grayscale channel; color and palette images go through Pillow's `L`
  conversion
- 8-bit samples are scaled by 1/255 and unsigned 16-bit samples by 1/65535;
  floating-point images and integer samples outside [0, 65535] are rejected
- bilinear resize to the model's height and width (see the related issues
  below for the downscale mismatch)
- float32 tensor `[1, 1, H, W]`

pyTorchAutoForge applies the same 1/255 and 1/65535 rule in
`DatasetClasses.py` (`_load_image`, `_scale_image`), with the OpenCV decoder.

### Exported centroiding models

The runtime checks the model contract before the first frame
(`_select_image_and_prior_inputs`, `_image_input_size` and `decode_centroid`
in `examples/centroiding_models/run_centroiding.py`). An export must produce:

- a `.ptafmodel` manifest with `task` set to `centroiding`
  (`schemas/ptafmodel.schema.json`,
  [manifest contract](ptafmodel_manifest_schema.md))
- Plain: one input and one output. FiLM: two inputs and one or two outputs.
- input 0, the image: float32 `[N, 1, H, W]` with `N` equal to 1 or dynamic
  and concrete `H` and `W`
- input 1, the FiLM prior: float32 `[1, 3]` or `[-1, 3]`. Inputs are taken by
  position, so the image must be the first input.
- the centroid output: float32 `[1, 2]` holding `(x, y)` normalized by the
  input width and height. The runtime maps `x_px = x * W` and `y_px = y * H`,
  with no half-pixel offset.
- FiLM outputs are looked up by name: `prediction` is required and
  `centre_of_brightness`, with the same layout, is optional. A Plain model's
  single output may have any name.
- The current Plain checkpoint is exported with input `image`, output
  `prediction` and opset 11 (decision record).

### Frame order

This repository orders frames by natural filename order (`frame2` before
`frame10`). `FetchDatasetPaths` in pyTorchAutoForge sorts lexically. Both
agree on zero-padded names. A new listing function used for evaluation
should use natural order or require zero-padded names.

### Naming

- The deploy Python package is `autoforge_deploy`. This repository's
  examples import it as `taf_deploy`.
- Do not abbreviate the deploy package as `ptaf`; that name refers to
  pyTorchAutoForge.

## What blocks a minimal install today

Measured on the Jetson Orin Nano (Python 3.12, aarch64) with pyTorchAutoForge
at `fae82b4`:

| Import | Time | Heavy packages loaded |
|---|---|---|
| `pyTorchAutoForge` | 0.16 s | none (lazy) |
| `pyTorchAutoForge.datasets.LabelsClasses` | 10 to 11.5 s | torch, torchvision, kornia, scikit-learn, scipy, pandas, matplotlib, cv2 |
| `LabelsClasses.py` alone, kornia blocked | 0.2 s | none |

- `datasets/__init__.py` imports `DataloaderIndex`, `AugmentationsBaseClasses`,
  `DatasetClasses` and `ImagesAugmentation` eagerly.
- `LabelsClasses.py` imports `kornia.constants.DataKey` and never uses it. That
  import alone costs 2.7 s.
- `pip install pyTorchAutoForge` on aarch64 still installs a PyPI torch,
  because kornia requires it. It also installs a CPU onnxruntime,
  `opencv-python-headless` (through albumentations), mlflow, optuna, pytest
  and mypy.

## Steps

1. pyTorchAutoForge, without breaking current users:
   - make `datasets/__init__.py` import lazily, like `api/__init__.py`
   - remove the unused kornia import from `LabelsClasses.py`
   - add `dCentreOfBrightness` to the ABRAM labels and add a Zenodo label
     container with the fields in the table above
   - add a strict loader following the reading rules above
   - add a numpy `NormalizeLogFixedBounds` with the same checks and the same
     `log1p` branch as the C++ function, and the FiLM bounds as named constants
   - tests: the reference table, both label schemas, and the subprocess import
     check
2. This repository, in a follow-up series:
   - import the labels and the prior from pyTorchAutoForge in the Python
     example and delete the duplicated code in `image_sequence.py` (about 60
     lines net)
   - add the install line to `examples/centroiding_models/README.md`
   - guard the label and FiLM tests with
     `pytest.importorskip("pyTorchAutoForge.datasets.LabelsClasses")`, and
     require the package in the Jetson acceptance run
   - keep the `NormalizeLogFixedBounds` wrapper for one test that compares the
     native and pyTorchAutoForge results on a log grid
   - add 1320 and 31622.776601683792 to the C++ reference test
3. Optional: check `build_prior_vector` of ml-based-centroiding against the
   reference table, and switch the model-qualification example to the
   pyTorchAutoForge reader.
4. Later, as its own minor release of pyTorchAutoForge: move the heavy
   dependencies into extras (core numpy and PyYAML; `train`, `optim`,
   `tracking`, `export`, `analysis`, `spiking`, `dev`; `all` lists the
   others). Plain `pip install pyTorchAutoForge` then stops installing the
   training packages, so `conda_install.sh`, its README and
   `ml-based-centroiding/lib/install_ptaf.sh` must install `.[all]`. Then drop
   `--no-deps` from this repository's README.

## Related issues found during the review

These are separate changes in this repository:

- 16-bit images: the C++ runner decodes with `IMREAD_GRAYSCALE` and MATLAB
  uses `im2uint8`, so both reduce 16-bit frames to 8 bits. Python and training
  keep 16 bits and scale by 1/65535.
- Downscaling: Pillow BILINEAR (Python) filters on downscale and OpenCV
  `INTER_LINEAR` (C++, and MATLAB without antialiasing) does not. On a random
  64x64 uint8 image shrunk to 16x16 they differ by up to 80 levels (mean 26).
  Enlarging differs by at most 1 level. The published 256x256 models need no
  resize.

## Owner answers, 2026-12-08

The owner recalled these answers; nobody has checked them in the training code
yet:

- The Zenodo `target_reference_radius_m` and the ABRAM `dObjectReferenceSize`
  are both a radius in metres. The comment of `PTAF_Datakey.REFERENCE_SIZE` in
  `LabelsClasses.py` still says "diameter or radius"; correct it when the ABRAM
  labels get strict reading.
- Training normalized the centroid labels as `x / W` and `y / H`. No pixel
  centre convention (half-pixel offset) was fixed when the current models were
  trained. The runtime uses the same mapping. Fix one convention before
  training new models and state it in the model contract.

Check both in ml-based-centroiding and in `DatasetClasses.py` during step 1.
