# Centroiding models

These demos accept an ordinary image file or a directory of images and run
independent, batch-one inference through `CModelFacade`. The model receives one
float32 image tensor `[1,1,H,W]` and produces normalized `[x,y]` in `[1,2]`.
The Python example also supports FiLM models with an image and a prior-vector input.
The word `plain` remains in architecture and checkpoint identifiers.

## Native application

Install torchAutoForge-deploy with `autoforge_deploy_ENABLE_IMAGE_SUPPORT=ON` and
`autoforge_deploy_ENABLE_INFERENCE_OUTPUT=ON`; see the
[utility build instructions](../../doc/image_and_inference_output.md).
Configure this standalone application with OpenCV and Catch2 v3 available
(or disable native tests with `-DBUILD_TESTING=OFF`):

```bash
cmake -S examples/centroiding_models -B build-centroiding \
  -DCMAKE_PREFIX_PATH=/path/to/autoforge_deploy/install
cmake --build build-centroiding --parallel

build-centroiding/run_centroiding model.ptafmodel image.png
build-centroiding/run_centroiding model.ptafmodel frames/ --output results/
build-centroiding/run_centroiding model.ptafmodel frames/ --output results/ --overlays
```

With the external plain checkpoint present at the manifest's configured path,
the tracked fixture can be used directly:

```bash
build-centroiding/run_centroiding \
  examples/model_configs/ml_based_centroiding_plain.ptafmodel \
  examples/centroiding_models/test_data/bright_ellipse_320x240.png
```

Expected console fields include `task=centroiding`, `image_size=[320,240]`,
`output_shape=[1,2]`, `inference_ms`, and the decoded coordinate fields. Coordinate
values depend on the model; the fixture does not define an accuracy expectation.

The native CLI loads `.ptafmodel` manifests through facade dispatch and also
accepts raw `.onnx` artifacts. Runtime overrides are `--targets`,
`--device`, `--intra-op-threads`, `--inter-op-threads`, and `--no-fallback`.
The native executable writes disk reports through the library's report writer.
Image operations belong to the optional
`autoforge_deploy::images` component; RapidJSON is private to
`autoforge_deploy::inference_output`. TCLAP remains an application dependency.
The compiled `centroiding_adapter` owns preprocessing and coordinate interpretation.

## Python and MATLAB

Use an environment containing the generated `autoforge_deploy` Python wrapper,
NumPy, and Pillow. For disk reports and overlays, build the wrapper with
`autoforge_deploy_ENABLE_INFERENCE_OUTPUT=ON`. The console-only command also
works with the component disabled.

```bash
python examples/centroiding_models/run_centroiding.py model.ptafmodel frames/
python examples/centroiding_models/run_centroiding.py model.ptafmodel frames/ \
  --output results-python/ --overlays
```

With the generated MATLAB wrapper and Image Processing Toolbox on the MATLAB path:

```matlab
addpath('examples/centroiding_models');
stRun = RunCentroidingFacadeDemo("model.ptafmodel", "frames", ...
    strOutputPath="results-matlab", bOverlays=true, strTarget="cpu");
```

MATLAB output publication requires its JVM for canonical paths and atomic file
replacement. MATLAB returns the report-shaped run struct for either input mode.
Its `frames` cell array retains compact frame records. Python uses the native report
writer.

## Python priors and labels

For FiLM, install PyYAML and put one `.yaml` or `.yml` file per selected frame
in a labels directory, using the image stem as the file stem. FiLM needs
`--labels` with that directory; the CLI does not search for labels. Two label
files with the same selected stem are ambiguous and cause an error.

For `dataset/images/frame2.png`, a Zenodo record in `dataset/labels/frame2.yaml`
uses this layout:

```yaml
image_labels:
  phase_angle_rad: 0.42
  sun_direction_angle_in_C_rad: -0.31
  target_reference_radius_m: 1320.0
  centre_of_figure_px: [160.0, 120.0]
  centre_of_brightness_px: [164.0, 118.0]
```

The same run accepts an ABRAM record with the following fields.

```yaml
auxiliary:
  dPhaseAngleInDeg: 24.0
  dLightDirectionRadAngleFromX: -0.31
geometric:
  dObjectReferenceSize: 1320.0
  dCentreOfFigure: [160.0, 120.0]
  dCentreOfBrightness: [164.0, 118.0]
```

```bash
python examples/centroiding_models/run_centroiding.py film.ptafmodel dataset/ \
  --labels dataset/labels/ --output results-film/
```

The FiLM model receives one image and a float32 `[1,3]` row containing phase in
radians, sun direction in radians, and log-normalized reference radius. The
radius bounds are 100 and 10,000,000 metres, with exponent 0.85. The CLI uses the
`prediction` output and includes the named `centre_of_brightness` when present.
ABRAM phase is converted from degrees to radians. Sun direction is already in
radians in both datasets. A missing FiLM label fails its frame and leaves the
completed prefix in the report.

Truth coordinates are optional original-image pixel pairs. Python adds
`ground_truth_cof_px` and `ground_truth_cob_px` for supplied points and
`cof_error_px` or `cob_error_px` when the corresponding prediction exists.
Each error is the Euclidean distance in pixels. All values used by the demo
must be finite. Plain runs without labels or PyYAML. Use `--labels` with Plain
to read optional truth, including directories with labels for only some frames.
Plain accepts truth-only records without phase, sun direction or radius.

## Selection, image processing, and coordinates

Directory selection is non-recursive and accepts regular `.png`, `.jpg`, `.jpeg`,
`.bmp`, `.tif`, and `.tiff` files, case-insensitively. Explicit single-file inputs
retain the corresponding decoder's supported formats. Empty selections fail.
The selected filenames are fixed before output creation. In Python, a dataset root with
no directly selected images is searched in `images/`.

Filenames use natural ordering: ASCII digit runs compare by numeric value without
integer conversion, other characters compare case-sensitively by Unicode code
point, and equal natural keys compare by the complete original filename.
For example, `frame02.png`, `frame2.png`, `frame10.png` occur in that order.
Filenames must be valid Unicode; numeric sorting does not change frame contents.

The model is loaded once. Python converts each image to grayscale with Pillow, resizes it
bilinearly to the model extent and sends a float32 NCHW tensor. Eight-bit input scales by
`1/255`. Unsigned 16-bit grayscale resizes in float and scales by `1/65535`. Floating-point
images fail because their intensity range is not defined. The native and MATLAB demos use
their own 8-bit preprocessing.

Coordinates have their origin at the upper-left image boundary, with x rightward
and y downward. Normalized coordinates multiply width and height, not width-minus-one
or height-minus-one. Thus `(0.5,0.5)` maps to `(160,120)` for a 320-by-240 image.
A prediction lies inside the image when `0 <= x < width` and `0 <= y < height`.
Normalized 1 is outside the corresponding upper boundary. Finite predictions
outside the image are retained; invalid shapes and non-finite outputs fail.

Overlays are disabled by default. `--overlays` requires `--output`; overlays are
original-resolution PNG files named `overlays/000000_<source-stem>.png`.
Contrasting crosshair strokes are drawn at the predicted location and clipped to
the image. A fully off-image crosshair is invisible. Image pixels outside the
strokes retain their appearance, and recorded coordinates are never clamped.
PNG overlays support unsigned 8-bit and 16-bit samples; unsupported sample types
fail explicitly instead of silently reducing their range.

## Reports and failures

Without `--output`, predictions appear through the existing console fields, with
frame index, source filename, and `inference_ms` added. With output enabled,
`predictions.json` contains:

- `schema_version: 1`, `status: complete|incomplete`, and the requested model path;
- resolved model/config paths, role, requested runtime settings, backend description,
  declarative pipeline names, and input/output tensor metadata;
- actual preprocessing, input path/kind, selection count, and ordering;
- an ordered `frames` array containing index, relative source filename, original
  dimensions, raw output name/shape/values, normalized/model/image coordinates,
  `inside_image`, inference duration, and relative overlay path or null.

The native and Python reports use the serialized contract under `model`. Runtime backend,
artifact, and target priority entries are names. Tensor descriptors include
`location`. The backend description identifies the loaded backend.
MATLAB reports use integer backend and artifact fields and a null
`execution_target_priority`.
Native JPEG overlays follow the inference decoder's EXIF orientation handling;
Python and MATLAB retain their existing image-decoding conventions.

`inference_ms` measures the facade inference call, including facade/wrapper overhead.
Model loading, preprocessing, overlay generation, and report IO are excluded.
The first frame may include runtime initialization effects; it is not discarded.

Output must be a new directory or an existing empty directory. Nonempty output
locations fail without overwriting prior results. Output cannot equal or contain
the input location. A child output directory is permitted because selection is
fixed and non-recursive. Use a separate empty destination for each language/run.

An initial valid incomplete report is written before loading the model. On a
caught failure, processing stops and publication retains completed frame records
with error stage, frame index/source, and message. When overlays are requested,
a frame is recorded after its overlay is written. Native and Python reports retain
the loaded contract even if the model fails the centroiding contract check. Model, metadata,
and overlay-directory errors have a null frame index and source. The native CLI
exits with 2 for failures after loading and with 1 for invalid arguments. Python
exits with 1 on failure. If its wrapper lacks the report component, Python rejects
`--output` before model loading or output directory creation.
Reports are replaced atomically on the same filesystem. Unsupported atomic
replacement fails explicitly.
Native and Python demos spool records to disk. MATLAB retains compact return
records and also spools completed frames. On publication failure, the prior
incomplete report and diagnostic files remain in the output directory.
Abrupt termination and concurrent writers to the same output directory are outside
the supported recovery contract.

## Validation

Native and wrapper sequence checks have passed on Linux; the development tracker
records their scope and evidence. Successful plumbing tests do not establish model
accuracy on arbitrary synthetic blobs or unverified dataset labels.

To repeat the checks, run the native CTest suite, Python sequence tests, MATLAB
sequence checks, and the available real ONNX model. Native tests can use
`PTAFDEPLOY_PLAIN_CENTROIDING_ONNX` for the external plain checkpoint.

```bash
ctest --test-dir build-centroiding --output-on-failure
ctest --test-dir build -R python_centroiding_sequence --output-on-failure
```

The separate `testFilmCentroidingOnnx.cpp` regression test exercises an external
FiLM artifact with `image` and `prior_vector` inputs and `prediction` and
`centre_of_brightness` outputs. The native demo accepts image-only models.
Set `PTAFDEPLOY_FILM_CENTROIDING_ONNX` to the compatible ONNX artifact and run:

```bash
export PTAFDEPLOY_FILM_CENTROIDING_ONNX="$PWD/models/onnx/best_model_film_20260305_155227_0.onnx"
ctest --test-dir build -R '^film_centroiding_onnx_' --output-on-failure
```

An unset artifact path skips the external-model test; an explicitly invalid path
fails. The CUDA test skips when the provider is unavailable. Model loading or
inference errors are test failures. Synthetic illumination checks tensor contracts
and finite outputs; it does not establish learned centroid accuracy.

In MATLAB, add the demo directory to the path and run
`runtests("examples/centroiding_models/test/TestCentroidingSequence.m")`.

The primary image targets are the COSMICA Itokawa simulator outputs. Select and
record the intended run under `cosmica-simulator/output_images/images` or
`output_images_ID0`. Supplementary cases come from ml-based-centroiding evaluation
sets and OPERATIVE directories under `$DATASETS`. The user will provide another
folder later. Keep datasets unchanged and generated reports outside source control.
Record model/runtime/image provenance and first-frame versus aggregate timing.
Report coordinate errors only when the label definition and coordinate convention
have been verified.

The utility-refactor validation ran the native, Python, and MATLAB sequence tests
and six real images per language. The development tracker records checkpoint and
input provenance, installation checks, observed cross-language differences, and
remaining campaign limits. These checks do not establish centroiding accuracy.

### Python and MATLAB runtime selection

Python accepts raw `.onnx`, `.engine`, and `.plan` artifacts and `--device N`.
`--target cpu|cuda|tensorrt` changes the requested priority and disables session
fallback. `tensorrt` requests TensorRT, CUDA, and CPU in that order.

An explicit MATLAB `strTarget` intentionally replaces
the manifest runtime policy with defaults, selects that target, and disables
fallback. Without an explicit device, this target override uses device zero.
It does not retain manifest thread counts, profiling, or backend selection.

A device-only option (`--device N` or `ui32DeviceId`) changes just the device
in the manifest runtime, or in the runtime defaults for a raw artifact.
Omitting both options preserves the manifest policy or raw-artifact defaults.
MATLAB accepts an empty device value for omission and rejects nonscalar values.
The native centroiding CLI retains its existing field-by-field merge policy.
