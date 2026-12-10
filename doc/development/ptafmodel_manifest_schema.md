# PTAF model manifests

A `.ptafmodel` file is a UTF-8 JSON configuration that references an ONNX or
TensorRT artifact. It contains no model weights. The authoritative schema is
[`schemas/ptafmodel.schema.json`](../../schemas/ptafmodel.schema.json).

## Contract

Schema version remains `1`. Required properties are `schema_version`,
`artifact_path`, and `task`. Legacy key-value syntax and the `role` property are
not accepted. Comments, duplicate properties, unknown properties, and invalid
values are rejected. Strings containing `#` are ordinary JSON strings.

`artifact_path` is resolved relative to the manifest directory. `task` selects
one of the existing model tasks. Public C++ facade names and enum types retain
their existing names; serialized reports and command-line task selection use
`task` and `--task`.

Optional settings retain their runtime defaults: automatic backend/artifact
selection, backend-defined execution-target priority, fallback enabled, device
zero, one intra-operation and inter-operation thread, profiling disabled,
`log_id` equal to `autoforge_deploy`, and TensorRT optimization profile zero.
Preprocessing and postprocessing default to `caller_supplied_tensors` and
`raw_model_outputs`. These labels describe an adapter contract; validation does
not execute or verify the corresponding algorithms.

`ort_tensorrt_engine_cache_path` enables engine caching for the ONNX Runtime
TensorRT provider. A relative path is resolved against the manifest directory.
Use a separate cache for each model, GPU and runtime version combination.

`ort_cuda_disable_tf32: true` turns off TF32 for the ONNX Runtime CUDA provider.
Full float32 precision can increase execution time on GPUs that support TF32.

`tensorrt_input_shapes` maps input tensor names to shapes, for example
`{"image": [1, 1, 1024, 1024]}`. The standalone TensorRT backend sets these
shapes when it loads the engine and refuses a call whose input has another
shape. The load fails when a name is not an engine input or a shape is outside
the selected optimization profile. Other backends ignore the setting.

Booleans must be JSON booleans. Execution-target priorities are nonempty arrays
of distinct `cpu`, `cuda`, or `tensorrt` strings. Numeric runtime settings are
non-negative integers representable by the native runtime API. Backend/artifact
combinations must agree with each other and with recognized artifact extensions.

## Example

```json
{
  "schema_version": 1,
  "artifact_path": "models/model.onnx",
  "task": "centroiding",
  "execution_target_priority": ["cpu"],
  "allow_fallback": false
}
```

## Native validation

`ValidatePtafModelConfig(path)` validates a file without loading a model.
`ValidatePtafModelJson(json, path)` validates in-memory text using `path` for
relative artifact resolution and diagnostics. Passing `true` as the second
argument to `ValidatePtafModelConfig` additionally requires an existing regular
artifact file with a supported extension. It does not verify the model contents.
Model loading separately checks providers, tensor metadata, and runtime support.

Validation reports JSON byte offsets or invalid property/schema paths. Duplicate
properties and NUL bytes are rejected to prevent ambiguous parsing or truncated
paths. The compiled schema is shared across calls; each call owns its document
and validator. Validation runs during configuration loading, not inference.

`SerializeModelContractJson(contract)` returns the contract as JSON in C++, Python and MATLAB.
`runtime` records the loading configuration using manifest names, including `"auto"`.
`backend_detail` describes the backend that was loaded.

The schema is embedded in the core library and installed under
`share/autoforge_deploy/schemas`. Validation requires no network access, OpenCV,
or optional inference-output component. `GetPtafModelSchemaJson()` returns the
embedded schema for editors and creation tools.

See [manifest creation tools](ptafmodel_tools.md) for command-line and interactive
creation, including overwrite protection and defaults.

Automatic generation during model export will be implemented in PTAF. Exporters
must supply task and preprocessing information explicitly when it is not known;
tensor shapes alone do not establish those semantics.
