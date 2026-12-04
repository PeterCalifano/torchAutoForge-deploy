# Native allocation limit

The inference library can refuse a native buffer request above a configured byte
limit before it allocates anything. A refused request throws `std::runtime_error`
whose message names the operation, the requested bytes and the limit, for example
`requested_bytes=20, max_allocation_bytes=16`. The loaded model stays usable: later
calls with smaller requests run normally.

The library also logs the refusal message through `CLogger` at error level.

Set the limit in a model manifest when the application has a known budget:

```json
{
  "schema_version": 1,
  "artifact_path": "model.engine",
  "task": "raw_tensor",
  "max_allocation_bytes": 268435456
}
```

This example permits at most 256 MiB per request. The same unsigned 64-bit setting is
`SRuntimeConfig.SetMaxAllocationBytes(...)` in the wrappers and
`SInferenceOptions::max_allocation_bytes` in C++. Zero, the default, sets no limit.

The limit applies to:

- owned output buffers returned by both backends, checked once the actual output
  size is known;
- for standalone TensorRT: the serialized engine file, the execution-context memory
  the engine reports, and growth of the device buffers that stage inputs and outputs.
  For data-dependent outputs, TensorRT can request more device bytes than the
  returned tensor needs. The NonZero test engine requests space for its upper bound.

It bounds each request, not the total memory of the process, the model or the vendor
runtime. It does not observe how much memory the host has available, so several
requests below the limit, caller-owned arrays and vendor allocations can still
exhaust memory. Choose the limit from the model's expected buffer sizes and leave
room for other workloads on the same device.
