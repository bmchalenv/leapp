# Quantization Phase 1 Plan

## Goal

Add opt-in, per-node post-training quantization (PTQ) for ONNX exports. LEAPP
will use inputs captured during tracing as calibration samples and produce
TensorRT-ready ONNX artifacts for NVIDIA GPUs.

Phase 1 targets both Ampere and Blackwell NVIDIA platforms:

- INT8 is the portable artifact for both platforms.
- FP8 and NVFP4 are Blackwell-only variants.
- TensorRT engines are built on the target device. LEAPP does not build or run
  TensorRT engines through `InferenceManager` in this phase.

## Public API

`annotate.method()` and `annotate.output_tensors()` will accept a
`quantization` argument:

```python
@annotate.method(
    export_with="onnx",
    quantization=["int8", "fp8", "nvfp4"],
)
def policy(obs):
    return model(obs)
```

The accepted values are `"int8"`, `"fp8"`, and `"nvfp4"`. A single string is
accepted for the common INT8-only case. A settings mapping with `modes` and an
optional `mixed_precision` section is also accepted. Quantization is valid only
for ONNX exports. Requests with duplicate or unsupported modes, non-ONNX
backends, or an unavailable compatible ModelOpt installation fail with
actionable errors.

When quantization is enabled, `"int8"` is required. It remains the default
artifact, so existing YAML consumers and `InferenceManager` continue to load
an ONNX model they can execute.

## Artifacts and YAML

For a node named `policy`, LEAPP emits:

- `policy.onnx`: the portable INT8 Q/DQ ONNX artifact.
- `policy.fp8.onnx`: the Blackwell-specific FP8 artifact when requested.
- `policy.nvfp4.onnx`: the Blackwell-specific NVFP4 artifact when requested.

The normal `parameters.model_path`, checksum fields, and `backend: onnx` point
to `policy.onnx`. New `parameters.quantization_variants` metadata records each
artifact's path, checksums, mode, target (`ampere` or `blackwell`), required
ONNX opset, ModelOpt version, calibration source,
and calibration sample count.

Variants are deployment choices rather than new graph nodes: node I/O,
pipeline topology, and tensor semantics are unchanged. Runtime variant
selection belongs to a later phase.

## Export and calibration flow

1. LEAPP exports the node's base ONNX model once.
2. For each requested mode, LEAPP creates a ModelOpt calibration-data reader
   from every captured input example for that node, including cached re-entry
   examples. It preserves ONNX input names and converts tensors to CPU NumPy
   arrays.
3. LEAPP invokes ModelOpt ONNX PTQ independently for INT8 and FP8. For NVFP4,
   it rehydrates frozen FX functional-linear operations into equivalent
   `nn.Linear` modules, then uses ModelOpt's PyTorch quantization/export path.
   It preserves external input/output types and uses entropy calibration where
   calibration applies.
4. LEAPP validates and saves each requested artifact, then records metadata in
   the graph YAML.

Users should trace representative workloads and set `max_cached_io` high
enough to capture useful calibration coverage. LEAPP uses all captured samples;
it does not introduce a separate calibration-dataset callback in this phase.

ModelOpt is supplied through a `leapp[quantization]` extra backed by
`nvidia-modelopt[onnx,hf]`. LEAPP uses ModelOpt's ONNX PTQ API for INT8 and
FP8, and its PyTorch quantization/export API for NVFP4. ModelOpt may raise the
ONNX opset as necessary: INT8 and FP8 need at least opset 19, and NVFP4 needs
at least opset 23.

### Frozen TorchScript policies

TorchScript export can decompose linear layers into functional operations with
constant weight and bias tensors. Before NVFP4 export, LEAPP rehydrates those
safe constant-weight patterns into equivalent `nn.Linear` modules. This does
not change the floating-point computation; LEAPP only applies the rewrite when
the weight is two-dimensional and the optional bias has the matching output
shape. TensorRT 10.16.1 rejects ModelOpt's dynamic FP4 graph when the traced
activation has only one 16-element block, so LEAPP requires at least two such
blocks in the traced activation. Layers whose input width is not divisible by
16, whose output width is odd, dynamic-weight operations, and unsupported
patterns remain at higher precision. NVFP4 fails clearly if no eligible linear
layer remains rather than emitting a mislabeled artifact.

#### NVFP4 rehydration design

The rehydration pass runs only on the private copy of an FX `GraphModule` used
for the NVFP4 export. It never changes LEAPP's traced graph, the default INT8
artifact, the FP8 artifact, or the source model held by the caller.

For each eligible functional linear node, LEAPP:

1. Recognizes `torch.nn.functional.linear`, `torch._C._nn.linear`, and
   `aten.linear.default` calls.
2. Requires the weight and optional bias to be graph `get_attr` constants.
   Dynamic weights and biases are deliberately not rewritten.
3. Requires a two-dimensional weight with an input width divisible by 16, an
   even output width, and at least two 16-element blocks in the traced input
   activation. The last condition avoids a TensorRT 10.16.1 / ModelOpt export
   compatibility issue for graphs with only one dynamic FP4 scale value.
4. Creates a uniquely named, frozen `nn.Linear` module with exactly copied
   weight and bias values, dtype, and device.
5. Replaces the functional operation with an FX `call_module` node and
   recompiles the copied graph.

The reconstructed `nn.Linear` computes the same operation as the original
functional node: `x @ weight.T + bias`. It exists solely to provide the module
boundary ModelOpt needs to place NVFP4 quantizers. Eligible rehydrated layers
are quantized; incompatible or unsupported layers continue to execute at
higher precision in the same NVFP4 artifact.

The implementation validates this in three layers:

- Unit tests compare the floating-point outputs before and after rehydration
  with exact tolerance and verify incompatible block shapes are skipped.
- NVFP4 export checks that ModelOpt emitted TensorRT FP4 Q/DQ operators before
  accepting an artifact.
- The WBC example exercises the real frozen TorchScript policy, producing a
  mixed graph with rehydrated NVFP4-eligible layers and higher-precision
  fallback layers.

## Precision behavior

Quantization changes the internals of a node's ONNX graph, not LEAPP's graph
connections or public tensor contract.

- INT8 quantizes eligible weighted operations and calibrated activation paths.
- FP8 targets supported GEMM, MatMul, and Conv-style regions.
- NVFP4 is a more aggressive Blackwell-specific format, primarily for weights with
  block scaling and the required dynamic low-precision activation path.
- Unsupported or accuracy-sensitive operations remain at higher precision.

TensorRT decides which supported regions execute at the requested lower
precision and falls back where needed. This phase produces separate whole-model
variants; mixed precision is currently available only inside the NVFP4 variant.

### NVFP4 mixed precision

NVFP4 exports can choose FP16, FP8, or NVFP4 independently for rehydrated
linear modules. Supply a settings mapping instead of the legacy mode list:

```python
quantization={
    "modes": ["int8", "nvfp4"],
    "mixed_precision": {
        "strategy": "manual",
        "layer_formats": {
            "_leapp_rehydrated_linear_0": "fp8",
            "_leapp_rehydrated_linear_1": "nvfp4",
        },
    },
}
```

`layer_formats` is the manual per-layer selection map. Each key is a rehydrated
`nn.Linear` module name, or a shell-style glob that matches one or more such
names; each value chooses that module's precision. For example,
`"_leapp_rehydrated_linear_*": "fp8"` selects FP8 for every rehydrated linear,
while a later `"_leapp_rehydrated_linear_1": "nvfp4"` entry overrides the
second layer back to NVFP4. A pattern that matches no layers is an error.

`"manual"` accepts `"fp16"`, `"fp8"`, or `"nvfp4"` values. The rehydrated
module names are recorded in the NVFP4 variant metadata. FP16 means no ModelOpt
quantizer is applied to that module; FP8 and NVFP4 apply their respective
activation and weight quantizers. Layers not selected by `layer_formats` remain
NVFP4.

`"auto"` delegates the selection to ModelOpt AutoQuantize. It scores a
captured-input FP32-teacher reconstruction loss and selects FP16, FP8, or
NVFP4 within an effective-bit budget:

```python
quantization={
    "modes": ["int8", "nvfp4"],
    "mixed_precision": {
        "strategy": "auto",
        "effective_bits": 5.5,
        "calibration_steps": 512,
        "score_steps": 128,
    },
}
```

AutoQuantize is materially more expensive than normal PTQ. It uses the number
of captured samples available up to each requested limit; deployment use
should pair it with replay calibration and held-out trajectory evaluation.

The WBC example includes a concrete nine-variant manual sweep over its two
rehydrated hidden layers. It builds TensorRT engines and writes output-drift,
ONNX-size, and engine-size results to `results.json`:

```bash
.venv/bin/pip install tensorrt-cu12==10.16.1.11
.venv/bin/python examples/wbc_mixed_precision_sweep.py --save-path /tmp/wbc-sweep
```

## Validation and testing

- Validate the INT8 artifact with LEAPP's existing ONNX Runtime path.
- Structurally validate FP8 and NVFP4 ONNX artifacts locally. Validate TensorRT
  parsing and execution on target hardware because generic ONNX Runtime may not
  execute Blackwell-specific graphs.
- Preserve existing `compile_graph(validate=True, rtol=..., atol=...,
  strict=...)` behavior. Callers choose tolerances appropriate for each
  quantized mode; LEAPP does not silently relax them.
- Unit-test API validation, calibration input ordering and naming, ModelOpt
  invocation, artifact naming/checksums/YAML metadata, and failures using a
  mocked ModelOpt module.
- Add optional ModelOpt integration tests for INT8 and FP8. Add Blackwell-gated
  TensorRT integration tests that parse and execute FP8/NVFP4 artifacts and
  compare them with captured floating-point outputs using configured tolerances.
- Verify INT8 on Ampere and all requested variants on Blackwell.

## Deferred work

- TensorRT engine build, cache, and execution support in `InferenceManager`.
- Automatic runtime variant selection.
- DLA-specific Q/DQ placement.
- User-provided calibration datasets and callbacks.
- Quantization-aware training and Q/DQ autotuning.
