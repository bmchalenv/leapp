# Quantization Results

## WBC policy artifact comparison

Date: 2026-08-19

The checked-in `examples/wbc_plain.py` policy was exported as an unquantized
FP32 ONNX baseline and then exported with:

```bash
.venv/bin/python examples/wbc_plain.py --quantization int8 fp8 nvfp4
```

The quantized export used the five trace/re-entry input examples captured by
the WBC example for calibration. NVFP4 rehydrated compatible frozen functional
linear operations into `nn.Linear` modules before ModelOpt quantization. Layers
that do not meet NVFP4's block-packing constraints remain higher precision.

| Variant | Numerical comparison | ONNX artifact size | Savings vs. FP32 |
|---|---|---:|---:|
| FP32 baseline | Reference | 224.5 KiB | — |
| INT8 | Mean absolute output error: 0.0155; mean relative error: 3.21% | 101.1 KiB | 55.0% |
| FP8 | Mean absolute output error: 0.0332; mean relative error: 11.32% | 101.1 KiB | 55.0% |
| NVFP4 | Mean absolute output error: 0.3065; mean relative error: 76.66% | 78.8 KiB | 65.0% |

### INT8 comparison method

The INT8 values above compare the original FP32 ONNX model with the INT8 ONNX
artifact over 100 deterministic synthetic WBC input sets generated with NumPy
seed `20260819`. Both models were executed with ONNX Runtime's CPU execution
provider. The comparison includes both `final_actions` and `raw_actions`.

This is a numerical-fidelity check, not a task-accuracy result. The synthetic
inputs are useful for detecting export and quantization drift, but deployment
approval should replay representative recorded robot observations and compare
task metrics such as action error, velocity tracking, stability, falls, and
reward.

FP8 and NVFP4 were compared over the same 100 samples through TensorRT's
Python API, with each quantized engine measured against an FP32 TensorRT engine
built from the original ONNX export. The API runner owns CUDA input/output
buffers directly, avoiding the unsuitable `trtexec` JSON-output path. The
NVFP4 result is a numerical-fidelity result, not an approval threshold: its
larger error requires representative-trajectory evaluation before deployment.

### Runtime observations

- The FP8 artifact built and ran with TensorRT 10.16.1 using `--stronglyTyped`.
- The NVFP4 artifact contains TensorRT `TRT_FP4DynamicQuantize` nodes after
  rehydrating compatible WBC linear layers. TensorRT 10.16.1 built and
  executed it with `--stronglyTyped` (67,112 bytes total engine weights;
  0.416 ms GPU compute time in a one-iteration smoke run).
- TensorRT 10.16.1 emits `ScaleMode is illegal` for ModelOpt's dynamic FP4
  activation Q/DQ sequence when the traced activation has only one 16-element
  block. LEAPP therefore retains those layers at higher precision; a 16-wide
  activation remains eligible when its traced shape contains at least two
  blocks, for example `2×16`.
