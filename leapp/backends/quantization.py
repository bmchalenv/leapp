#
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
"""Optional ModelOpt integration for TensorRT-oriented ONNX quantization."""

from __future__ import annotations

import copy
from importlib import metadata
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import torch
import torch.fx
import torch.nn.functional as F
from onnxruntime.quantization import CalibrationDataReader


_SUPPORTED_MODES = ("int8", "fp8", "nvfp4")
_BLACKWELL_ONLY_MODES = frozenset(("fp8", "nvfp4"))
_MIN_OPSET = {"int8": 19, "fp8": 19, "nvfp4": 23}


def normalize_quantization_modes(value: str | Sequence[str] | None) -> tuple[str, ...]:
    """Validate the public quantization setting and return stable modes."""
    if value is None:
        return ()
    if isinstance(value, str):
        modes = (value,)
    elif isinstance(value, Sequence):
        modes = tuple(value)
    else:
        raise TypeError(
            "quantization must be a mode string or a sequence of mode strings; "
            f"got {type(value).__name__}."
        )

    if not modes:
        raise ValueError("quantization must not be an empty sequence.")
    if any(not isinstance(mode, str) for mode in modes):
        raise TypeError("quantization modes must be strings.")
    unknown = sorted(set(modes) - set(_SUPPORTED_MODES))
    if unknown:
        raise ValueError(
            f"Unsupported quantization mode(s): {unknown}. "
            f"Supported modes: {list(_SUPPORTED_MODES)}."
        )
    if len(set(modes)) != len(modes):
        raise ValueError("quantization modes must not contain duplicates.")
    if "int8" not in modes:
        raise ValueError(
            "quantization must include 'int8' so LEAPP can retain a portable "
            "default ONNX artifact."
        )
    return modes


class CapturedInputReader(CalibrationDataReader):
    """ModelOpt-compatible calibration reader over LEAPP's captured inputs."""

    def __init__(self, node_context):
        if not node_context.inputs:
            raise ValueError(
                f"Cannot calibrate quantized node '{node_context.name}' without ONNX inputs."
            )

        examples = [[desc.value for desc in node_context.inputs]]
        for cache_idx in range(node_context._cache_write_idx):
            examples.append([
                desc.cached_values[cache_idx] for desc in node_context.inputs
            ])

        self._samples = [
            {
                desc.name: self._as_numpy(value, node_context.name, desc.name)
                for desc, value in zip(node_context.inputs, values)
            }
            for values in examples
        ]
        self._index = 0

    @staticmethod
    def _as_numpy(value, node_name: str, input_name: str) -> np.ndarray:
        if isinstance(value, torch.Tensor):
            return value.detach().cpu().contiguous().numpy().copy()
        if isinstance(value, np.ndarray):
            return np.ascontiguousarray(value).copy()
        raise TypeError(
            f"Cannot use {type(value).__name__} input '{input_name}' from node "
            f"'{node_name}' for ModelOpt calibration; expected torch.Tensor or numpy.ndarray."
        )

    @property
    def sample_count(self) -> int:
        return len(self._samples)

    def get_next(self):
        if self._index >= len(self._samples):
            return None
        sample = self._samples[self._index]
        self._index += 1
        return sample

    def rewind(self):
        self._index = 0

    def get_first(self):
        return self._samples[0] if self._samples else None


def get_modelopt_quantize():
    """Load the optional ModelOpt dependency only for opted-in exports."""
    try:
        from modelopt.onnx.quantization import quantize
    except ImportError as exc:
        raise ImportError(
            "ONNX quantization requires the optional ModelOpt dependency. "
            "Install it with `pip install 'leapp[quantization]'`."
        ) from exc
    return quantize


def modelopt_version() -> str:
    try:
        return metadata.version("nvidia-modelopt")
    except metadata.PackageNotFoundError:
        return "unknown"


def _resolve_get_attr(module: torch.nn.Module, target: str) -> object:
    value = module
    for name in target.split("."):
        value = getattr(value, name)
    return value


def _is_functional_linear(node: torch.fx.Node) -> bool:
    if node.op != "call_function":
        return False
    return node.target in {
        F.linear,
        torch._C._nn.linear,
        torch.ops.aten.linear.default,
    }


def rehydrate_frozen_linear_modules(
    module: torch.nn.Module, *, input_feature_multiple: int | None = None,
    example_inputs: Sequence[torch.Tensor] | None = None,
    min_activation_blocks: int | None = None,
) -> int:
    """Replace frozen FX functional linear calls with equivalent ``nn.Linear`` modules.

    This is intentionally limited to constant weight/bias values captured with
    ``get_attr``. Dynamic-weight linear operations retain their original graph
    form because converting them would change their behavior. An optional input
    feature multiple leaves unsupported layers in their original higher-
    precision form. ``min_activation_blocks`` uses the supplied traced example
    inputs to retain layers with too few dynamic FP4 blocks at higher precision.
    """
    if not isinstance(module, torch.fx.GraphModule):
        return 0

    if min_activation_blocks is not None:
        if example_inputs is None:
            raise ValueError(
                "example_inputs are required when min_activation_blocks is set."
            )
        from torch.fx.passes.shape_prop import ShapeProp

        ShapeProp(module).propagate(*example_inputs)

    graph = module.graph
    rewritten = 0
    for node in list(graph.nodes):
        if not _is_functional_linear(node) or len(node.args) < 2:
            continue
        weight_node = node.args[1]
        bias_node = node.args[2] if len(node.args) > 2 else None
        if not isinstance(weight_node, torch.fx.Node) or weight_node.op != "get_attr":
            continue
        if bias_node is not None and (
                not isinstance(bias_node, torch.fx.Node) or bias_node.op != "get_attr"):
            continue

        weight = _resolve_get_attr(module, weight_node.target)
        bias = _resolve_get_attr(module, bias_node.target) if bias_node is not None else None
        if not isinstance(weight, torch.Tensor) or weight.ndim != 2:
            continue
        if input_feature_multiple and weight.shape[1] % input_feature_multiple:
            continue
        if input_feature_multiple and weight.shape[0] % 2:
            continue
        if min_activation_blocks is not None:
            input_node = node.args[0]
            tensor_meta = (
                input_node.meta.get("tensor_meta")
                if isinstance(input_node, torch.fx.Node) else None
            )
            shape = getattr(tensor_meta, "shape", None)
            if shape is None:
                continue
            block_count = 1
            for dimension in shape:
                block_count *= int(dimension)
            if block_count // 16 < min_activation_blocks:
                continue
        if bias is not None and (
                not isinstance(bias, torch.Tensor) or bias.shape != (weight.shape[0],)):
            continue

        name = f"_leapp_rehydrated_linear_{rewritten}"
        linear = torch.nn.Linear(
            weight.shape[1], weight.shape[0], bias=bias is not None,
            device=weight.device, dtype=weight.dtype,
        )
        with torch.no_grad():
            linear.weight.copy_(weight)
            if bias is not None:
                linear.bias.copy_(bias)
        linear.requires_grad_(False)
        module.add_module(name, linear)

        with graph.inserting_before(node):
            replacement = graph.call_module(name, args=(node.args[0],))
        node.replace_all_uses_with(replacement)
        graph.erase_node(node)
        rewritten += 1

    if rewritten:
        graph.lint()
        module.recompile()
    return rewritten


def _align_nvfp4_gemm_biases(onnx_model) -> None:
    """Cast FP32 GEMM biases to ModelOpt's FP16 NVFP4 GEMM precision.

    ``NVFP4QuantExporter`` inserts FP16 casts for the first two Gemm operands
    after packing weights, but Gemm's optional bias input remains FP32. TensorRT
    requires all three operands to have the same type in a strongly typed graph.
    """
    import onnx

    initializer_types = {
        initializer.name: initializer.data_type
        for initializer in onnx_model.graph.initializer
    }
    rewritten_nodes = []
    for node in onnx_model.graph.node:
        if (
            node.op_type != "Gemm"
            or len(node.input) != 3
            or not any(input_name.endswith("_f16") for input_name in node.input[:2])
            or initializer_types.get(node.input[2]) != onnx.TensorProto.FLOAT
        ):
            rewritten_nodes.append(node)
            continue
        bias_name = node.input[2]
        cast_name = f"{node.output[0]}_bias_f16"
        rewritten_nodes.append(
            onnx.helper.make_node(
                "Cast",
                inputs=[bias_name],
                outputs=[cast_name],
                to=onnx.TensorProto.FLOAT16,
                name=f"{node.name}_bias_to_f16",
            )
        )
        node.input[2] = cast_name
        rewritten_nodes.append(node)
    onnx_model.graph.ClearField("node")
    onnx_model.graph.node.extend(rewritten_nodes)


def _align_nvfp4_gemm_inputs(onnx_model) -> None:
    """Restore FP32 at NVFP4-to-FP32 Gemm boundaries.

    A rehydrated NVFP4 linear emits FP16 after ModelOpt's packed-weight
    post-processing. Frozen functional linear layers that remain FP32 therefore
    need an explicit boundary cast before TensorRT's strongly typed Gemm.
    """
    import onnx

    initializer_types = {
        initializer.name: initializer.data_type
        for initializer in onnx_model.graph.initializer
    }
    rewritten_nodes = []
    for node in onnx_model.graph.node:
        if (
            node.op_type != "Gemm"
            or len(node.input) < 2
            or initializer_types.get(node.input[1]) != onnx.TensorProto.FLOAT
        ):
            rewritten_nodes.append(node)
            continue
        input_name = node.input[0]
        cast_name = f"{node.output[0]}_input_f32"
        rewritten_nodes.append(
            onnx.helper.make_node(
                "Cast",
                inputs=[input_name],
                outputs=[cast_name],
                to=onnx.TensorProto.FLOAT,
                name=f"{node.name}_input_to_f32",
            )
        )
        node.input[0] = cast_name
        rewritten_nodes.append(node)
    onnx_model.graph.ClearField("node")
    onnx_model.graph.node.extend(rewritten_nodes)


def export_nvfp4_from_module(node_context, module: torch.nn.Module,
                             output_path: str) -> None:
    """Create a Blackwell NVFP4 ONNX artifact through ModelOpt's PyTorch path.

    ModelOpt's public ONNX PTQ entry point does not generate NVFP4 graphs. Its
    PyTorch quantizer emits the TensorRT FP4 Q/DQ operators required by the
    ONNX exporter, so this path intentionally starts from LEAPP's reconstructed
    node module rather than the already-exported ONNX file.
    """
    if not torch.cuda.is_available():
        raise RuntimeError(
            "NVFP4 export requires a CUDA-capable GPU because ModelOpt's "
            "NVFP4 quantizer is a Blackwell deployment path."
        )
    try:
        import onnx
        from modelopt.onnx.export import NVFP4QuantExporter
        import modelopt.torch.quantization as mtq
        from modelopt.torch.quantization.export_onnx import (
            configure_linear_module_onnx_quantizers,
        )
    except ImportError as exc:
        raise ImportError(
            "NVFP4 export requires ModelOpt's PyTorch integration. Install it "
            "with `pip install 'leapp[quantization]'`."
        ) from exc

    device = torch.device("cuda")
    quantized_module = copy.deepcopy(module).eval().to(device)
    reader = CapturedInputReader(node_context)
    example_inputs = tuple(
        description.value.detach().clone().to(device)
        if isinstance(description.value, torch.Tensor)
        else torch.from_numpy(description.value).to(device)
        for description in node_context.inputs
    )
    rehydrate_frozen_linear_modules(
        quantized_module,
        input_feature_multiple=16,
        example_inputs=example_inputs,
        min_activation_blocks=2,
    )

    def calibration_loop(model):
        reader.rewind()
        with torch.inference_mode():
            while (sample := reader.get_next()) is not None:
                inputs = tuple(
                    torch.from_numpy(sample[description.name]).to(device)
                    for description in node_context.inputs
                )
                model(*inputs)

    mtq.quantize(quantized_module, mtq.NVFP4_DEFAULT_CFG, calibration_loop)

    with torch.inference_mode(), configure_linear_module_onnx_quantizers(
            quantized_module):
        torch.onnx.export(
            quantized_module,
            example_inputs,
            output_path,
            input_names=[description.name for description in node_context.inputs],
            output_names=[description.name for description in node_context.outputs],
            opset_version=23,
            dynamo=False,
        )

    # ModelOpt emits fake-quantized weights first. Convert them into packed FP4
    # weights and their scale tensors so the generated variant has the expected
    # storage footprint as well as TensorRT's NVFP4 graph representation.
    quantized_onnx = onnx.load(output_path)
    if not any(node.op_type == "TRT_FP4QDQ" for node in quantized_onnx.graph.node):
        raise RuntimeError(
            f"NVFP4 export for node '{node_context.name}' did not find a quantizable "
            "nn.Linear module. This ModelOpt path requires preserved PyTorch "
            "module structure; frozen or decomposed TorchScript graphs are not "
            "currently eligible for NVFP4."
        )
    quantized_onnx = NVFP4QuantExporter.process_model(quantized_onnx)
    _align_nvfp4_gemm_biases(quantized_onnx)
    _align_nvfp4_gemm_inputs(quantized_onnx)
    onnx.save(quantized_onnx, output_path)


def variant_metadata(mode: str, path: Path, md5sum: str, sha256sum: str,
                     sample_count: int) -> dict:
    return {
        "model_path": str(path),
        "md5sum": md5sum,
        "sha256sum": sha256sum,
        "mode": mode,
        "target": "blackwell" if mode in _BLACKWELL_ONLY_MODES else "ampere",
        "required_opset": _MIN_OPSET[mode],
        "modelopt_version": modelopt_version(),
        "calibration_source": "captured_trace_inputs",
        "calibration_samples": sample_count,
    }
