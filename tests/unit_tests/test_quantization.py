#
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import onnx
from onnx import TensorProto, helper
import pytest
import torch

from leapp.backends.onnx_export_backend import ONNXExportBackend
from leapp.backends.quantization import (
    CapturedInputReader,
    normalize_quantization_modes,
    rehydrate_frozen_linear_modules,
)
from leapp.utils.tensor_description import TensorDescription


def _make_identity_model(path: Path):
    graph = helper.make_graph(
        [helper.make_node("Identity", ["x"], ["y"])],
        "identity",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2])],
    )
    onnx.save(
        helper.make_model(graph, opset_imports=[helper.make_opsetid("", 19)]),
        path,
    )


class _CopyingProgram:
    def __init__(self, source: Path):
        self.source = source

    def save(self, destination, **_kwargs):
        _make_identity_model(Path(destination))


def _node_context():
    input_desc = TensorDescription("x", torch.tensor([[1.0, 2.0]]))
    input_desc.cached_values = [torch.tensor([[3.0, 4.0]])]
    return SimpleNamespace(
        name="policy",
        inputs=[input_desc],
        _cache_write_idx=1,
    )


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("int8", ("int8",)),
        (["int8", "fp8", "nvfp4"], ("int8", "fp8", "nvfp4")),
    ],
)
def test_normalize_quantization_modes(value, expected):
    assert normalize_quantization_modes(value) == expected


@pytest.mark.parametrize(
    "value",
    [[], ["fp8"], ["int8", "int8"], ["int4"], 7],
)
def test_normalize_quantization_modes_rejects_invalid_values(value):
    with pytest.raises((TypeError, ValueError)):
        normalize_quantization_modes(value)


def test_captured_input_reader_uses_initial_and_reentry_samples():
    reader = CapturedInputReader(_node_context())

    first = reader.get_next()
    second = reader.get_next()

    assert reader.sample_count == 2
    np.testing.assert_array_equal(first["x"], np.array([[1.0, 2.0]], dtype=np.float32))
    np.testing.assert_array_equal(second["x"], np.array([[3.0, 4.0]], dtype=np.float32))
    assert reader.get_next() is None
    reader.rewind()
    np.testing.assert_array_equal(reader.get_next()["x"], first["x"])


def test_rehydrate_frozen_linear_modules_preserves_outputs():
    class FrozenLinear(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("weight", torch.arange(12, dtype=torch.float32).reshape(3, 4))
            self.register_buffer("bias", torch.tensor([0.5, -1.0, 2.0]))

        def forward(self, x):
            return torch.nn.functional.linear(x, self.weight, self.bias)

    module = torch.fx.symbolic_trace(FrozenLinear())
    inputs = torch.randn(2, 4)
    expected = module(inputs)

    assert rehydrate_frozen_linear_modules(module) == 1
    torch.testing.assert_close(module(inputs), expected, rtol=0, atol=0)
    assert isinstance(module.get_submodule("_leapp_rehydrated_linear_0"), torch.nn.Linear)
    assert any(node.op == "call_module" for node in module.graph.nodes)


def test_rehydrate_frozen_linear_modules_skips_incompatible_block_size():
    class FrozenLinear(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("weight", torch.ones(3, 5))

        def forward(self, x):
            return torch.nn.functional.linear(x, self.weight)

    module = torch.fx.symbolic_trace(FrozenLinear())
    assert rehydrate_frozen_linear_modules(module, input_feature_multiple=16) == 0


def test_rehydrate_frozen_linear_modules_requires_two_traced_fp4_blocks():
    class FrozenLinear(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("weight", torch.ones(16, 16))

        def forward(self, x):
            return torch.nn.functional.linear(x, self.weight)

    one_block = torch.fx.symbolic_trace(FrozenLinear())
    assert rehydrate_frozen_linear_modules(
        one_block,
        input_feature_multiple=16,
        example_inputs=(torch.ones(1, 16),),
        min_activation_blocks=2,
    ) == 0

    two_blocks = torch.fx.symbolic_trace(FrozenLinear())
    assert rehydrate_frozen_linear_modules(
        two_blocks,
        input_feature_multiple=16,
        example_inputs=(torch.ones(2, 16),),
        min_activation_blocks=2,
    ) == 1


def test_onnx_backend_saves_requested_variants_and_metadata(tmp_path):
    context = _node_context()
    backend = ONNXExportBackend(
        context, {"quantization": ["int8", "fp8", "nvfp4"]})
    backend.compiled_model = _CopyingProgram(tmp_path / "source.onnx")
    calls = []

    def quantize(source_path, **kwargs):
        calls.append(kwargs)
        _make_identity_model(Path(kwargs["output_path"]))

    with mock.patch(
        "leapp.backends.onnx_export_backend.get_modelopt_quantize",
        return_value=quantize,
    ), mock.patch(
        "leapp.backends.onnx_export_backend.export_nvfp4_from_module",
        side_effect=lambda _context, _module, output_path: _make_identity_model(
            Path(output_path)),
    ):
        model_path, md5sum, sha256sum = backend.save(str(tmp_path))

    assert Path(model_path).name == "policy.onnx"
    assert md5sum and sha256sum
    assert [call["quantize_mode"] for call in calls] == ["int8", "fp8"]
    assert all(call["direct_io_types"] is False for call in calls)
    assert all(call["use_external_data_format"] is False for call in calls)
    assert all(call["calibration_data_reader"].sample_count == 2 for call in calls)
    assert (tmp_path / "policy.onnx").exists()
    assert (tmp_path / "policy.fp8.onnx").exists()
    assert (tmp_path / "policy.nvfp4.onnx").exists()

    variants = backend.get_backend_metadata()["quantization_variants"]
    assert variants["int8"]["target"] == "ampere"
    assert variants["fp8"]["target"] == "blackwell"
    assert variants["nvfp4"]["required_opset"] == 23
    assert variants["int8"]["calibration_samples"] == 2
