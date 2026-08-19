#
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
"""Blackwell-only TensorRT parser and execution smoke coverage.

Run ModelOpt export coverage on a CUDA-capable host:

    LEAPP_MODELOPT_TESTS=1 pytest -q tests/functional_tests/test_blackwell_quantization.py

Run the TensorRT portion on a Blackwell host with ModelOpt and ``trtexec`` installed:

    LEAPP_TENSORRT_TESTS=1 pytest -q tests/functional_tests/test_blackwell_quantization.py
"""

import os
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace

import onnx
from onnx import TensorProto, helper
import pytest
import torch

from leapp.backends.onnx_export_backend import ONNXExportBackend
from leapp.utils.tensor_description import TensorDescription
from tests.functional_tests._tensorrt_runner import TensorRTRunner


_RUN_TENSORRT_TESTS = os.environ.get("LEAPP_TENSORRT_TESTS") == "1"
_RUN_MODELOPT_TESTS = os.environ.get("LEAPP_MODELOPT_TESTS") == "1"
_WIDTH = 32


def _save_matmul_model(path: Path):
    weight = helper.make_tensor(
        "weight", TensorProto.FLOAT, [_WIDTH, _WIDTH],
        [float(row == column) for row in range(_WIDTH) for column in range(_WIDTH)],
    )
    graph = helper.make_graph(
        [helper.make_node("MatMul", ["x", "weight"], ["y"])],
        "matmul",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, _WIDTH])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, _WIDTH])],
        [weight],
    )
    onnx.save(
        helper.make_model(graph, opset_imports=[helper.make_opsetid("", 19)]),
        path,
    )


class _Program:
    def save(self, destination, **_kwargs):
        _save_matmul_model(Path(destination))


def _quantized_backend():
    input_desc = TensorDescription(
        "x", torch.arange(_WIDTH, dtype=torch.float32).unsqueeze(0))
    input_desc.cached_values = [
        torch.arange(_WIDTH, 0, -1, dtype=torch.float32).unsqueeze(0)]
    output_desc = TensorDescription("y", torch.zeros(1, _WIDTH))
    context = SimpleNamespace(
        name="blackwell_policy",
        inputs=[input_desc],
        outputs=[output_desc],
        _cache_write_idx=1,
    )
    backend = ONNXExportBackend(
        context, {"quantization": ["int8", "fp8", "nvfp4"]})
    backend.compiled_model = _Program()
    backend.compiled_module = torch.nn.Linear(_WIDTH, _WIDTH).eval()
    return backend


@pytest.mark.skipif(
    not _RUN_MODELOPT_TESTS,
    reason="set LEAPP_MODELOPT_TESTS=1 to run ModelOpt quantization integration coverage",
)
def test_modelopt_generates_int8_fp8_and_nvfp4_variants(tmp_path):
    pytest.importorskip("modelopt.onnx.quantization")

    backend = _quantized_backend()
    backend.save(str(tmp_path))

    assert (tmp_path / "blackwell_policy.onnx").exists()
    assert (tmp_path / "blackwell_policy.fp8.onnx").exists()
    assert (tmp_path / "blackwell_policy.nvfp4.onnx").exists()


@pytest.mark.skipif(
    not _RUN_TENSORRT_TESTS or shutil.which("trtexec") is None,
    reason="requires a Blackwell runner with LEAPP_TENSORRT_TESTS=1 and trtexec",
)
def test_blackwell_fp8_and_nvfp4_variants_build_and_execute(tmp_path):
    pytest.importorskip("modelopt.onnx.quantization")
    backend = _quantized_backend()
    backend.save(str(tmp_path))

    for mode in ("fp8", "nvfp4"):
        model_path = tmp_path / f"blackwell_policy.{mode}.onnx"
        engine_path = tmp_path / f"blackwell_policy.{mode}.engine"
        result = subprocess.run(
            [
                "trtexec",
                f"--onnx={model_path}",
                f"--saveEngine={engine_path}",
                "--stronglyTyped",
                "--warmUp=0",
                "--duration=0",
                "--iterations=1",
            ],
            text=True,
            capture_output=True,
        )
        result.check_returncode()
        assert engine_path.exists()

    runner = TensorRTRunner(tmp_path / "blackwell_policy.nvfp4.engine")
    outputs = runner.run({
        "x": backend.node_context.inputs[0].cached_values[0].numpy(),
    })
    assert outputs["y"].shape == (1, _WIDTH)
