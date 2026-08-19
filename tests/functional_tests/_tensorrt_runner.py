#
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
"""Small TensorRT API runner for Blackwell quantization integration tests."""

from collections.abc import Mapping
from pathlib import Path

import numpy as np
import torch


class TensorRTRunner:
    """Execute a TensorRT engine with Torch-managed CUDA buffers."""

    def __init__(self, engine_path: str | Path):
        try:
            import tensorrt as trt
        except ImportError as exc:
            raise ImportError(
                "TensorRT Python bindings are required for API execution."
            ) from exc

        if not torch.cuda.is_available():
            raise RuntimeError("TensorRT API execution requires CUDA.")

        self._trt = trt
        self._logger = trt.Logger(trt.Logger.ERROR)
        self._runtime = trt.Runtime(self._logger)
        self._engine = self._runtime.deserialize_cuda_engine(
            Path(engine_path).read_bytes())
        if self._engine is None:
            raise RuntimeError(f"Failed to deserialize TensorRT engine: {engine_path}")
        self._context = self._engine.create_execution_context()
        if self._context is None:
            raise RuntimeError(f"Failed to create TensorRT context: {engine_path}")

    def run(self, inputs: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Run one inference and return host copies of all engine outputs."""
        buffers = {}
        output_names = []
        for index in range(self._engine.num_io_tensors):
            name = self._engine.get_tensor_name(index)
            if self._engine.get_tensor_mode(name) == self._trt.TensorIOMode.INPUT:
                if name not in inputs:
                    raise KeyError(f"Missing TensorRT input: {name}")
                value = np.ascontiguousarray(inputs[name])
                tensor = torch.as_tensor(value, device="cuda")
                if not self._context.set_input_shape(name, tuple(tensor.shape)):
                    raise ValueError(
                        f"TensorRT rejected shape {tuple(tensor.shape)} for input {name!r}."
                    )
            else:
                output_names.append(name)
                shape = tuple(self._context.get_tensor_shape(name))
                if any(dim < 0 for dim in shape):
                    raise RuntimeError(f"TensorRT did not resolve output shape for {name!r}: {shape}")
                tensor = torch.empty(shape, dtype=torch.float32, device="cuda")
            buffers[name] = tensor
            if not self._context.set_tensor_address(name, tensor.data_ptr()):
                raise RuntimeError(f"Failed to set TensorRT buffer address for {name!r}.")

        if not self._context.execute_async_v3(torch.cuda.current_stream().cuda_stream):
            raise RuntimeError("TensorRT execution failed.")
        torch.cuda.synchronize()
        return {name: buffers[name].cpu().numpy() for name in output_names}
