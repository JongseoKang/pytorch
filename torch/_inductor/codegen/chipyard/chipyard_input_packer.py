from __future__ import annotations

import ctypes
import dataclasses
import json
import os
import pprint
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Optional

import torch

from ...codecache import output_code_log
from .chipyard_codegen_utils import chipyard_artifact_dir, chipyard_write


def _tensor_to_storage_bytes(tensor: torch.Tensor) -> bytes:
    if tensor.is_mkldnn:
        raise TypeError("mkldnn inputs are not supported by the Chipyard inputs.bin writer")

    storage = tensor.detach().untyped_storage()
    if tensor.device.type != "cpu":
        storage = storage.cpu()

    nbytes = storage.nbytes()
    if nbytes == 0:
        return b""

    raw_array = ctypes.cast(
        storage.data_ptr(),
        ctypes.POINTER(ctypes.c_ubyte * nbytes),
    )
    return bytes(raw_array.contents)


def _buffer_plan_map(model_spec: dict[str, Any]) -> dict[str, dict[str, Any]]:
    buffers = model_spec.get("buffers", [])
    if not isinstance(buffers, list):
        return {}
    return {
        str(buffer["name"]): buffer
        for buffer in buffers
        if isinstance(buffer, dict) and "name" in buffer
    }


def _materialize_model_spec(
    model_spec: Mapping[str, Any] | str | os.PathLike[str],
) -> dict[str, Any]:
    if isinstance(model_spec, Mapping):
        return dict(model_spec)
    with open(os.fspath(model_spec)) as spec_file:
        return json.load(spec_file)


def _normalize_named_inputs(
    model_spec: dict[str, Any],
    args: Mapping[str, Any] | Sequence[Any],
) -> dict[str, Any]:
    if isinstance(args, Mapping):
        return {str(name): value for name, value in args.items()}

    if not isinstance(args, (list, tuple)):
        raise TypeError(f"Unsupported inputs type: {type(args)}")

    input_order = model_spec.get("graph_input_order", [])
    tensor_inputs = model_spec.get("inputs", [])
    tensor_input_names = [
        str(entry["name"])
        for entry in tensor_inputs
        if isinstance(entry, dict) and "name" in entry
    ]

    if isinstance(input_order, list) and len(args) == len(input_order):
        return {
            str(name): value
            for name, value in zip(input_order, args)
        }

    if len(args) == len(tensor_input_names):
        return {
            name: value for name, value in zip(tensor_input_names, args)
        }

    raise ValueError(
        "Could not map positional inputs to the Chipyard model spec. "
        f"Got {len(args)} args, graph_input_order has {len(input_order)} entries, "
        f"tensor input plan has {len(tensor_input_names)} entries."
    )


def _validate_input_tensor(
    *,
    name: str,
    tensor: Any,
    input_plan: dict[str, Any],
    buffer_plan: dict[str, Any],
) -> bytes:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"Input {name!r} must be a torch.Tensor, got {type(tensor)}")

    expected_dtype = buffer_plan.get("dtype")
    if expected_dtype is not None and str(tensor.dtype) != str(expected_dtype):
        raise ValueError(
            f"Input {name!r} dtype mismatch: expected {expected_dtype}, got {tensor.dtype}"
        )

    expected_size = buffer_plan.get("size_hint")
    if isinstance(expected_size, list) and [int(x) for x in tensor.size()] != [
        int(x) for x in expected_size
    ]:
        raise ValueError(
            f"Input {name!r} size mismatch: expected {expected_size}, got {list(tensor.size())}"
        )

    expected_stride = buffer_plan.get("stride_hint")
    if isinstance(expected_stride, list) and [int(x) for x in tensor.stride()] != [
        int(x) for x in expected_stride
    ]:
        raise ValueError(
            f"Input {name!r} stride mismatch: expected {expected_stride}, got {list(tensor.stride())}"
        )

    expected_storage_offset = buffer_plan.get("layout_offset_hint")
    if expected_storage_offset is not None and int(tensor.storage_offset()) != int(
        expected_storage_offset
    ):
        raise ValueError(
            f"Input {name!r} storage_offset mismatch: expected {expected_storage_offset}, "
            f"got {tensor.storage_offset()}"
        )

    storage_bytes = _tensor_to_storage_bytes(tensor)
    expected_nbytes = int(input_plan.get("nbytes", 0))
    if len(storage_bytes) != expected_nbytes:
        raise ValueError(
            f"Input {name!r} storage byte size mismatch: expected {expected_nbytes}, "
            f"got {len(storage_bytes)}"
        )
    return storage_bytes


def write_chipyard_inputs_bin(
    model_spec: Mapping[str, Any] | str | os.PathLike[str],
    args: Mapping[str, Any] | Sequence[Any],
    output_path: Optional[str] = None,
) -> str:
    materialized_spec = _materialize_model_spec(model_spec)

    named_inputs = _normalize_named_inputs(materialized_spec, args)
    buffer_plan_map = _buffer_plan_map(materialized_spec)
    input_plans = materialized_spec.get("inputs", [])
    if not isinstance(input_plans, list):
        raise TypeError("Chipyard model spec does not contain a valid inputs list")

    total_input_bytes = int(
        materialized_spec.get(
            "total_input_bytes",
            max(
                (
                    int(entry.get("offset", 0)) + int(entry.get("nbytes", 0))
                    for entry in input_plans
                    if isinstance(entry, dict)
                ),
                default=0,
            ),
        )
    )

    temp_output_path: Optional[str] = None
    try:
        if output_path is None:
            with tempfile.NamedTemporaryFile(
                dir=chipyard_artifact_dir(), suffix=".inputs.bin", delete=False
            ) as output_file:
                temp_output_path = output_file.name
                output_path = temp_output_path

        assert output_path is not None
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "wb") as output_file:
            if total_input_bytes > 0:
                output_file.seek(total_input_bytes - 1)
                output_file.write(b"\0")

            for input_plan in input_plans:
                if not isinstance(input_plan, dict):
                    continue
                name = str(input_plan["name"])
                if name not in named_inputs:
                    raise KeyError(f"Missing tensor input {name!r} for Chipyard inputs.bin")

                buffer_plan = buffer_plan_map.get(name, {})
                storage_bytes = _validate_input_tensor(
                    name=name,
                    tensor=named_inputs[name],
                    input_plan=input_plan,
                    buffer_plan=buffer_plan,
                )
                output_file.seek(int(input_plan.get("offset", 0)))
                output_file.write(storage_bytes)
    except Exception:
        if temp_output_path is not None and os.path.exists(temp_output_path):
            os.unlink(temp_output_path)
        raise

    output_code_log.info("Chipyard inputs blob written to: %s", output_path)
    return output_path


@dataclasses.dataclass(frozen=True)
class ChipyardInputPackArtifacts:
    script_path: str


def emit_chipyard_input_pack_artifacts(
    *, model_spec: Mapping[str, Any] | str | os.PathLike[str]
) -> ChipyardInputPackArtifacts:
    materialized_spec = _materialize_model_spec(model_spec)
    pack_spec = {
        "graph_input_order": materialized_spec.get("graph_input_order", []),
        "buffers": materialized_spec.get("buffers", []),
        "inputs": materialized_spec.get("inputs", []),
        "total_input_bytes": materialized_spec.get("total_input_bytes", 0),
    }
    pack_spec_literal = pprint.pformat(pack_spec, width=100, sort_dicts=True)
    script_source = f"""\
from torch._inductor.codegen.chipyard.chipyard_input_packer import (
    write_chipyard_inputs_bin,
)

MODEL_SPEC = {pack_spec_literal}


def pack_inputs(args, output_path=None):
    return write_chipyard_inputs_bin(MODEL_SPEC, args, output_path=output_path)


if __name__ == "__main__":
    raise SystemExit(
        "Import this file and call pack_inputs(args, output_path=...) from Python."
    )
"""
    script_path = chipyard_write(script_source, "py")[1]
    output_code_log.info("Chipyard input pack script written to: %s", script_path)
    return ChipyardInputPackArtifacts(script_path=script_path)
