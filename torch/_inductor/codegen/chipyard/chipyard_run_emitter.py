from __future__ import annotations

import dataclasses
import json
from collections.abc import Mapping
from typing import Any, Optional

from ...codecache import output_code_log
from .chipyard_codegen_utils import chipyard_named_write


@dataclasses.dataclass(frozen=True)
class ChipyardRunArtifacts:
    script_path: str
    model_spec_path: str


def emit_chipyard_run_artifacts(
    *,
    model_spec: Mapping[str, Any],
    build_script_path: str,
    output_elf_path: str,
    weights_blob_path: Optional[str],
) -> ChipyardRunArtifacts:
    model_spec_path = chipyard_named_write(
        json.dumps(
            dict(model_spec),
            separators=(",", ":"),
        ),
        "model_spec.json",
    )
    script_source = f"""\
from __future__ import annotations

import json
import os
import pathlib
import shlex
import subprocess
from typing import Any

import torch
from torch._inductor.codegen.chipyard.chipyard_input_packer import (
    write_chipyard_inputs_bin,
)
from torch._inductor.codegen.chipyard.chipyard_output_unpacker import (
    read_chipyard_outputs_bin,
)


_RUN_DIR = pathlib.Path(__file__).resolve().parent


def _get_spike_isa() -> str:
    return os.getenv("TRITON_CHIPYARD_SPIKE_ISA", "").strip()


def _get_spike_varch() -> str:
    return os.getenv("TRITON_CHIPYARD_SPIKE_VARCH", "").strip()


def _co_located_artifact_path(path: str | None) -> str | None:
    if not path:
        return None
    candidate = pathlib.Path(path)
    if candidate.is_absolute():
        return str(candidate)
    return str(_RUN_DIR / candidate.name)


MODEL_SPEC_PATH = _co_located_artifact_path({model_spec_path!r})
BUILD_SCRIPT_PATH = _co_located_artifact_path({build_script_path!r})
MODEL_ELF_PATH = _co_located_artifact_path({output_elf_path!r})
WEIGHTS_BLOB_PATH = _co_located_artifact_path({weights_blob_path!r})
INPUTS_BIN_PATH = str(_RUN_DIR / "input.bin")
OUTPUTS_BIN_PATH = str(_RUN_DIR / "output.bin")


def _load_model_spec() -> dict[str, Any]:
    if MODEL_SPEC_PATH is None:
        raise FileNotFoundError("Chipyard model spec path is not configured")
    with open(MODEL_SPEC_PATH, "r", encoding="utf-8") as handle:
        return json.load(handle)


MODEL_SPEC = _load_model_spec()


def _normalize_inputs(inputs: Any):
    if isinstance(inputs, dict):
        return inputs
    if isinstance(inputs, (list, tuple)):
        return tuple(inputs)
    return (inputs,)


def _buffer_plan_map() -> dict[str, dict[str, Any]]:
    buffers = MODEL_SPEC.get("buffers", [])
    if not isinstance(buffers, list):
        return {{}}
    return {{
        str(buffer["name"]): buffer
        for buffer in buffers
        if isinstance(buffer, dict) and "name" in buffer
    }}


def _input_name_order(inputs: tuple[Any, ...]) -> list[str]:
    input_order = MODEL_SPEC.get("graph_input_order", [])
    if isinstance(input_order, list) and len(inputs) == len(input_order):
        return [str(name) for name in input_order]

    tensor_inputs = MODEL_SPEC.get("inputs", [])
    tensor_input_names = [
        str(entry["name"])
        for entry in tensor_inputs
        if isinstance(entry, dict) and "name" in entry
    ]
    if len(inputs) == len(tensor_input_names):
        return tensor_input_names
    raise ValueError(
        "Could not map positional inputs to the Chipyard model spec. "
        f"Got {{len(inputs)}} args."
    )


def _parse_torch_dtype(dtype_name: str) -> torch.dtype:
    attr = dtype_name.split(".")[-1]
    dtype = getattr(torch, attr, None)
    if not isinstance(dtype, torch.dtype):
        raise ValueError(f"Unsupported torch dtype string: {{dtype_name}}")
    return dtype


def _required_storage_size(
    size_hint: list[int],
    stride_hint: list[int],
    storage_offset: int,
) -> int:
    if not size_hint:
        return max(storage_offset + 1, 1)
    max_index = storage_offset
    for size_value, stride_value in zip(size_hint, stride_hint):
        if size_value <= 0:
            return 0
        max_index += (size_value - 1) * stride_value
    return max_index + 1


def _pack_input_tensor(name: str, value: Any) -> Any:
    if not isinstance(value, torch.Tensor):
        return value

    buffer_plan = _buffer_plan_map().get(name)
    if buffer_plan is None:
        return value

    expected_dtype_name = str(buffer_plan.get("dtype", value.dtype))
    expected_dtype = _parse_torch_dtype(expected_dtype_name)
    expected_size = [int(x) for x in buffer_plan.get("size_hint", list(value.shape))]
    expected_stride = [int(x) for x in buffer_plan.get("stride_hint", list(value.stride()))]
    expected_storage_offset = int(buffer_plan.get("layout_offset_hint", 0))

    tensor = value.detach().to(device="cpu", dtype=expected_dtype)
    if list(tensor.shape) != expected_size:
        raise ValueError(
            f"Input {{name!r}} size mismatch: expected {{expected_size}}, got {{list(tensor.shape)}}"
        )

    if (
        list(tensor.stride()) == expected_stride
        and int(tensor.storage_offset()) == expected_storage_offset
    ):
        return tensor

    if not expected_size:
        return tensor.reshape(())

    storage_size = _required_storage_size(
        expected_size,
        expected_stride,
        expected_storage_offset,
    )
    storage = torch.empty(max(storage_size, 0), dtype=expected_dtype, device="cpu")
    packed = torch.as_strided(
        storage,
        size=expected_size,
        stride=expected_stride,
        storage_offset=expected_storage_offset,
    )
    packed.copy_(tensor.contiguous())
    return packed


def _prepare_inputs(inputs: Any):
    normalized_inputs = _normalize_inputs(inputs)
    if isinstance(normalized_inputs, dict):
        return {{
            str(name): _pack_input_tensor(str(name), value)
            for name, value in normalized_inputs.items()
        }}

    if isinstance(normalized_inputs, tuple):
        ordered_names = _input_name_order(normalized_inputs)
        return tuple(
            _pack_input_tensor(name, value)
            for name, value in zip(ordered_names, normalized_inputs)
        )

    return normalized_inputs


def _chipyard_env_path() -> str:
    env_path = os.environ.get("CHIPYARD_ENV_PATH", "").strip()
    if env_path:
        return env_path
    build_script = pathlib.Path(BUILD_SCRIPT_PATH).resolve()
    for parent in build_script.parents:
        candidate = parent / "chipyard" / "env.sh"
        if candidate.exists():
            return str(candidate)
    raise FileNotFoundError(
        "CHIPYARD_ENV_PATH is not set and chipyard/env.sh could not be inferred"
    )


def _default_weights_blob_path() -> str | None:
    candidate = pathlib.Path(__file__).resolve().with_name("weights.bin")
    if candidate.exists():
        return str(candidate)
    return None


def _resolved_weights_blob_path(weights_path: str | os.PathLike[str] | None = None) -> str:
    if weights_path is not None:
        return os.fspath(weights_path)
    candidate = WEIGHTS_BLOB_PATH or _default_weights_blob_path()
    if candidate:
        return candidate
    raise FileNotFoundError("Chipyard weights blob path is not configured")


def _run_in_chipyard_env(argv: list[str]) -> None:
    env_path = _chipyard_env_path()
    shell_cmd = (
        'source "$(conda info --base)/etc/profile.d/conda.sh"'
        + " && source "
        + shlex.quote(env_path)
        + " && exec "
        + " ".join(shlex.quote(str(arg)) for arg in argv)
    )
    subprocess.check_call(["bash", "-lc", shell_cmd])


def _ensure_model_elf() -> str:
    if not os.path.exists(MODEL_ELF_PATH):
        build_env = os.environ.copy()
        build_env.setdefault("CHIPYARD_ENV_PATH", _chipyard_env_path())
        subprocess.check_call(["bash", BUILD_SCRIPT_PATH], env=build_env)
    if not os.path.exists(MODEL_ELF_PATH):
        raise FileNotFoundError(f"Chipyard model ELF was not produced: {{MODEL_ELF_PATH}}")
    return MODEL_ELF_PATH


def _spike_command(model_elf_path: str, inputs_path: str, weights_path: str, outputs_path: str) -> list[str]:
    argv = [
        "spike",
        "-m8192",
        "--extension=gemmini",
        "pk",
        model_elf_path,
        inputs_path,
        weights_path,
        outputs_path,
    ]
    if isa := _get_spike_isa():
        argv.insert(2, f"--isa={{isa}}")
    if varch := _get_spike_varch():
        insert_at = 3 if isa else 2
        argv.insert(insert_at, f"--varch={{varch}}")
    return argv


def write_inputs_bin(inputs: Any, output_path: str | os.PathLike[str] | None = None) -> str:
    prepared_inputs = _prepare_inputs(inputs)
    resolved_output_path = os.fspath(output_path) if output_path is not None else INPUTS_BIN_PATH
    write_chipyard_inputs_bin(MODEL_SPEC, prepared_inputs, output_path=resolved_output_path)
    return resolved_output_path


def run_prepared_inputs(
    input_path: str | os.PathLike[str] | None = None,
    output_path: str | os.PathLike[str] | None = None,
    weights_path: str | os.PathLike[str] | None = None,
) -> str:
    model_elf_path = _ensure_model_elf()
    resolved_input_path = os.fspath(input_path) if input_path is not None else INPUTS_BIN_PATH
    resolved_output_path = os.fspath(output_path) if output_path is not None else OUTPUTS_BIN_PATH
    resolved_weights_path = _resolved_weights_blob_path(weights_path)
    _run_in_chipyard_env(
        _spike_command(
            model_elf_path,
            resolved_input_path,
            resolved_weights_path,
            resolved_output_path,
        )
    )
    return resolved_output_path


def read_outputs_bin(output_path: str | os.PathLike[str] | None = None):
    resolved_output_path = os.fspath(output_path) if output_path is not None else OUTPUTS_BIN_PATH
    outputs = read_chipyard_outputs_bin(MODEL_SPEC, resolved_output_path)
    if len(outputs) == 1:
        return outputs[0]
    return outputs


def model(
    inputs: Any,
    *,
    input_path: str | os.PathLike[str] | None = None,
    output_path: str | os.PathLike[str] | None = None,
    weights_path: str | os.PathLike[str] | None = None,
):
    resolved_input_path = write_inputs_bin(inputs, output_path=input_path)
    resolved_output_path = run_prepared_inputs(
        input_path=resolved_input_path,
        output_path=output_path,
        weights_path=weights_path,
    )
    return read_outputs_bin(resolved_output_path)


def example_inputs():
    # Edit this function to write the exact tensor values you want into input.bin.
    tensor_inputs = MODEL_SPEC.get("inputs", [])
    if not isinstance(tensor_inputs, list):
        raise TypeError("Chipyard model spec does not contain a valid inputs list")

    prepared = []
    for input_plan in tensor_inputs:
        if not isinstance(input_plan, dict):
            continue
        name = str(input_plan["name"])
        buffer_plan = _buffer_plan_map().get(name, {{}})
        dtype = _parse_torch_dtype(str(buffer_plan.get("dtype", "torch.float32")))
        size_hint = [int(x) for x in buffer_plan.get("size_hint", [])]
        base = torch.zeros(size_hint, dtype=dtype) if size_hint else torch.zeros((), dtype=dtype)
        prepared.append(_pack_input_tensor(name, base))

    if not prepared:
        raise RuntimeError("No tensor inputs described in the Chipyard model spec")
    if len(prepared) == 1:
        return prepared[0]
    return tuple(prepared)


def _print_outputs(outputs: Any) -> None:
    if isinstance(outputs, torch.Tensor):
        print(f"[result] output_shape={{tuple(outputs.shape)}}")
        print(f"[result] output_dtype={{outputs.dtype}}")
        print(f"[result] output_tensor=\\n{{outputs}}")
        return

    for index, output in enumerate(outputs):
        print(f"[result] output{{index}}_shape={{tuple(output.shape)}}")
        print(f"[result] output{{index}}_dtype={{output.dtype}}")
        print(f"[result] output{{index}}_tensor=\\n{{output}}")


def main() -> None:
    torch.set_printoptions(precision=6, sci_mode=False, linewidth=120)
    inputs = example_inputs()
    input_path = write_inputs_bin(inputs)
    print(f"[artifact] input_bin={{input_path}}")
    output_path = run_prepared_inputs(input_path=input_path)
    print(f"[artifact] output_bin={{output_path}}")
    outputs = read_outputs_bin(output_path)
    _print_outputs(outputs)


if __name__ == "__main__":
    main()
"""
    script_path = chipyard_named_write(script_source, "run.py")
    output_code_log.info("Chipyard run script written to: %s", script_path)
    output_code_log.info("Chipyard model spec written to: %s", model_spec_path)
    return ChipyardRunArtifacts(
        script_path=script_path,
        model_spec_path=model_spec_path,
    )
