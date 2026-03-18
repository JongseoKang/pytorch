from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import subprocess
from collections.abc import Mapping
from typing import Any, Optional

from ..codecache import output_code_log
from .chipyard_codegen_utils import chipyard_get_path, chipyard_named_path, chipyard_named_write


def _chipyard_model_build_enabled() -> bool:
    return os.environ.get("TORCHINDUCTOR_COMPILE_CHIPYARD_MODEL_RUNNER", "") == "1"

def _materialize_model_spec(model_spec: Mapping[str, Any] | str | os.PathLike[str]) -> dict[str, Any]:
    if isinstance(model_spec, Mapping):
        return dict(model_spec)
    with open(os.fspath(model_spec)) as spec_file:
        return json.load(spec_file)


def _flatten_kernel_objects(model_spec: dict[str, Any]) -> tuple[list[str], dict[str, list[str]], list[str]]:
    flattened: list[str] = []
    seen: set[str] = set()
    per_kernel: dict[str, list[str]] = {}
    missing: list[str] = []

    def collect_object_candidates(
        owner_name: str,
        kernel_entry: dict[str, Any],
    ) -> None:
        candidates_by_basename: dict[str, str] = {}
        metadata_groups: list[dict[str, str]] = []

        selected_launch = kernel_entry.get("selected_launch", {})
        if isinstance(selected_launch, dict):
            metadata_group = selected_launch.get("metadata_group")
            if isinstance(metadata_group, dict):
                metadata_groups.append(
                    {str(name): str(path) for name, path in metadata_group.items()}
                )

        if not metadata_groups:
            for variant in kernel_entry.get("compiled_variants", []):
                if not isinstance(variant, dict):
                    continue
                metadata_group = variant.get("metadata_group")
                if isinstance(metadata_group, dict):
                    metadata_groups.append(
                        {str(name): str(path) for name, path in metadata_group.items()}
                    )

        for metadata_group in metadata_groups:
            for artifact_name, artifact_path in sorted(metadata_group.items()):
                if artifact_name.endswith((".o", ".obj", ".a")) or artifact_path.endswith(
                    (".o", ".obj", ".a")
                ):
                    basename = os.path.basename(str(artifact_path))
                    candidates_by_basename.setdefault(basename, artifact_path)

        ordered_candidates = [
            candidates_by_basename[basename]
            for basename in sorted(candidates_by_basename)
        ]

        per_kernel[owner_name] = ordered_candidates
        if not ordered_candidates:
            missing.append(owner_name)
            return

        for candidate in ordered_candidates:
            if candidate in seen:
                continue
            flattened.append(candidate)
            seen.add(candidate)

    kernels = model_spec.get("kernels", [])
    if not isinstance(kernels, list):
        return flattened, per_kernel, missing

    for kernel in kernels:
        if not isinstance(kernel, dict):
            continue
        kernel_name = str(kernel.get("kernel_name", "unknown_kernel"))
        collect_object_candidates(kernel_name, kernel)

    deferred_autotune_sites = model_spec.get("deferred_autotune_sites", [])
    if isinstance(deferred_autotune_sites, list):
        for site in deferred_autotune_sites:
            if not isinstance(site, dict):
                continue
            site_id = str(site.get("site_id", "unknown_site"))
            for choice in site.get("choices", []):
                if not isinstance(choice, dict):
                    continue
                kernel_name = str(choice.get("kernel_name", "unknown_kernel"))
                owner_name = f"{site_id}:{kernel_name}"
                collect_object_candidates(owner_name, choice)

    return flattened, per_kernel, missing


def _model_output_path(
    *,
    runner_cpp_path: str,
    kernel_objects: list[str],
) -> str:
    named_path = chipyard_named_path("model.elf")
    if named_path is not None:
        return named_path
    key_material = json.dumps(
        {
            "runner_cpp_path": runner_cpp_path,
            "kernel_objects": kernel_objects,
        },
        sort_keys=True,
    )
    key = "cmodel_" + hashlib.sha256(key_material.encode("utf-8")).hexdigest()
    _basename, subdir, output_path = chipyard_get_path(key, "out")
    os.makedirs(subdir, exist_ok=True)
    return output_path


def _build_script_source(
    *,
    runner_cpp_path: str,
    output_path: str,
    kernel_objects: list[str],
    missing_kernels: list[str],
) -> str:
    object_lines = "\n".join(
        f'KERNEL_OBJECTS+=("{path}")' for path in kernel_objects
    )
    missing_text = ", ".join(missing_kernels)
    runner_cpp_name = os.path.basename(runner_cpp_path)
    output_name = os.path.basename(output_path)

    lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        "",
        'LLVM_PROJECT_PATH="${LLVM_PROJECT_PATH:?LLVM_PROJECT_PATH is not set}"',
        'CHIPYARD_ENV_PATH="${CHIPYARD_ENV_PATH:?CHIPYARD_ENV_PATH is not set}"',
        "# Conda activation hooks are not consistently nounset-safe.",
        "set +u",
        'source "$(conda info --base)/etc/profile.d/conda.sh"',
        'source "${CHIPYARD_ENV_PATH}"',
        "set -u",
        "",
        'MLIR_INCLUDE_DIR="${LLVM_PROJECT_PATH}/mlir/include"',
        'MLIR_LIB_DIR="${LLVM_PROJECT_PATH}/mlir/lib"',
        'LLVM_INCLUDE_DIR="${LLVM_PROJECT_PATH}/llvm/include"',
        "",
        'SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"',
        f'RUNNER_CPP="${{SCRIPT_DIR}}/{runner_cpp_name}"',
        f'OUTPUT_ELF="${{SCRIPT_DIR}}/{output_name}"',
        "mkdir -p \"$(dirname \"${OUTPUT_ELF}\")\"",
        "",
        "KERNEL_OBJECTS=()",
        object_lines if object_lines else "",
        "",
        "UNIQUE_KERNEL_OBJECTS=()",
        "declare -A SEEN_KERNEL_BASENAMES=()",
        'for kernel_object in "${KERNEL_OBJECTS[@]}"; do',
        '  kernel_basename="$(basename "${kernel_object}")"',
        '  if [[ -n "${SEEN_KERNEL_BASENAMES[${kernel_basename}]:-}" ]]; then',
        "    continue",
        "  fi",
        '  SEEN_KERNEL_BASENAMES["${kernel_basename}"]=1',
        '  UNIQUE_KERNEL_OBJECTS+=("${kernel_object}")',
        "done",
        'KERNEL_OBJECTS=("${UNIQUE_KERNEL_OBJECTS[@]}")',
        "",
    ]

    if missing_kernels:
        lines.extend(
            [
                f'echo "Missing kernel object(s) for: {missing_text}" >&2',
                "exit 1",
                "",
            ]
        )

    lines.extend(
        [
            'riscv64-unknown-linux-gnu-g++ \\',
            '  "${RUNNER_CPP}" \\',
            '  "${KERNEL_OBJECTS[@]}" \\',
            '  "${MLIR_LIB_DIR}/ExecutionEngine/CRunnerUtils.cpp" \\',
            '  "${MLIR_LIB_DIR}/ExecutionEngine/RunnerUtils.cpp" \\',
            '  "${MLIR_LIB_DIR}/ExecutionEngine/Float16bits.cpp" \\',
            '  -lm \\',
            '  -I"${MLIR_INCLUDE_DIR}" -I"${LLVM_INCLUDE_DIR}" \\',
            '  -O2 -std=c++17 -static -o "${OUTPUT_ELF}"',
            "",
        ]
    )
    return "\n".join(line for line in lines if line is not None)


@dataclasses.dataclass(frozen=True)
class ChipyardModelBuildArtifacts:
    build_script_path: str
    output_elf_path: str
    built_output_path: Optional[str] = None


def emit_chipyard_model_build_artifacts(
    *,
    runner_cpp_path: str,
    model_spec: Mapping[str, Any] | str | os.PathLike[str],
) -> ChipyardModelBuildArtifacts:
    materialized_spec = _materialize_model_spec(model_spec)

    kernel_objects, _kernel_object_map, missing_kernels = _flatten_kernel_objects(
        materialized_spec
    )
    output_elf_path = _model_output_path(
        runner_cpp_path=runner_cpp_path,
        kernel_objects=kernel_objects,
    )

    build_script_source = _build_script_source(
        runner_cpp_path=runner_cpp_path,
        output_path=output_elf_path,
        kernel_objects=kernel_objects,
        missing_kernels=missing_kernels,
    )
    build_script_path = chipyard_named_write(build_script_source, "build.sh")

    built_output_path: Optional[str] = None
    if _chipyard_model_build_enabled() and not missing_kernels:
        subprocess.check_call(["bash", build_script_path])
        if os.path.exists(output_elf_path):
            built_output_path = output_elf_path

    output_code_log.info("Chipyard model build script written to: %s", build_script_path)
    if built_output_path is not None:
        output_code_log.info("Chipyard model ELF written to: %s", built_output_path)

    return ChipyardModelBuildArtifacts(
        build_script_path=build_script_path,
        output_elf_path=output_elf_path,
        built_output_path=built_output_path,
    )
