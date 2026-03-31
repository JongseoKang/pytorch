from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
import re
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

import sympy
import torch

from ... import config, ir
from ...codecache import PyCodeCache, cache_dir, output_code_log
from ...virtualized import V
from .chipyard_codegen_utils import (
    chipyard_artifact_dir,
    chipyard_get_path,
    chipyard_named_path,
    chipyard_named_write,
    chipyard_write,
)
from .chipyard_model_builder import emit_chipyard_model_build_artifacts
from .chipyard_run_emitter import emit_chipyard_run_artifacts
from ..wrapper import PythonWrapperCodegen


def _chipyard_runner_codegen_enabled() -> bool:
    return os.environ.get("TORCHINDUCTOR_ENABLE_CHIPYARD_RUNNER", "") == "1"


class ChipyardWrapperCodegen(PythonWrapperCodegen):
    """
    Wrapper used for triton_chipyard CPU backend.

    Keep emitting the normal Python compiled-module wrapper for now, while also
    collecting a model-level execution plan that can later drive a RISC-V runner
    emitter.
    """

    def __init__(self) -> None:
        self.chipyard_plan: list[dict[str, Any]] = []
        self.chipyard_buffers: dict[str, dict[str, Any]] = {}
        self.chipyard_kernels: dict[str, dict[str, Any]] = {}
        self.chipyard_runner_blockers: list[str] = []
        self.chipyard_weights_blob_path: Optional[str] = None
        self.chipyard_model_build_script_path: Optional[str] = None
        self.chipyard_model_elf_path: Optional[str] = None
        self.chipyard_run_script_path: Optional[str] = None
        self._chipyard_autotune_scope: Optional[dict[str, Any]] = None
        super().__init__()

    def _record_chipyard_step(self, kind: str, **payload: Any) -> None:
        self.chipyard_plan.append(
            {"index": len(self.chipyard_plan), "kind": kind, **payload}
        )

    def _block_chipyard_runner(self, reason: str) -> None:
        if reason not in self.chipyard_runner_blockers:
            self.chipyard_runner_blockers.append(reason)

    @staticmethod
    def _is_materialized_tensor(value: Any) -> bool:
        fake_tensor_type = getattr(torch._subclasses, "FakeTensor", ())
        return (
            isinstance(value, torch.Tensor)
            and value.device.type != "meta"
            and not isinstance(value, fake_tensor_type)
        )

    @staticmethod
    def _materialize_tensor(value: Any) -> Optional[torch.Tensor]:
        if ChipyardWrapperCodegen._is_materialized_tensor(value):
            return value
        return None

    @staticmethod
    def _all_graph_input_names() -> list[str]:
        return [str(name) for name in V.graph.graph_inputs.keys()]

    @staticmethod
    def _real_input_static_tensor_sources() -> list[torch.Tensor]:
        static_input_idxs = tuple(getattr(V.graph, "static_input_idxs", ()) or ())
        if not static_input_idxs:
            return []
        try:
            real_inputs = list(V.real_inputs or ())
        except Exception:
            return []
        if not real_inputs:
            return []

        tensors = [
            materialized
            for index, tensor in enumerate(real_inputs)
            if index in static_input_idxs
            and (materialized := ChipyardWrapperCodegen._materialize_tensor(tensor))
            is not None
        ]
        if len(tensors) == len(static_input_idxs):
            return tensors
        output_code_log.warning(
            "Chipyard static tensors from real_inputs incomplete: real_inputs=%s static_input_idxs=%s resolved=%s",
            len(real_inputs),
            static_input_idxs,
            len(tensors),
        )
        return []

    @staticmethod
    def _tracing_context_static_tensor_sources() -> list[torch.Tensor]:
        tracing_context = torch._guards.TracingContext.try_get()
        if tracing_context is None:
            return []

        for attr_name in ("params_flat", "params_flat_unwrap_subclasses"):
            tensors = [
                materialized
                for tensor in (getattr(tracing_context, attr_name, ()) or ())
                if (materialized := ChipyardWrapperCodegen._materialize_tensor(tensor))
                is not None
            ]
            if tensors:
                return tensors
        return []

    @staticmethod
    def _flattened_static_tensor_sources() -> list[torch.Tensor]:
        real_input_tensors = ChipyardWrapperCodegen._real_input_static_tensor_sources()
        if real_input_tensors:
            return real_input_tensors

        tracing_context_tensors = (
            ChipyardWrapperCodegen._tracing_context_static_tensor_sources()
        )
        if tracing_context_tensors:
            return tracing_context_tensors

        lifted_input_tensors = list(getattr(V.graph, "lifted_input_tensors", ()) or ())
        lifted_real_tensors = [
            materialized
            for tensor in lifted_input_tensors
            if (materialized := ChipyardWrapperCodegen._materialize_tensor(tensor))
            is not None
        ]
        if lifted_real_tensors:
            return lifted_real_tensors

        static_input_idxs = tuple(getattr(V.graph, "static_input_idxs", ()) or ())
        example_inputs = list(getattr(V.graph, "example_inputs", ()) or ())
        if example_inputs and static_input_idxs:
            example_tensors = [
                materialized
                for index, tensor in enumerate(example_inputs)
                if index in static_input_idxs
                and (
                    materialized := ChipyardWrapperCodegen._materialize_tensor(tensor)
                )
                is not None
            ]
            if len(example_tensors) == len(static_input_idxs):
                return example_tensors
            output_code_log.warning(
                "Chipyard static tensors from example_inputs incomplete: lifted_input_tensors=%s example_inputs=%s static_input_idxs=%s resolved=%s",
                len(lifted_input_tensors),
                len(example_inputs),
                static_input_idxs,
                len(example_tensors),
            )

        ordered_tensors: list[torch.Tensor] = []
        total_named_parameter_count = 0
        total_named_buffer_count = 0
        for tensor_dict_name in ("named_parameters", "named_buffers"):
            tensor_dict = getattr(V.graph, tensor_dict_name, {}) or {}
            if not isinstance(tensor_dict, dict):
                continue
            if tensor_dict_name == "named_parameters":
                total_named_parameter_count = len(tensor_dict)
            else:
                total_named_buffer_count = len(tensor_dict)
            for tensor in tensor_dict.values():
                materialized = ChipyardWrapperCodegen._materialize_tensor(tensor)
                if materialized is not None:
                    ordered_tensors.append(materialized)
        if ordered_tensors:
            return ordered_tensors

        if (
            static_input_idxs
            or total_named_parameter_count
            or total_named_buffer_count
            or len(lifted_input_tensors)
            or len(getattr(V.graph, "constants", {}) or {})
        ):
            output_code_log.warning(
                "Chipyard static tensors unresolved: named_parameters=%s named_buffers=%s graph_lifted=%s example_inputs=%s tracing_context=%s",
                total_named_parameter_count,
                total_named_buffer_count,
                len(lifted_real_tensors),
                len(example_inputs),
                bool(torch._guards.TracingContext.try_get()),
            )
        return []

    def _static_graph_input_indices(self) -> tuple[int, ...]:
        graph_input_count = len(self._all_graph_input_names())
        static_input_idxs = getattr(V.graph, "static_input_idxs", ())
        if static_input_idxs:
            return tuple(
                int(index)
                for index in static_input_idxs
                if 0 <= int(index) < graph_input_count
            )
        static_source_count = len(self._flattened_static_tensor_sources())
        if static_source_count:
            return tuple(range(min(static_source_count, graph_input_count)))
        return ()

    def _runtime_graph_input_names(self) -> list[str]:
        names = self._all_graph_input_names()
        static_input_indices = set(self._static_graph_input_indices())
        return [
            name for index, name in enumerate(names) if index not in static_input_indices
        ]

    def _lifted_graph_input_names(self) -> list[str]:
        names = self._all_graph_input_names()
        static_input_indices = set(self._static_graph_input_indices())
        return [name for index, name in enumerate(names) if index in static_input_indices]

    def _lifted_graph_input_tensors(self) -> list[tuple[str, torch.Tensor]]:
        graph_input_names = self._all_graph_input_names()
        static_input_indices = self._static_graph_input_indices()
        static_tensors = self._flattened_static_tensor_sources()
        lifted_tensors: list[tuple[str, torch.Tensor]] = []
        if static_tensors and len(static_tensors) != len(static_input_indices):
            output_code_log.warning(
                "Chipyard static input mismatch: %s static tensors for %s static graph inputs",
                len(static_tensors),
                len(static_input_indices),
            )
        for param, graph_input_index in zip(static_tensors, static_input_indices):
            if graph_input_index >= len(graph_input_names):
                break
            name = graph_input_names[graph_input_index]
            if self._is_materialized_tensor(param):
                lifted_tensors.append((name, param))
        return lifted_tensors

    @staticmethod
    def _serialize_shape(values: Any) -> list[str]:
        try:
            return [str(value) for value in values]
        except TypeError:
            return []

    @staticmethod
    def _json_safe(value: Any) -> Any:
        if value is None or isinstance(value, (bool, int, float, str)):
            return value
        if isinstance(value, dict):
            return {
                str(key): ChipyardWrapperCodegen._json_safe(inner)
                for key, inner in value.items()
            }
        if isinstance(value, (list, tuple, set)):
            return [ChipyardWrapperCodegen._json_safe(inner) for inner in value]
        return str(value)

    @staticmethod
    def _safe_get_name(value: Any) -> Optional[str]:
        maybe_get_name = getattr(value, "maybe_get_name", None)
        if callable(maybe_get_name):
            try:
                name = maybe_get_name()
            except Exception:
                name = None
            if name is not None:
                return str(name)

        get_name = getattr(value, "get_name", None)
        if callable(get_name):
            try:
                name = get_name()
            except Exception:
                name = None
            if name is not None:
                return str(name)
        return None

    @staticmethod
    def _has_tensor_output(value: Any) -> bool:
        has_tensor_output = getattr(value, "has_tensor_output", None)
        if callable(has_tensor_output):
            try:
                return bool(has_tensor_output())
            except Exception:
                return False
        return False

    @classmethod
    def _serialize_shape_constant(cls, expr: Any) -> dict[str, Any]:
        hinted_value = cls._size_hint_int(expr, fallback=-1)
        if hinted_value >= 0:
            return {"kind": "scalar", "value": hinted_value, "expr": str(expr)}
        return {"kind": "symbol", "expr": str(expr)}

    @staticmethod
    def _cpp_identifier(value: Any) -> str:
        text = str(value)
        if text.isidentifier():
            return text
        return re.sub(r"[^0-9A-Za-z_]", "_", text)

    @staticmethod
    def _cpp_string_literal(value: Any) -> str:
        return json.dumps(str(value))

    @staticmethod
    def _cpp_bool(value: bool) -> str:
        return "true" if value else "false"

    @staticmethod
    def _cpp_untyped_scalar_literal(value: Any) -> str:
        if isinstance(value, bool):
            return ChipyardWrapperCodegen._cpp_bool(value)
        if isinstance(value, int):
            return str(value)
        if isinstance(value, float):
            return repr(value)
        return "0"

    @staticmethod
    def _align_up(value: int, alignment: int = 64) -> int:
        if alignment <= 1:
            return value
        remainder = value % alignment
        if remainder == 0:
            return value
        return value + alignment - remainder

    @staticmethod
    def _cpp_scalar_type(signature_type: Optional[str]) -> str:
        if signature_type is None:
            return "int64_t"
        if signature_type.startswith("*"):
            return "void*"
        if signature_type == "constexpr":
            return "int64_t"
        return {
            "i1": "int32_t",
            "i8": "int8_t",
            "i16": "int16_t",
            "i32": "int32_t",
            "i64": "int64_t",
            "u1": "uint32_t",
            "u8": "uint8_t",
            "u16": "uint16_t",
            "u32": "uint32_t",
            "u64": "uint64_t",
            "fp16": "f16",
            "bf16": "bf16",
            "fp32": "float",
            "f32": "float",
            "fp64": "double",
            "f64": "double",
        }.get(signature_type, "int64_t")

    @staticmethod
    def _size_hint_int(expr: Any, *, fallback: int = 0) -> int:
        try:
            return int(V.graph.sizevars.size_hint(expr, fallback=fallback))
        except Exception:
            return fallback

    @classmethod
    def _runtime_int_value(cls, value: Any) -> Optional[int]:
        if value is None:
            return None
        if isinstance(value, bool):
            return int(value)
        if isinstance(value, int):
            return int(value)
        if isinstance(value, sympy.Basic):
            hinted = cls._size_hint_int(value, fallback=-1)
            return hinted if hinted >= 0 else None
        node = getattr(value, "node", None)
        expr = getattr(node, "expr", None)
        if isinstance(expr, sympy.Basic):
            hinted = cls._size_hint_int(expr, fallback=-1)
            return hinted if hinted >= 0 else None
        try:
            return int(value)
        except Exception:
            return None

    @classmethod
    def _normalize_pool2d_pair(
        cls,
        value: Any,
        *,
        default: Optional[list[int]] = None,
    ) -> Optional[list[int]]:
        if value is None:
            return list(default) if default is not None else None
        if isinstance(value, (list, tuple)):
            if len(value) == 0:
                return list(default) if default is not None else None
            if len(value) == 1:
                normalized = cls._runtime_int_value(value[0])
                if normalized is None:
                    return None
                return [normalized, normalized]
            if len(value) == 2:
                normalized = [cls._runtime_int_value(inner) for inner in value]
                if any(inner is None for inner in normalized):
                    return None
                return [int(normalized[0]), int(normalized[1])]
            return None
        normalized = cls._runtime_int_value(value)
        if normalized is None:
            return None
        return [normalized, normalized]

    @classmethod
    def _restore_extern_kernel_args(
        cls, node: ir.ExternKernelAlloc
    ) -> tuple[list[Any], dict[str, Any]]:
        args: list[Any] = [*node.inputs, *node.constant_args]
        kwargs = dict(getattr(node, "kwargs", {}) or {})
        unflatten_args = getattr(node, "unflatten_args", None)
        if callable(unflatten_args):
            try:
                restored_args, restored_kwargs = unflatten_args(
                    node.inputs, node.constant_args
                )
            except Exception:
                pass
            else:
                args = list(restored_args)
                kwargs = dict(restored_kwargs)
        op_overload = getattr(node, "op_overload", None)
        if op_overload is not None:
            args = list(node.fill_non_provided_args(args, kwargs))
        return args, kwargs

    @classmethod
    def _normalize_avg_pool2d_fallback_args(
        cls, node: ir.ExternKernelAlloc
    ) -> Optional[list[Any]]:
        raw_args, _ = cls._restore_extern_kernel_args(node)
        if len(raw_args) == 7:
            return raw_args
        if len(raw_args) == 10:
            (
                input_arg,
                kernel_h,
                kernel_w,
                stride_h,
                stride_w,
                padding_h,
                padding_w,
                ceil_mode,
                count_include_pad,
                divisor_override,
            ) = raw_args
            return [
                input_arg,
                [kernel_h, kernel_w],
                [stride_h, stride_w],
                [padding_h, padding_w],
                ceil_mode,
                count_include_pad,
                divisor_override,
            ]
        return None

    @staticmethod
    def _torch_dtype_from_string(dtype_name: Any) -> Optional[torch.dtype]:
        if isinstance(dtype_name, torch.dtype):
            return dtype_name
        if not isinstance(dtype_name, str):
            return None
        dtype = getattr(torch, dtype_name.split(".")[-1], None)
        return dtype if isinstance(dtype, torch.dtype) else None

    @staticmethod
    def _storage_size_from_size_stride(
        size_hint: list[int],
        stride_hint: list[int],
        *,
        offset_hint: int = 0,
    ) -> int:
        if len(size_hint) != len(stride_hint):
            return 0
        if any(int(size_value) == 0 for size_value in size_hint):
            return 0
        max_index = int(offset_hint)
        for size_value, stride_value in zip(size_hint, stride_hint):
            max_index += max(int(size_value) - 1, 0) * int(stride_value)
        return max_index + 1

    @classmethod
    def _infer_avg_pool2d_output_metadata(
        cls,
        input_buffer_entry: dict[str, Any],
        *,
        kernel_size: list[int],
        stride: list[int],
        padding: list[int],
        ceil_mode: bool,
        count_include_pad: bool,
        divisor_override: Optional[int],
    ) -> Optional[dict[str, Any]]:
        input_size = input_buffer_entry.get("size_hint", [])
        input_stride = input_buffer_entry.get("stride_hint", [])
        if (
            not isinstance(input_size, list)
            or not isinstance(input_stride, list)
            or len(input_size) != 4
            or len(input_stride) != 4
        ):
            return None
        dtype = cls._torch_dtype_from_string(input_buffer_entry.get("dtype"))
        if dtype is None:
            return None
        try:
            meta_input = torch.empty_strided(
                tuple(int(value) for value in input_size),
                tuple(int(value) for value in input_stride),
                dtype=dtype,
                device="meta",
            )
            meta_output = torch.ops.aten.avg_pool2d.default(
                meta_input,
                tuple(int(value) for value in kernel_size),
                tuple(int(value) for value in stride),
                tuple(int(value) for value in padding),
                bool(ceil_mode),
                bool(count_include_pad),
                divisor_override,
            )
        except Exception:
            return None
        output_size = [int(value) for value in meta_output.size()]
        output_stride = [int(value) for value in meta_output.stride()]
        offset_hint = 0
        storage_size = cls._storage_size_from_size_stride(
            output_size,
            output_stride,
            offset_hint=offset_hint,
        )
        nbytes = storage_size * int(meta_output.element_size())
        return {
            "dtype": str(meta_output.dtype),
            "size": [str(value) for value in output_size],
            "size_hint": output_size,
            "stride": [str(value) for value in output_stride],
            "stride_hint": output_stride,
            "layout_offset_expr": str(offset_hint),
            "layout_offset_hint": offset_hint,
            "storage_size_expr": str(storage_size),
            "nbytes_expr": str(nbytes),
            "nbytes_hint": nbytes,
        }

    @staticmethod
    def _buffer_entry_matches_tensor_metadata(
        buffer_entry: Optional[dict[str, Any]],
        expected_entry: dict[str, Any],
    ) -> bool:
        if not isinstance(buffer_entry, dict):
            return False
        return (
            buffer_entry.get("dtype") == expected_entry.get("dtype")
            and buffer_entry.get("size_hint") == expected_entry.get("size_hint")
            and buffer_entry.get("stride_hint") == expected_entry.get("stride_hint")
            and int(buffer_entry.get("layout_offset_hint", 0))
            == int(expected_entry.get("layout_offset_hint", 0))
        )

    def _find_followup_avg_pool2d_alias_candidate(
        self,
        *,
        output_name: str,
        expected_entry: dict[str, Any],
        step_index: int,
    ) -> Optional[str]:
        for later_step in self.chipyard_plan:
            later_index = int(later_step.get("index", -1))
            if later_index <= step_index:
                continue
            call_args = later_step.get("call_args", [])
            if not isinstance(call_args, list):
                continue
            step_matches: list[str] = []
            for arg in call_args:
                if not isinstance(arg, dict) or arg.get("kind") != "buffer":
                    continue
                candidate_name = str(arg.get("name", ""))
                if not candidate_name or candidate_name == output_name:
                    continue
                if self._resolve_chipyard_alias_name(candidate_name) != candidate_name:
                    continue
                candidate_entry = self.chipyard_buffers.get(candidate_name)
                if not self._buffer_entry_matches_tensor_metadata(
                    candidate_entry,
                    expected_entry,
                ):
                    continue
                origins = set(
                    candidate_entry.get("origins", [])
                    if isinstance(candidate_entry, dict)
                    else []
                )
                if "allocation" in origins or "extern_output" in origins:
                    continue
                step_matches.append(candidate_name)
            if len(step_matches) == 1:
                return step_matches[0]
            if len(step_matches) > 1:
                return None
        return None

    def _finalize_avg_pool2d_buffer_metadata(self) -> None:
        for step in self.chipyard_plan:
            if step.get("kind") != "avg_pool2d":
                continue
            step_index = int(step.get("index", -1))
            step_args = step.get("call_args", [])
            if (
                not isinstance(step_args, list)
                or len(step_args) != 1
                or not isinstance(step_args[0], dict)
            ):
                continue
            input_arg = step_args[0]
            input_name = str(input_arg.get("name", ""))
            input_source_name = self._resolve_chipyard_alias_name(
                input_arg.get("alias_of", input_name)
            )
            input_buffer_entry = self.chipyard_buffers.get(input_name) or self.chipyard_buffers.get(
                input_source_name
            )
            if not isinstance(input_buffer_entry, dict):
                continue
            kernel_size = step.get("kernel_size", [1, 1])
            stride = step.get("stride", [1, 1])
            padding = step.get("padding", [0, 0])
            if (
                not isinstance(kernel_size, list)
                or not isinstance(stride, list)
                or not isinstance(padding, list)
                or len(kernel_size) != 2
                or len(stride) != 2
                or len(padding) != 2
            ):
                continue
            inferred_output_entry = self._infer_avg_pool2d_output_metadata(
                input_buffer_entry,
                kernel_size=[int(value) for value in kernel_size],
                stride=[int(value) for value in stride],
                padding=[int(value) for value in padding],
                ceil_mode=bool(step.get("ceil_mode", False)),
                count_include_pad=bool(step.get("count_include_pad", True)),
                divisor_override=step.get("divisor_override"),
            )
            if inferred_output_entry is None:
                continue
            output_name = str(step.get("output_name", ""))
            if not output_name:
                continue
            output_entry = self.chipyard_buffers.setdefault(output_name, {"name": output_name})
            output_entry.setdefault("origins", [])
            if "extern_output" not in output_entry["origins"]:
                output_entry["origins"].append("extern_output")
            output_entry.setdefault("role", "intermediate")
            output_entry.setdefault("is_output", False)
            for key, value in inferred_output_entry.items():
                current = output_entry.get(key)
                if (
                    current is None
                    or current == ""
                    or current == []
                    or (key.endswith("_hint") and current == 0)
                ):
                    output_entry[key] = value
            if output_entry.get("alias_of"):
                continue
            alias_candidate = self._find_followup_avg_pool2d_alias_candidate(
                output_name=output_name,
                expected_entry=inferred_output_entry,
                step_index=step_index,
            )
            if alias_candidate:
                output_entry["alias_of"] = alias_candidate

    @classmethod
    def _shape_hints(cls, values: Any) -> list[int]:
        try:
            return [cls._size_hint_int(value) for value in values]
        except TypeError:
            return []

    @staticmethod
    def _config_to_dict(config_obj: Any) -> dict[str, Any]:
        if config_obj is None:
            return {}
        try:
            from ..runtime.triton_heuristics import config_to_dict

            return ChipyardWrapperCodegen._json_safe(config_to_dict(config_obj))
        except Exception:
            return {"repr": repr(config_obj)}

    def _record_buffer_metadata(self, buffer: Any, *, origin: str) -> Optional[str]:
        if not self._has_tensor_output(buffer):
            return None

        name = self._safe_get_name(buffer)
        if name is None:
            return None
        entry = self.chipyard_buffers.setdefault(name, {"name": name})
        entry.setdefault("origins", [])
        if origin not in entry["origins"]:
            entry["origins"].append(origin)

        graph_outputs = set(V.graph.get_output_names())
        if name in V.graph.graph_inputs:
            role = "graph_input"
        elif name in V.graph.constants:
            role = "constant"
        elif name in graph_outputs:
            role = "graph_output"
        else:
            role = "intermediate"
        entry["role"] = role
        entry["is_output"] = name in graph_outputs

        if hasattr(buffer, "get_dtype"):
            try:
                dtype = buffer.get_dtype()
                entry["dtype"] = str(dtype)
                itemsize = getattr(dtype, "itemsize", None)
            except Exception:
                itemsize = None
        else:
            itemsize = None

        if hasattr(buffer, "get_size"):
            try:
                size = buffer.get_size()
                entry["size"] = self._serialize_shape(size)
                entry["size_hint"] = self._shape_hints(size)
            except Exception:
                pass

        if hasattr(buffer, "get_stride"):
            try:
                stride = buffer.get_stride()
                entry["stride"] = self._serialize_shape(stride)
                entry["stride_hint"] = self._shape_hints(stride)
            except Exception:
                pass

        if hasattr(buffer, "get_layout"):
            try:
                layout = buffer.get_layout()
                offset = getattr(layout, "offset", None)
                if offset is not None:
                    entry["layout_offset_expr"] = str(offset)
                    entry["layout_offset_hint"] = self._size_hint_int(offset)
                if isinstance(layout, ir.NonOwningLayout):
                    alias_source = layout.view.unwrap_view()
                    if hasattr(alias_source, "get_name"):
                        alias_of = str(alias_source.get_name())
                        if alias_of and alias_of != name:
                            entry["alias_of"] = alias_of
                            alias_buffer = (
                                V.graph.try_get_buffer(alias_of)
                                or V.graph.graph_inputs.get(alias_of)
                                or V.graph.constants.get(alias_of)
                            )
                            if alias_buffer is None and hasattr(alias_source, "get_name"):
                                alias_buffer = alias_source
                            if alias_buffer is not None and alias_of not in self.chipyard_buffers:
                                self._record_buffer_metadata(alias_buffer, origin=origin)
            except Exception:
                pass

        try:
            storage_size = V.graph.get_allocation_storage_size(buffer)
            entry["storage_size_expr"] = str(storage_size)
            if itemsize is not None:
                nbytes_expr = storage_size * itemsize
                entry["nbytes_expr"] = str(nbytes_expr)
                entry["nbytes_hint"] = int(
                    V.graph.sizevars.size_hint(nbytes_expr, fallback=0)
                )
        except Exception:
            pass

        get_aliases = getattr(buffer, "get_inputs_that_alias_output", None)
        if callable(get_aliases):
            try:
                alias_names = [str(alias) for alias in get_aliases() if alias]
            except Exception:
                alias_names = []
            if alias_names:
                alias_of = alias_names[0]
                if alias_of and alias_of != name:
                    entry["alias_of"] = alias_of
                    alias_buffer = (
                        V.graph.try_get_buffer(alias_of)
                        or V.graph.graph_inputs.get(alias_of)
                        or V.graph.constants.get(alias_of)
                    )
                    if alias_buffer is not None and alias_of not in self.chipyard_buffers:
                        self._record_buffer_metadata(alias_buffer, origin=origin)

        return name

    def _serialize_runtime_value(self, value: Any, *, origin: str) -> dict[str, Any]:
        if isinstance(value, (bool, int, float)):
            return {"kind": "scalar", "value": value}
        if value is None:
            return {"kind": "none"}
        if isinstance(value, ir.NoneAsConstantBuffer):
            return {"kind": "none"}
        if isinstance(value, ir.ShapeAsConstantBuffer):
            return self._serialize_shape_constant(value.expr)
        if isinstance(value, sympy.Basic):
            return self._serialize_shape_constant(value)
        if isinstance(value, (list, tuple)):
            return {
                "kind": "sequence",
                "container": type(value).__name__,
                "items": [
                    self._serialize_runtime_value(inner, origin=origin) for inner in value
                ],
            }
        if isinstance(value, torch._ops.OpOverload):
            return {"kind": "op_overload", "name": value.name()}
        name = self._safe_get_name(value)
        if name is not None:
            self._record_buffer_metadata(value, origin=origin)
            if name in V.graph.graph_inputs:
                if name in self._lifted_graph_input_names():
                    return {"kind": "constant", "name": name}
                return {"kind": "graph_input", "name": name}
            if name in V.graph.constants:
                return {"kind": "constant", "name": name}
            if V.graph.try_get_buffer(name) is not None:
                serialized = {"kind": "buffer", "name": name}
                alias_of = self.chipyard_buffers.get(name, {}).get("alias_of")
                if alias_of and str(alias_of) != name:
                    serialized["alias_of"] = str(alias_of)
                return serialized
        return {"kind": type(value).__name__, "expr": repr(value)}

    def _serialize_launch_arg(self, arg: Any) -> dict[str, Any]:
        if isinstance(arg, str):
            if arg in V.graph.graph_inputs:
                self._record_buffer_metadata(V.graph.graph_inputs[arg], origin="launch")
                if arg in self._lifted_graph_input_names():
                    return {"kind": "constant", "name": arg}
                return {"kind": "graph_input", "name": arg}
            if arg in V.graph.constants:
                buffer = V.graph.try_get_buffer(arg)
                if buffer is not None:
                    self._record_buffer_metadata(buffer, origin="launch")
                return {"kind": "constant", "name": arg}

            buffer = V.graph.try_get_buffer(arg)
            if buffer is not None:
                self._record_buffer_metadata(buffer, origin="launch")
                serialized = {"kind": "buffer", "name": arg}
                alias_candidates = []
                get_aliases = getattr(buffer, "get_inputs_that_alias_output", None)
                if callable(get_aliases):
                    try:
                        alias_candidates.extend(str(name) for name in get_aliases() if name)
                    except Exception:
                        pass
                inplace_buffers = getattr(getattr(V.kernel, "args", None), "inplace_buffers", None)
                if isinstance(inplace_buffers, dict):
                    inplaced = inplace_buffers.get(arg)
                    other_names = list(getattr(inplaced, "other_names", ()) or ())
                    alias_candidates.extend(
                        str(name)
                        for name in reversed(other_names)
                        if name and str(name) != str(arg)
                    )
                if (
                    hasattr(V.kernel, "inplace_update_buffers")
                    and arg in V.kernel.inplace_update_buffers
                ):
                    alias_candidates.append(str(V.kernel.inplace_update_buffers[arg]))
                for alias_of in alias_candidates:
                    if alias_of and alias_of != arg:
                        alias_buffer = (
                            V.graph.try_get_buffer(alias_of)
                            or V.graph.graph_inputs.get(alias_of)
                            or V.graph.constants.get(alias_of)
                        )
                        if alias_buffer is not None:
                            self._record_buffer_metadata(alias_buffer, origin="launch")
                        self.chipyard_buffers.setdefault(arg, {"name": arg})[
                            "alias_of"
                        ] = alias_of
                        serialized["alias_of"] = alias_of
                        break
                return serialized

            return {"kind": "symbol", "expr": arg}

        if isinstance(arg, (bool, int, float)):
            return {"kind": "scalar", "value": arg}

        if isinstance(arg, sympy.Basic):
            hinted_value = self._size_hint_int(arg, fallback=-1)
            if hinted_value >= 0:
                return {"kind": "scalar", "value": hinted_value, "expr": str(arg)}
            return {"kind": "symbol", "expr": str(arg)}

        return {"kind": type(arg).__name__, "expr": str(arg)}

    def _record_extern_kernel_alloc_step(self, node: ir.ExternKernelAlloc) -> None:
        kernel_name = str(
            getattr(node, "python_kernel_name", None)
            or getattr(node, "cpp_kernel_name", None)
            or getattr(getattr(node, "op_overload", None), "name", lambda: "unknown")()
        )
        output_name = self._record_buffer_metadata(node, origin="extern_output")
        if output_name is None:
            self._block_chipyard_runner(
                f"extern alloc {kernel_name} has no materialized output buffer metadata"
            )
            return

        op_overload = getattr(node, "op_overload", None)
        if op_overload is torch.ops.aten.avg_pool2d.default:
            raw_args = self._normalize_avg_pool2d_fallback_args(node)
            if raw_args is None:
                restored_args, _ = self._restore_extern_kernel_args(node)
                self._block_chipyard_runner(
                    "avg_pool2d fallback expected either 7 structured args or 10 "
                    f"flattened args but saw {len(restored_args)}"
                )
                return
            (
                input_arg,
                kernel_size,
                stride,
                padding,
                ceil_mode,
                count_include_pad,
                divisor_override,
            ) = raw_args
            normalized_kernel = self._normalize_pool2d_pair(kernel_size)
            normalized_stride = self._normalize_pool2d_pair(
                stride, default=normalized_kernel
            )
            normalized_padding = self._normalize_pool2d_pair(
                padding, default=[0, 0]
            )
            normalized_divisor = self._runtime_int_value(divisor_override)
            if (
                normalized_kernel is None
                or normalized_stride is None
                or normalized_padding is None
                or not isinstance(ceil_mode, bool)
                or not isinstance(count_include_pad, bool)
                or (divisor_override is not None and normalized_divisor is None)
            ):
                self._block_chipyard_runner(
                    "avg_pool2d fallback has non-static arguments that the Chipyard runner "
                    "cannot lower safely"
                )
                return
            self._record_chipyard_step(
                "avg_pool2d",
                kernel_name=kernel_name,
                call_args=[
                    self._serialize_runtime_value(input_arg, origin="extern_input")
                ],
                output_name=output_name,
                kernel_size=normalized_kernel,
                stride=normalized_stride,
                padding=normalized_padding,
                ceil_mode=ceil_mode,
                count_include_pad=count_include_pad,
                divisor_override=normalized_divisor,
            )
            return

        self._block_chipyard_runner(
            f"unsupported extern alloc op for Chipyard runner: {kernel_name}"
        )

    def _resolve_chipyard_alias_name(self, name: Any) -> str:
        current = str(name)
        visited: set[str] = set()
        while current and current not in visited:
            visited.add(current)
            buffer_entry = self.chipyard_buffers.get(current)
            if not isinstance(buffer_entry, dict):
                break
            alias_of = buffer_entry.get("alias_of")
            if not alias_of:
                break
            alias_name = str(alias_of)
            if not alias_name or alias_name == current:
                break
            current = alias_name
        return current

    def _summarize_triton_meta(self, triton_meta: Any) -> dict[str, Any]:
        if not isinstance(triton_meta, dict):
            return {}

        constants = triton_meta.get("constants", {})
        signature = triton_meta.get("signature", {})
        configs = triton_meta.get("configs", ())
        raw_signature_names = triton_meta.get("signature_names")
        if isinstance(raw_signature_names, (list, tuple)):
            signature_names = [str(name) for name in raw_signature_names]
        else:
            signature_names = [str(name) for name in signature.keys()]
        summary = {
            "config_count": len(configs),
            "constant_names": sorted(str(name) for name in constants.keys()),
            "constants": {
                str(name): self._json_safe(value) for name, value in constants.items()
            },
            "signature": {str(name): str(dtype) for name, dtype in signature.items()},
            "signature_names": signature_names,
        }
        for key in (
            "chipyard_autotune_site_id",
            "chipyard_default_choice_name",
            "chipyard_default_kernel_name",
        ):
            value = triton_meta.get(key)
            if value is not None:
                summary[key] = str(value)
        return summary

    def _extract_metadata_group(self, obj: Any) -> Optional[dict[str, str]]:
        metadata_group = getattr(obj, "metadata_group", None)
        if not isinstance(metadata_group, dict):
            return None
        return {str(name): str(path) for name, path in metadata_group.items()}

    def _extract_compile_variants(self, compiled_kernel: Any) -> list[dict[str, Any]]:
        compile_results = getattr(compiled_kernel, "compile_results", None)
        if not compile_results:
            return []

        variants: list[dict[str, Any]] = []
        for compile_result in compile_results:
            variant: dict[str, Any] = {}
            config_obj = getattr(compile_result, "config", None)
            if config_obj is not None:
                variant["config"] = repr(config_obj)
                variant["config_dict"] = self._config_to_dict(config_obj)

            kernel_obj = getattr(compile_result, "kernel", None)
            for candidate in (compile_result, kernel_obj):
                if candidate is None:
                    continue
                metadata_group = self._extract_metadata_group(candidate)
                if metadata_group is not None:
                    variant["metadata_group"] = metadata_group
                    break

            if kernel_obj is not None:
                for attr_name in ("cache_key", "kernel_hash", "hash"):
                    value = getattr(kernel_obj, attr_name, None)
                    if value is not None:
                        variant[attr_name] = str(value)
                        break

            if variant:
                variants.append(variant)

        return variants

    def _extract_selected_launch(self, compiled_kernel: Any) -> Optional[dict[str, Any]]:
        selected_config = None
        launchers = getattr(compiled_kernel, "launchers", None) or []
        if len(launchers) == 1:
            selected_config = getattr(launchers[0], "config", None)

        compile_results = getattr(compiled_kernel, "compile_results", None) or []
        selected_result = None
        selected_config_dict = self._config_to_dict(selected_config)
        if selected_config is not None:
            for compile_result in compile_results:
                if self._config_to_dict(getattr(compile_result, "config", None)) == selected_config_dict:
                    selected_result = compile_result
                    break
        elif len(compile_results) == 1:
            selected_result = compile_results[0]
            selected_config = getattr(selected_result, "config", None)
            selected_config_dict = self._config_to_dict(selected_config)

        metadata_group = None
        for candidate in (
            selected_result,
            getattr(selected_result, "kernel", None) if selected_result is not None else None,
        ):
            if candidate is None:
                continue
            metadata_group = self._extract_metadata_group(candidate)
            if metadata_group is not None:
                break

        inductor_meta = None
        if selected_result is not None:
            inductor_meta = getattr(selected_result, "inductor_meta", None)
        if inductor_meta is None:
            inductor_meta = getattr(compiled_kernel, "inductor_meta", None)

        if selected_config is None and inductor_meta is None and metadata_group is None:
            return None

        selected_launch: dict[str, Any] = {}
        if selected_config is not None:
            selected_launch["config"] = repr(selected_config)
            selected_launch["config_dict"] = selected_config_dict
        if inductor_meta is not None:
            selected_launch["inductor_meta"] = self._json_safe(inductor_meta)
        if metadata_group is not None:
            selected_launch["metadata_group"] = metadata_group
        return selected_launch

    def _populate_chipyard_compiled_kernel_entry(
        self, entry: dict[str, Any], compiled_kernel: Any
    ) -> None:
        precompile = getattr(compiled_kernel, "precompile", None)
        if callable(precompile):
            compile_results = getattr(compiled_kernel, "compile_results", None) or []
            launchers = getattr(compiled_kernel, "launchers", None) or []
            if not compile_results or not launchers:
                try:
                    precompile()
                except Exception as exc:
                    entry["precompile_error"] = repr(exc)
        entry["compiled_object_type"] = type(compiled_kernel).__name__
        triton_meta = getattr(compiled_kernel, "triton_meta", None)
        if isinstance(triton_meta, dict):
            entry["triton_meta"] = self._summarize_triton_meta(triton_meta)
        variants = self._extract_compile_variants(compiled_kernel)
        if variants:
            entry["compiled_variants"] = variants
        selected_launch = self._extract_selected_launch(compiled_kernel)
        if selected_launch is not None:
            entry["selected_launch"] = selected_launch

    def _load_compiled_kernel(
        self,
        *,
        kernel_name: str,
        module_path: str,
        module_cache_key: Optional[str] = None,
    ) -> Optional[Any]:
        if not kernel_name or not module_path or not os.path.exists(module_path):
            return None
        cache_key = module_cache_key or Path(module_path).stem
        try:
            mod = PyCodeCache.load_by_key_path(cache_key, module_path)
        except Exception:
            return None
        return getattr(mod, kernel_name, None)

    def _load_compiled_kernel_from_module(
        self, kernel_entry: dict[str, Any]
    ) -> Optional[Any]:
        kernel_name = str(kernel_entry.get("kernel_name", ""))
        kernel_path = kernel_entry.get("kernel_path")
        if not kernel_name or not isinstance(kernel_path, str):
            return None
        compiled_kernel = self._load_compiled_kernel(
            kernel_name=kernel_name,
            module_path=kernel_path,
            module_cache_key=Path(kernel_path).stem,
        )
        if compiled_kernel is None:
            kernel_entry["module_load_error"] = (
                f"missing attribute {kernel_name!r} in {kernel_path!r}"
            )
            return None
        kernel_entry["compiled_kernel_source"] = "kernel_module"
        return compiled_kernel

    def _finalize_kernel_artifacts(self) -> None:
        for kernel_name, kernel_entry in self.chipyard_kernels.items():
            compiled_kernel = None
            if self._chipyard_autotune_scope:
                compiled_kernel = self._chipyard_autotune_scope.get(kernel_name)
                if compiled_kernel is not None:
                    kernel_entry["compiled_kernel_source"] = "autotune_scope"
            if compiled_kernel is None:
                compiled_kernel = self._load_compiled_kernel_from_module(kernel_entry)
            if compiled_kernel is None:
                continue
            self._populate_chipyard_compiled_kernel_entry(kernel_entry, compiled_kernel)

    def _finalize_chipyard_deferred_autotune_sites(self) -> list[dict[str, Any]]:
        raw_sites = getattr(V.graph, "chipyard_deferred_autotune_sites", [])
        if not isinstance(raw_sites, list):
            return []

        finalized_sites: list[dict[str, Any]] = []
        for raw_site in raw_sites:
            if not isinstance(raw_site, dict):
                continue
            site_entry = dict(raw_site)
            raw_choices = raw_site.get("choices", [])
            finalized_choices: list[dict[str, Any]] = []
            default_kernel_name = str(raw_site.get("default_kernel_name", ""))
            raw_default_choice_index = raw_site.get("default_choice_index", 0)
            default_choice_index = (
                int(raw_default_choice_index)
                if isinstance(raw_default_choice_index, int)
                and not isinstance(raw_default_choice_index, bool)
                else 0
            )
            for choice_index, raw_choice in enumerate(raw_choices):
                if not isinstance(raw_choice, dict):
                    continue
                choice_entry = dict(raw_choice)
                choice_entry["candidate_index"] = choice_index
                raw_kernel_name = str(choice_entry.get("kernel_name", ""))
                kernel_name = raw_kernel_name
                module_path = choice_entry.get("module_path")
                module_cache_key = choice_entry.get("module_cache_key")
                dispatch_kind = str(choice_entry.get("dispatch_kind", ""))
                wrapper_kernel_name = str(choice_entry.get("wrapper_kernel_name", ""))
                wrapper_dispatch_enabled = False
                if wrapper_kernel_name:
                    wrapper_kernel_entry = self.chipyard_kernels.get(wrapper_kernel_name)
                    wrapper_kernel_path = (
                        wrapper_kernel_entry.get("kernel_path")
                        if isinstance(wrapper_kernel_entry, dict)
                        else None
                    )
                    if isinstance(wrapper_kernel_path, str) and wrapper_kernel_path:
                        choice_entry["raw_kernel_name"] = raw_kernel_name
                        choice_entry["kernel_name"] = wrapper_kernel_name
                        choice_entry["module_path"] = wrapper_kernel_path
                        choice_entry["module_cache_key"] = Path(
                            wrapper_kernel_path
                        ).stem
                        kernel_name = wrapper_kernel_name
                        module_path = wrapper_kernel_path
                        module_cache_key = choice_entry["module_cache_key"]
                        wrapper_dispatch_enabled = True
                choice_entry["dispatch_kind"] = (
                    dispatch_kind if wrapper_dispatch_enabled else ""
                )
                if (
                    kernel_name
                    and isinstance(module_path, str)
                    and isinstance(module_cache_key, str)
                ):
                    compiled_kernel = self._load_compiled_kernel(
                        kernel_name=kernel_name,
                        module_path=module_path,
                        module_cache_key=module_cache_key,
                    )
                    if compiled_kernel is not None:
                        self._populate_chipyard_compiled_kernel_entry(
                            choice_entry, compiled_kernel
                        )
                    else:
                        choice_entry["module_load_error"] = (
                            f"missing attribute {kernel_name!r} in {module_path!r}"
                        )
                choice_triton_meta = choice_entry.get("triton_meta")
                if isinstance(choice_triton_meta, dict):
                    choice_entry["signature_items"] = self._runtime_signature_items(
                        choice_triton_meta.get("signature"),
                        choice_triton_meta.get("signature_names"),
                    )
                if kernel_name and kernel_name == default_kernel_name:
                    default_choice_index = choice_index
                finalized_choices.append(choice_entry)
            site_entry["choices"] = finalized_choices
            site_entry["default_choice_index"] = default_choice_index
            finalized_sites.append(site_entry)
        return finalized_sites

    @staticmethod
    def _cpp_comment(text: Any) -> str:
        return str(text).replace("/*", "/ *").replace("*/", "* /")

    def _emit_chipyard_weights_blob(self) -> list[dict[str, Any]]:
        weight_entries: list[dict[str, Any]] = []
        constant_sources: list[tuple[str, torch.Tensor]] = [
            (str(name), materialized)
            for name, data in sorted(V.graph.constants.items())
            if isinstance(data, torch.Tensor)
            and (materialized := self._materialize_tensor(data)) is not None
        ]
        lifted_sources = self._lifted_graph_input_tensors()
        if not constant_sources and not lifted_sources:
            if self._static_graph_input_indices() or len(getattr(V.graph, "constants", {}) or {}):
                output_code_log.warning(
                    "Chipyard weights blob skipped: constants=%s lifted=%s static_input_idxs=%s graph_inputs=%s",
                    len(constant_sources),
                    len(lifted_sources),
                    self._static_graph_input_indices(),
                    self._all_graph_input_names(),
                )
            self.chipyard_weights_blob_path = None
            return weight_entries

        hasher = hashlib.sha256()
        temp_path: Optional[str] = None
        offset = 0
        try:
            with tempfile.NamedTemporaryFile(
                dir=chipyard_artifact_dir(), suffix=".weights.tmp", delete=False
            ) as blob_file:
                temp_path = blob_file.name
                for name, data in [*constant_sources, *lifted_sources]:
                    tensor = data.detach()
                    if tensor.device.type != "cpu":
                        tensor = tensor.cpu()
                    aligned_offset = self._align_up(offset)
                    pad_bytes = aligned_offset - offset
                    if pad_bytes:
                        blob_file.write(b"\0" * pad_bytes)
                        hasher.update(b"\0" * pad_bytes)
                        offset = aligned_offset
                    storage_bytes = bytes(tensor.untyped_storage())
                    blob_file.write(storage_bytes)

                    hasher.update(name.encode("utf-8"))
                    hasher.update(b"\0")
                    hasher.update(storage_bytes)

                    entry = {
                        "name": name,
                        "offset": offset,
                        "nbytes": len(storage_bytes),
                        "storage_offset": int(tensor.storage_offset()),
                    }
                    weight_entries.append(entry)
                    offset += len(storage_bytes)

                    buffer_entry = self.chipyard_buffers.setdefault(name, {"name": name})
                    buffer_entry["role"] = "constant"
                    buffer_entry["is_output"] = False
                    buffer_entry["dtype"] = str(tensor.dtype)
                    buffer_entry["size"] = [str(value) for value in tensor.shape]
                    buffer_entry["size_hint"] = [int(value) for value in tensor.shape]
                    buffer_entry["stride"] = [str(value) for value in tensor.stride()]
                    buffer_entry["stride_hint"] = [int(value) for value in tensor.stride()]
                    buffer_entry["nbytes_hint"] = entry["nbytes"]
                    buffer_entry["weight_offset"] = entry["offset"]
                    buffer_entry["weight_nbytes"] = entry["nbytes"]
                    buffer_entry["layout_offset_hint"] = entry["storage_offset"]

            if not weight_entries:
                self.chipyard_weights_blob_path = None
                return []

            key = "c" + base64.b32encode(hasher.digest())[:51].decode("utf-8").lower()
            final_path = chipyard_named_path("weights.bin")
            if final_path is None:
                _basename, subdir, final_path = chipyard_get_path(key, "bin")
                os.makedirs(subdir, exist_ok=True)
                if not os.path.exists(final_path):
                    assert temp_path is not None
                    os.replace(temp_path, final_path)
                    temp_path = None
            else:
                assert temp_path is not None
                os.replace(temp_path, final_path)
                temp_path = None
            self.chipyard_weights_blob_path = final_path
            return weight_entries
        finally:
            if temp_path is not None and os.path.exists(temp_path):
                os.unlink(temp_path)

    @staticmethod
    def _runtime_signature_items(
        signature: Any,
        signature_names: Any = None,
    ) -> list[tuple[str, str]]:
        if not isinstance(signature, dict):
            return []
        runtime_signature = {str(name): str(dtype) for name, dtype in signature.items()}
        if not isinstance(signature_names, (list, tuple)):
            return [
                (name, dtype)
                for name, dtype in runtime_signature.items()
                if dtype != "constexpr"
            ]

        ordered_items: list[tuple[str, str]] = []
        seen: set[str] = set()
        for raw_name in signature_names:
            name = str(raw_name)
            dtype = runtime_signature.get(name)
            if dtype is None or dtype == "constexpr" or name in seen:
                continue
            ordered_items.append((name, dtype))
            seen.add(name)

        for name, dtype in runtime_signature.items():
            if dtype == "constexpr" or name in seen:
                continue
            ordered_items.append((name, dtype))
        return ordered_items

    def _kernel_grid_expr(self, kernel_info: dict[str, Any]) -> Any:
        extra_launcher_args = self._extra_launcher_args(kernel_info)
        if len(extra_launcher_args) >= 3 and not any(
            str(arg).startswith("_grid_") for arg in extra_launcher_args[:3]
        ):
            return SimpleNamespace(
                prefix=[],
                x_grid=extra_launcher_args[0],
                y_grid=extra_launcher_args[1],
                z_grid=extra_launcher_args[2],
            )
        selected_launch = kernel_info.get("selected_launch", {})
        if not isinstance(selected_launch, dict):
            if len(extra_launcher_args) >= 3:
                return SimpleNamespace(
                    prefix=[],
                    x_grid=extra_launcher_args[0],
                    y_grid=extra_launcher_args[1],
                    z_grid=extra_launcher_args[2],
                )
            return None
        inductor_meta = selected_launch.get("inductor_meta")
        config_dict = selected_launch.get("config_dict")
        if not isinstance(config_dict, dict):
            compiled_variants = kernel_info.get("compiled_variants", [])
            if isinstance(compiled_variants, list):
                for variant in compiled_variants:
                    if not isinstance(variant, dict):
                        continue
                    variant_config = variant.get("config_dict")
                    if isinstance(variant_config, dict):
                        config_dict = variant_config
                        break
        if isinstance(inductor_meta, dict) and isinstance(config_dict, dict):
            try:
                from ..runtime import triton_heuristics

                grid_type = str(inductor_meta.get("grid_type", ""))
                grid_cls = getattr(triton_heuristics, grid_type, None)
                if (
                    isinstance(grid_cls, type)
                    and issubclass(grid_cls, triton_heuristics.GridExpr)
                ):
                    grid = grid_cls(inductor_meta=inductor_meta, mode="cpp")
                    grid.generate(dict(config_dict))
                    return grid
            except Exception:
                pass

        if len(extra_launcher_args) >= 3:
            return SimpleNamespace(
                prefix=[],
                x_grid=extra_launcher_args[0],
                y_grid=extra_launcher_args[1],
                z_grid=extra_launcher_args[2],
            )
        if not isinstance(inductor_meta, dict) or not isinstance(config_dict, dict):
            return None
        try:
            from ..runtime.triton_heuristics import GridExpr

            return GridExpr.from_meta(inductor_meta, config_dict, mode="cpp")
        except Exception:
            return None

    @staticmethod
    def _concrete_grid_args(kernel_info: dict[str, Any]) -> Optional[list[str]]:
        extra_launcher_args = ChipyardWrapperCodegen._extra_launcher_args(kernel_info)
        if len(extra_launcher_args) < 3:
            return None
        grid_args = [str(arg) for arg in extra_launcher_args[:3]]
        if any(arg.startswith("_grid_") for arg in grid_args):
            return None
        return grid_args

    @staticmethod
    def _extra_launcher_args(kernel_info: dict[str, Any]) -> list[str]:
        extra_args = kernel_info.get("extra_args", ())
        if isinstance(extra_args, (list, tuple)):
            return [str(arg) for arg in extra_args]
        selected_launch = kernel_info.get("selected_launch", {})
        if not isinstance(selected_launch, dict):
            return []
        inductor_meta = selected_launch.get("inductor_meta")
        if not isinstance(inductor_meta, dict):
            return []
        extra_args = inductor_meta.get("extra_launcher_args", ())
        if not isinstance(extra_args, (list, tuple)):
            return []
        return [str(arg) for arg in extra_args]

    @staticmethod
    def _materialize_grid_placeholders(
        grid_expr: Any,
        step_arg_index_by_name: dict[str, int],
        num_step_args: int,
    ) -> Any:
        if grid_expr is None:
            return None

        fallback_indices = {
            "_grid_0": num_step_args - 3 if num_step_args >= 3 else None,
            "_grid_1": num_step_args - 2 if num_step_args >= 2 else None,
            "_grid_2": num_step_args - 1 if num_step_args >= 1 else None,
        }

        def resolve(value: Any) -> Any:
            key = str(value)
            arg_index = step_arg_index_by_name.get(key)
            if arg_index is None:
                arg_index = fallback_indices.get(key)
            if arg_index is None:
                return value
            return f"arg{arg_index}"

        return SimpleNamespace(
            prefix=list(getattr(grid_expr, "prefix", [])),
            x_grid=resolve(getattr(grid_expr, "x_grid", 1)),
            y_grid=resolve(getattr(grid_expr, "y_grid", 1)),
            z_grid=resolve(getattr(grid_expr, "z_grid", 1)),
        )

    @classmethod
    def _kernel_decl_from_signature(cls, signature_items: list[tuple[str, str]]) -> str:
        arg_decls: list[str] = []
        for _name, signature_type in signature_items:
            if signature_type.startswith("*"):
                arg_decls.extend(["int64_t", "void*"])
            else:
                arg_decls.append(cls._cpp_scalar_type(signature_type))
        arg_decls.extend(["int32_t"] * 6)
        return ", ".join(arg_decls)

    @classmethod
    def _cpp_scalar_literal(cls, value: Any, signature_type: Optional[str]) -> str:
        cpp_type = cls._cpp_scalar_type(signature_type)
        if isinstance(value, bool):
            raw_value = "1" if value else "0"
        elif isinstance(value, int):
            raw_value = str(value)
        elif isinstance(value, float):
            raw_value = repr(value)
        else:
            raw_value = "0"

        if cpp_type in {"f16", "bf16"}:
            return f"static_cast<{cpp_type}>({raw_value})"
        return f"static_cast<{cpp_type}>({raw_value})"

    def codegen_allocation(self, buffer: ir.Buffer):
        prev_len = len(self.lines)
        super().codegen_allocation(buffer)
        if len(self.lines) != prev_len:
            name = self._record_buffer_metadata(buffer, origin="allocation")
            step: dict[str, Any] = {"name": name}
            buffer_entry = self.chipyard_buffers.get(name or "")
            if buffer_entry and "nbytes_hint" in buffer_entry:
                step["nbytes_hint"] = buffer_entry["nbytes_hint"]
            self._record_chipyard_step("alloc", **step)

    def codegen_free(self, buffer):
        prev_len = len(self.lines)
        super().codegen_free(buffer)
        if len(self.lines) != prev_len:
            name = self._record_buffer_metadata(buffer, origin="free")
            self._record_chipyard_step("free", name=name)

    def codegen_inplace_reuse(self, input_buffer: ir.Buffer, output_buffer: ir.Buffer):
        input_name = self._record_buffer_metadata(input_buffer, origin="reuse")
        output_name = self._record_buffer_metadata(output_buffer, origin="reuse")
        if (
            input_name is not None
            and output_name is not None
            and input_name != output_name
        ):
            self.chipyard_buffers.setdefault(output_name, {"name": output_name})[
                "alias_of"
            ] = input_name
        super().codegen_inplace_reuse(input_buffer, output_buffer)

    def codegen_device_guard_enter(self, device_idx: int) -> None:
        super().codegen_device_guard_enter(device_idx)
        self._record_chipyard_step("device_guard_enter", device_idx=device_idx)

    def codegen_device_guard_exit(self) -> None:
        super().codegen_device_guard_exit()
        self._record_chipyard_step("device_guard_exit")

    def generate_kernel_call(
        self,
        kernel_name: str,
        call_args,
        *,
        device=None,
        triton=True,
        arg_types=None,
        raw_keys=None,
        raw_args=None,
        triton_meta=None,
        original_fxnode_name=None,
    ):
        actual_device = device or V.graph.get_current_device_or_throw()
        serialized_call_args = [self._serialize_launch_arg(arg) for arg in call_args]
        chipyard_inplace_aliases: dict[str, str] = {}
        if isinstance(triton_meta, dict):
            raw_aliases = triton_meta.get("chipyard_inplace_aliases", {})
            if isinstance(raw_aliases, dict):
                chipyard_inplace_aliases = {
                    str(name): str(alias_of)
                    for name, alias_of in raw_aliases.items()
                    if alias_of
                }
        if chipyard_inplace_aliases:
            for serialized_arg in serialized_call_args:
                if not isinstance(serialized_arg, dict):
                    continue
                if serialized_arg.get("kind") != "buffer":
                    continue
                name = str(serialized_arg.get("name", ""))
                alias_of = chipyard_inplace_aliases.get(name)
                if not alias_of or alias_of == name:
                    continue
                alias_buffer = (
                    V.graph.try_get_buffer(alias_of)
                    or V.graph.graph_inputs.get(alias_of)
                    or V.graph.constants.get(alias_of)
                )
                if alias_buffer is not None:
                    self._record_buffer_metadata(alias_buffer, origin="launch")
                self.chipyard_buffers.setdefault(name, {"name": name})["alias_of"] = alias_of
                serialized_arg["alias_of"] = alias_of
        launch_entry: dict[str, Any] = {
            "kernel_name": kernel_name,
            "device_type": getattr(actual_device, "type", None),
            "device_index": getattr(actual_device, "index", None),
            "triton": triton,
            "call_args": serialized_call_args,
        }
        if arg_types:
            launch_entry["arg_types"] = [
                getattr(arg_type, "__name__", str(arg_type)) for arg_type in arg_types
            ]
        if triton_meta:
            launch_entry["triton_meta"] = self._summarize_triton_meta(triton_meta)
        if kernel_name in self.chipyard_kernels:
            kernel_path = self.chipyard_kernels[kernel_name].get("kernel_path")
            if kernel_path is not None:
                launch_entry["kernel_path"] = kernel_path
        self._record_chipyard_step(
            "launch",
            **launch_entry,
        )
        super().generate_kernel_call(
            kernel_name,
            call_args,
            device=device,
            triton=triton,
            arg_types=arg_types,
            raw_keys=raw_keys,
            raw_args=raw_args,
            triton_meta=triton_meta,
            original_fxnode_name=original_fxnode_name,
        )

    def generate_extern_kernel_alloc(self, node: ir.ExternKernelAlloc):
        self._record_extern_kernel_alloc_step(node)
        super().generate_extern_kernel_alloc(node)

    def generate_fallback_kernel(self, node: ir.FallbackKernel) -> None:
        self._record_extern_kernel_alloc_step(node)
        super().generate_fallback_kernel(node)

    def generate_extern_kernel_out(self, node: ir.ExternKernelOut) -> None:
        kernel_name = str(
            getattr(node, "python_kernel_name", None)
            or getattr(node, "cpp_kernel_name", None)
            or getattr(getattr(node, "op_overload", None), "name", lambda: "unknown")()
        )
        self._block_chipyard_runner(
            f"unsupported extern out op for Chipyard runner: {kernel_name}"
        )
        super().generate_extern_kernel_out(node)

    def define_kernel(
        self,
        kernel_name: str,
        kernel_body: str,
        metadata: Optional[str] = None,
        gpu: bool = True,
        cpp_definition: Optional[str] = None,
    ):
        kernel_entry = self.chipyard_kernels.setdefault(
            kernel_name, {"kernel_name": kernel_name}
        )
        if metadata is not None:
            kernel_entry["metadata"] = metadata
            prefix = "# kernel path: "
            for line in metadata.splitlines():
                if line.startswith(prefix):
                    kernel_entry["kernel_path"] = line[len(prefix) :].strip()
                    break
        super().define_kernel(
            kernel_name,
            kernel_body,
            metadata=metadata,
            gpu=gpu,
            cpp_definition=cpp_definition,
        )

    def generate_and_run_autotune_block(self):
        self.kernel_autotune_defs.splice(
            """
            async_compile.wait(globals())
            del async_compile
        """
        )
        scope = {}  # type: ignore[var-annotated]
        if config.triton.autotune_at_compile_time and V.graph.autotuning_inputs:
            scope = {
                self.get_autotuning_input_name(idx): v  # type: ignore[attr-defined]
                for idx, v in enumerate(V.graph.autotuning_inputs)
            }
        tuning_code = (
            self.kernel_autotune_defs.getvalue()
            + "\n"
            + self.kernel_autotune_calls.getvalue()
        )
        if output_code_log.level == logging.DEBUG:
            with tempfile.NamedTemporaryFile(
                dir=cache_dir(), suffix=".py", delete=False
            ) as f:
                f.write(tuning_code.encode("utf-8"))
                file_path = f.name
            output_code_log.debug("Auto-tuning code written to %s", file_path)
        try:
            exec(tuning_code, scope)
        except Exception as e:
            raise RuntimeError(f"Failed to run autotuning code block: {e}") from e
        self._chipyard_autotune_scope = scope

    def _build_chipyard_model_spec(self, is_inference: bool) -> dict[str, Any]:
        if not self.chipyard_plan:
            log_fn = (
                output_code_log.warning
                if self.chipyard_kernels or self.chipyard_buffers
                else output_code_log.debug
            )
            log_fn(
                "Chipyard runner emission skipped: empty execution plan "
                "(cpu_backend=%s, launcher_fn=%s, kernels=%d, buffers=%d)",
                config.cpu_backend,
                self.launcher_fn_name,
                len(self.chipyard_kernels),
                len(self.chipyard_buffers),
            )
            return {}

        if self.chipyard_runner_blockers:
            output_code_log.warning(
                "Chipyard runner emission skipped: unsupported wrapper steps detected: %s",
                self.chipyard_runner_blockers,
            )
            return {}

        self._finalize_avg_pool2d_buffer_metadata()
        self._finalize_kernel_artifacts()
        weights = self._emit_chipyard_weights_blob()
        buffers = sorted(self.chipyard_buffers.values(), key=lambda item: item["name"])
        runtime_graph_input_names = self._runtime_graph_input_names()
        inputs: list[dict[str, Any]] = []
        input_offset = 0
        for name in runtime_graph_input_names:
            buffer_entry = self.chipyard_buffers.get(name)
            if buffer_entry is None:
                continue
            nbytes = int(buffer_entry.get("nbytes_hint", 0))
            if nbytes <= 0:
                continue
            input_entry = {"name": name, "offset": input_offset, "nbytes": nbytes}
            inputs.append(input_entry)
            input_offset = self._align_up(input_offset + nbytes)
            buffer_entry["input_offset"] = input_entry["offset"]
            buffer_entry["input_nbytes"] = input_entry["nbytes"]
        outputs: list[dict[str, Any]] = []
        output_offset = 0
        for node in V.graph.graph_outputs:
            if not self._has_tensor_output(node):
                continue
            name = self._safe_get_name(node)
            if name is None:
                continue
            buffer_entry = self.chipyard_buffers.get(name)
            if buffer_entry is None:
                self._record_buffer_metadata(node, origin="graph_output")
                buffer_entry = self.chipyard_buffers.get(name)
            if buffer_entry is None:
                continue
            nbytes = int(buffer_entry.get("nbytes_hint", 0))
            if nbytes <= 0:
                continue
            output_entry = {"name": name, "offset": output_offset, "nbytes": nbytes}
            outputs.append(output_entry)
            output_offset = self._align_up(output_offset + nbytes)
            buffer_entry["output_offset"] = output_entry["offset"]
            buffer_entry["output_nbytes"] = output_entry["nbytes"]
        kernels = sorted(
            self.chipyard_kernels.values(), key=lambda item: item["kernel_name"]
        )
        deferred_autotune_sites = self._finalize_chipyard_deferred_autotune_sites()
        return {
            "backend": "triton_chipyard",
            "is_inference": bool(is_inference),
            "launcher_fn": self.launcher_fn_name,
            "graph_input_order": runtime_graph_input_names,
            "buffers": buffers,
            "inputs": inputs,
            "total_input_bytes": input_offset,
            "outputs": outputs,
            "total_output_bytes": output_offset,
            "kernels": kernels,
            "deferred_autotune_sites": deferred_autotune_sites,
            "weights": weights,
            "weights_blob_path": self.chipyard_weights_blob_path,
            "steps": self.chipyard_plan,
        }

    def _emit_chipyard_runner_artifacts(self, is_inference: bool) -> None:
        model_spec = self._build_chipyard_model_spec(is_inference)
        if not model_spec:
            return

        weights = model_spec["weights"]
        buffers = model_spec["buffers"]
        inputs = model_spec["inputs"]
        outputs = model_spec.get("outputs", [])
        kernels = model_spec["kernels"]
        deferred_autotune_sites = model_spec.get("deferred_autotune_sites", [])
        if not isinstance(deferred_autotune_sites, list):
            deferred_autotune_sites = []
        input_offset = int(model_spec["total_input_bytes"])
        total_output_bytes = int(model_spec.get("total_output_bytes", 0))
        kernel_map = {kernel["kernel_name"]: kernel for kernel in kernels}
        buffer_index_map = {
            buffer["name"]: index for index, buffer in enumerate(buffers)
        }
        input_index_map = {
            input_entry["name"]: index for index, input_entry in enumerate(inputs)
        }
        weight_index_map = {
            weight["name"]: index for index, weight in enumerate(weights)
        }
        kernel_signature_map: dict[str, list[tuple[str, str]]] = {}
        for step in self.chipyard_plan:
            if step.get("kind") != "launch":
                continue
            kernel_name = str(step.get("kernel_name", "unknown_kernel"))
            step_triton_meta = step.get("triton_meta", {})
            if not isinstance(step_triton_meta, dict):
                continue
            signature = step_triton_meta.get("signature")
            signature_names = step_triton_meta.get("signature_names")
            if kernel_name not in kernel_signature_map:
                kernel_signature_map[kernel_name] = self._runtime_signature_items(
                    signature, signature_names
                )

        deferred_autotune_site_map: dict[str, dict[str, Any]] = {}
        for site in deferred_autotune_sites:
            if not isinstance(site, dict):
                continue
            site_id = str(site.get("site_id", ""))
            if site_id:
                deferred_autotune_site_map[site_id] = site

        ordered_deferred_autotune_sites: list[dict[str, Any]] = []
        deferred_autotune_site_index_by_id: dict[str, int] = {}
        deferred_autotune_site_index_by_step: dict[int, int] = {}
        for step in self.chipyard_plan:
            if step.get("kind") != "launch":
                continue
            step_triton_meta = step.get("triton_meta", {})
            if not isinstance(step_triton_meta, dict):
                continue
            site_id = str(step_triton_meta.get("chipyard_autotune_site_id", ""))
            if not site_id:
                continue
            site_entry = deferred_autotune_site_map.get(site_id)
            if site_entry is None:
                continue
            step_index = int(step["index"])
            site_index = deferred_autotune_site_index_by_id.get(site_id)
            if site_index is None:
                kernel_name = str(step.get("kernel_name", "unknown_kernel"))
                signature_items = kernel_signature_map.get(kernel_name, [])
                site_copy = dict(site_entry)
                site_copy["step_index"] = step_index
                site_copy["step_kernel_name"] = kernel_name
                site_copy["signature_items"] = list(signature_items)
                dispatch_reasons: list[str] = []
                site_choices = site_copy.get("choices", [])
                if not isinstance(site_choices, list) or not site_choices:
                    dispatch_reasons.append("no candidate kernels recorded")
                else:
                    for choice in site_choices:
                        if not isinstance(choice, dict):
                            dispatch_reasons.append(
                                "candidate metadata entry is not a dict"
                            )
                            continue
                        choice_kernel_name = str(choice.get("kernel_name", ""))
                        if not choice_kernel_name:
                            dispatch_reasons.append(
                                "candidate kernel metadata is missing kernel_name"
                            )
                            continue
                        dispatch_kind = str(choice.get("dispatch_kind", ""))
                        if (
                            dispatch_kind != "full_wrapper_variant"
                            and choice_kernel_name != kernel_name
                        ):
                            dispatch_reasons.append(
                                "candidate kernel symbol differs from generated step kernel"
                            )
                            continue
                        choice_signature_items = choice.get("signature_items", [])
                        if (
                            isinstance(choice_signature_items, list)
                            and choice_signature_items
                            and list(choice_signature_items) != list(signature_items)
                        ):
                            dispatch_reasons.append(
                                "candidate runtime signature differs from generated step kernel"
                            )
                            continue
                site_copy["dispatch_supported"] = not dispatch_reasons
                site_copy["dispatch_reason"] = (
                    "; ".join(dict.fromkeys(dispatch_reasons))
                    if dispatch_reasons
                    else ""
                )
                ordered_deferred_autotune_sites.append(site_copy)
                site_index = len(ordered_deferred_autotune_sites) - 1
                deferred_autotune_site_index_by_id[site_id] = site_index
            deferred_autotune_site_index_by_step[step_index] = site_index

        emit_runner_debug_comments = (
            os.environ.get("TORCHINDUCTOR_CHIPYARD_RUNNER_DEBUG_COMMENTS", "")
            == "1"
        )

        runner_lines = [
            "// Auto-generated triton_chipyard model runner.",
            "// This path stays dormant unless TORCHINDUCTOR_ENABLE_CHIPYARD_RUNNER=1 is set.",
            f"// launcher_fn: {self.launcher_fn_name}",
            f"// is_inference: {int(bool(is_inference))}",
            "",
            '#include "mlir/ExecutionEngine/CRunnerUtils.h"',
            '#include "mlir/ExecutionEngine/RunnerUtils.h"',
            "",
            "#include <algorithm>",
            "#include <cstddef>",
            "#include <cstring>",
            "#include <cstdint>",
            "#include <cstdlib>",
            "#include <cstdio>",
            "#include <vector>",
            "",
            "namespace torch::inductor {",
            "",
            "struct BufferPlan {",
            "  const char* name;",
            "  std::size_t nbytes;",
            "};",
            "",
            "struct WeightPlan {",
            "  const char* name;",
            "  std::size_t offset;",
            "  std::size_t nbytes;",
            "};",
            "",
            "struct InputPlan {",
            "  const char* name;",
            "  std::size_t offset;",
            "  std::size_t nbytes;",
            "};",
            "",
            "struct OutputPlan {",
            "  const char* name;",
            "  std::size_t offset;",
            "  std::size_t nbytes;",
            "};",
            "",
            f"constexpr std::size_t kChipyardPlannedSteps = {len(self.chipyard_plan)};",
            f"constexpr std::size_t kChipyardBufferCount = {len(buffers)};",
            f"constexpr std::size_t kChipyardInputCount = {len(inputs)};",
            f"constexpr std::size_t kChipyardOutputCount = {len(outputs)};",
            f"constexpr std::size_t kChipyardWeightCount = {len(weights)};",
            f"constexpr std::size_t kChipyardAutotuneSiteCount = {len(ordered_deferred_autotune_sites)};",
            "constexpr int32_t kChipyardModelRepeatCount = 5;",
            "using BufferTable = std::vector<void*>;",
            "",
            "struct RunnerState {",
            "  BufferTable buffers;",
            "  std::vector<std::uint8_t> input_blob;",
            "  std::vector<std::uint8_t> weight_blob;",
            "  std::vector<std::uint8_t> output_blob;",
            "  std::vector<int32_t> best_kernel_indices;",
            "",
            "  RunnerState()",
            "      : buffers(kChipyardBufferCount, nullptr),",
            "        best_kernel_indices(",
            "              kChipyardAutotuneSiteCount,",
            "              static_cast<int32_t>(-1)) {}",
            "};",
            "",
            "using ChipyardLaunchStepFn =",
            "    int (*)(RunnerState&, int32_t, std::uint64_t*);",
            "using ChipyardExternStepFn =",
            "    int (*)(RunnerState&, std::uint64_t*);",
            "",
            "enum class ChipyardStepKind : std::uint8_t {",
            "  Alloc,",
            "  Free,",
            "  Launch,",
            "  AvgPool2d,",
            "};",
            "",
            "struct ChipyardStepPlan {",
            "  ChipyardStepKind kind;",
            "  int32_t buffer_index;",
            "  int32_t autotune_site_index;",
            "  ChipyardLaunchStepFn launch_fn;",
            "  ChipyardExternStepFn extern_fn;",
            "};",
            "",
            "struct ChipyardAutotuneCandidate {",
            "  int32_t candidate_index;",
            "  const char* kernel_name;",
            "};",
            "",
            "struct ChipyardAutotuneSitePlan {",
            "  std::size_t site_index;",
            "  int32_t default_choice_index;",
            "  int32_t dispatch_supported;",
            "  const char* site_id;",
            "  const char* dispatch_reason;",
            "  const char* step_kernel_name;",
            "  std::size_t candidate_count;",
            "  const ChipyardAutotuneCandidate* candidates;",
            "  ChipyardLaunchStepFn launch_fn;",
            "};",
            "",
        ]
        if buffers:
            runner_lines.extend(
                [
                    "static const BufferPlan kChipyardBuffers[] = {",
                    *[
                        f'  {{"{buffer["name"]}", static_cast<std::size_t>({buffer.get("nbytes_hint", 0)})}},'
                        for buffer in buffers
                    ],
                    "};",
                    "",
                ]
            )
        else:
            runner_lines.extend(
                [
                    "static const BufferPlan* kChipyardBuffers = nullptr;",
                    "",
                ]
            )

        total_input_bytes = input_offset
        if inputs:
            runner_lines.extend(
                [
                    "static const InputPlan kChipyardInputs[] = {",
                    *[
                        f'  {{"{input_entry["name"]}", static_cast<std::size_t>({input_entry["offset"]}), '
                        f'static_cast<std::size_t>({input_entry["nbytes"]})}},'
                        for input_entry in inputs
                    ],
                    "};",
                    "",
                ]
            )
        else:
            runner_lines.extend(
                [
                    "static const InputPlan* kChipyardInputs = nullptr;",
                    "",
                ]
            )

        if outputs:
            runner_lines.extend(
                [
                    "static const OutputPlan kChipyardOutputs[] = {",
                    *[
                        f'  {{"{output_entry["name"]}", static_cast<std::size_t>({output_entry["offset"]}), '
                        f'static_cast<std::size_t>({output_entry["nbytes"]})}},'
                        for output_entry in outputs
                    ],
                    "};",
                    "",
                ]
            )
        else:
            runner_lines.extend(
                [
                    "static const OutputPlan* kChipyardOutputs = nullptr;",
                    "",
                ]
            )

        total_weight_bytes = (
            os.path.getsize(self.chipyard_weights_blob_path)
            if weights and self.chipyard_weights_blob_path is not None
            else 0
        )
        if weights:
            runner_lines.extend(
                [
                    "static const WeightPlan kChipyardWeights[] = {",
                    *[
                        f'  {{"{weight["name"]}", static_cast<std::size_t>({weight["offset"]}), '
                        f'static_cast<std::size_t>({weight["nbytes"]})}},'
                        for weight in weights
                    ],
                    "};",
                    "",
                ]
            )

        runner_lines.extend(
            [
                "static void cleanup_buffers(BufferTable& buffers) {",
                "  for (void*& ptr : buffers) {",
                "    std::free(ptr);",
                "    ptr = nullptr;",
                "  }",
                "}",
                "",
                "static void reset_runner_state_buffers(RunnerState& state) {",
                "  cleanup_buffers(state.buffers);",
                "  state.buffers.assign(kChipyardBufferCount, nullptr);",
                "}",
                "",
                "static int ensure_buffer_allocated(",
                "    BufferTable& buffers,",
                "    int32_t buffer_index) {",
                "  if (buffer_index < 0) {",
                "    return -1;",
                "  }",
                "  if (static_cast<std::size_t>(buffer_index) >= buffers.size()) {",
                "    return -1;",
                "  }",
                "  if (buffers[buffer_index] == nullptr &&",
                "      kChipyardBuffers[buffer_index].nbytes != 0) {",
                "    buffers[buffer_index] =",
                "        std::malloc(kChipyardBuffers[buffer_index].nbytes);",
                "    if (buffers[buffer_index] == nullptr) {",
                "      return -1;",
                "    }",
                "  }",
                "  return 0;",
                "}",
                "",
                "static inline std::uint64_t rdcycle() {",
                "#if defined(__riscv)",
                "  std::uint64_t value = 0;",
                '  asm volatile ("rdcycle %0" : "=r"(value));',
                "  return value;",
                "#else",
                "  return 0;",
                "#endif",
                "}",
                "",
            ]
        )

        if inputs or weights:
            runner_lines.extend(
                [
                    "static int load_external_blob(",
                    "    const char* path,",
                    "    std::size_t expected_size,",
                    "    std::vector<std::uint8_t>& blob) {",
                    "  if (path == nullptr) {",
                    "    return -1;",
                    "  }",
                    "  blob.resize(expected_size);",
                    '  std::FILE* file = std::fopen(path, "rb");',
                    "  if (file == nullptr) {",
                    "    return -1;",
                    "  }",
                    "  std::size_t bytes_read =",
                    "      std::fread(blob.data(), 1, blob.size(), file);",
                    "  std::fclose(file);",
                    "  if (bytes_read != blob.size()) {",
                    "    blob.clear();",
                    "    return -1;",
                    "  }",
                    "  return 0;",
                    "}",
                    "",
                ]
            )
        if outputs:
            runner_lines.extend(
                [
                    "static int store_external_blob(",
                    "    const char* path,",
                    "    const std::vector<std::uint8_t>& blob) {",
                    "  if (path == nullptr) {",
                    "    return -1;",
                    "  }",
                    '  std::FILE* file = std::fopen(path, "wb");',
                    "  if (file == nullptr) {",
                    "    return -1;",
                    "  }",
                    "  std::size_t bytes_written = 0;",
                    "  if (!blob.empty()) {",
                    "    bytes_written = std::fwrite(blob.data(), 1, blob.size(), file);",
                    "  }",
                    "  std::fclose(file);",
                    "  if (bytes_written != blob.size()) {",
                    "    return -1;",
                    "  }",
                    "  return 0;",
                    "}",
                    "",
                ]
            )

        declared_kernels: dict[str, list[tuple[str, str]]] = {}
        for kernel in kernels:
            kernel_name = str(kernel.get("kernel_name", ""))
            if not kernel_name:
                continue
            signature_items = list(kernel_signature_map.get(kernel_name, []))
            if not signature_items:
                kernel_triton_meta = kernel.get("triton_meta")
                if isinstance(kernel_triton_meta, dict):
                    signature_items = self._runtime_signature_items(
                        kernel_triton_meta.get("signature"),
                        kernel_triton_meta.get("signature_names"),
                    )
            declared_kernels[kernel_name] = list(signature_items)
        for site in ordered_deferred_autotune_sites:
            if not bool(site.get("dispatch_supported", False)):
                continue
            signature_items = list(site.get("signature_items", []))
            for choice in site.get("choices", []):
                if not isinstance(choice, dict):
                    continue
                kernel_name = str(choice.get("kernel_name", ""))
                if not kernel_name:
                    continue
                choice_signature_items = list(
                    choice.get("signature_items", signature_items)
                )
                if kernel_name not in declared_kernels or (
                    not declared_kernels[kernel_name] and choice_signature_items
                ):
                    declared_kernels[kernel_name] = list(choice_signature_items)

        if declared_kernels:
            runner_lines.extend(
                [
                    *[
                        f'extern "C" void {kernel_name}('
                        f"{self._kernel_decl_from_signature(signature_items)}"
                        ");"
                        for kernel_name, signature_items in sorted(declared_kernels.items())
                    ],
                    "",
                ]
            )

        for step in self.chipyard_plan:
            if step.get("kind") != "avg_pool2d":
                continue

            step_index = int(step["index"])
            kernel_name = str(step.get("kernel_name", "torch.ops.aten.avg_pool2d.default"))
            step_args = step.get("call_args", [])
            output_name = str(step.get("output_name", ""))
            kernel_size = step.get("kernel_size", [1, 1])
            stride = step.get("stride", [1, 1])
            padding = step.get("padding", [0, 0])
            ceil_mode = bool(step.get("ceil_mode", False))
            count_include_pad = bool(step.get("count_include_pad", True))
            divisor_override = step.get("divisor_override")
            if (
                not isinstance(step_args, list)
                or len(step_args) != 1
                or not isinstance(step_args[0], dict)
            ):
                runner_lines.extend(
                    [
                        "static int "
                        f"avg_pool2d_step_{step_index}("
                        "RunnerState& state, "
                        "std::uint64_t* total_cycles) {",
                        "  (void)state;",
                        "  (void)total_cycles;",
                        "  return -1;",
                        "}",
                        "",
                    ]
                )
                continue

            input_arg = step_args[0]
            input_kind = str(input_arg.get("kind", "unknown"))
            input_name = str(input_arg.get("name", ""))
            input_source_name = self._resolve_chipyard_alias_name(
                input_arg.get("alias_of", input_name)
            )
            output_source_name = self._resolve_chipyard_alias_name(output_name)
            input_buffer_entry = self.chipyard_buffers.get(input_name) or self.chipyard_buffers.get(
                input_source_name
            )
            output_buffer_entry = self.chipyard_buffers.get(output_name) or self.chipyard_buffers.get(
                output_source_name
            )
            input_size = (
                input_buffer_entry.get("size_hint", [])
                if isinstance(input_buffer_entry, dict)
                else []
            )
            input_stride = (
                input_buffer_entry.get("stride_hint", [])
                if isinstance(input_buffer_entry, dict)
                else []
            )
            output_size = (
                output_buffer_entry.get("size_hint", [])
                if isinstance(output_buffer_entry, dict)
                else []
            )
            output_stride = (
                output_buffer_entry.get("stride_hint", [])
                if isinstance(output_buffer_entry, dict)
                else []
            )
            output_buffer_index = buffer_index_map.get(output_source_name)
            input_bind_lines: list[str] = []
            input_pointer_expr: Optional[str] = None
            if input_kind == "graph_input":
                input_index = input_index_map.get(input_source_name)
                if input_index is not None:
                    if emit_runner_debug_comments:
                        input_bind_lines.append(
                            "  // input: graph_input "
                            f"{self._cpp_comment(input_source_name)} -> input_blob + "
                            f"kChipyardInputs[{input_index}].offset"
                        )
                    input_pointer_expr = (
                        f"input_blob.data() + kChipyardInputs[{input_index}].offset"
                    )
            elif input_kind == "constant":
                weight_index = weight_index_map.get(input_source_name)
                if weight_index is not None:
                    if emit_runner_debug_comments:
                        input_bind_lines.append(
                            "  // input: constant "
                            f"{self._cpp_comment(input_source_name)} -> weight_blob + "
                            f"kChipyardWeights[{weight_index}].offset"
                        )
                    input_pointer_expr = (
                        f"weight_blob.data() + kChipyardWeights[{weight_index}].offset"
                    )
            elif input_kind == "buffer":
                input_buffer_index = buffer_index_map.get(input_source_name)
                if input_buffer_index is not None:
                    if emit_runner_debug_comments:
                        input_bind_lines.append(
                            "  // input: buffer "
                            f"{self._cpp_comment(input_source_name)} -> "
                            f"buffers[{input_buffer_index}]"
                        )
                    input_bind_lines.append(
                        "  if (ensure_buffer_allocated("
                        f"buffers, static_cast<int32_t>({input_buffer_index})) != 0) return -1;"
                    )
                    input_pointer_expr = f"buffers[{input_buffer_index}]"

            if (
                input_pointer_expr is None
                or not isinstance(input_size, list)
                or not isinstance(input_stride, list)
                or not isinstance(output_size, list)
                or not isinstance(output_stride, list)
                or len(input_size) != 4
                or len(input_stride) != 4
                or len(output_size) != 4
                or len(output_stride) != 4
                or output_buffer_index is None
            ):
                runner_lines.extend(
                    [
                        "static int "
                        f"avg_pool2d_step_{step_index}("
                        "RunnerState& state, "
                        "std::uint64_t* total_cycles) {",
                        "  (void)state;",
                        "  (void)total_cycles;",
                        "  return -1;",
                        "}",
                        "",
                    ]
                )
                continue

            input_offset = int((input_buffer_entry or {}).get("layout_offset_hint", 0))
            output_offset = int((output_buffer_entry or {}).get("layout_offset_hint", 0))
            divisor_override_expr = (
                str(int(divisor_override)) if divisor_override is not None else "0"
            )
            has_divisor_override = divisor_override is not None
            avg_pool_step_lines = [
                "static int "
                f"avg_pool2d_step_{step_index}("
                "RunnerState& state, "
                "std::uint64_t* total_cycles) {",
                "  auto& buffers = state.buffers;",
                "  auto& input_blob = state.input_blob;",
                "  auto& weight_blob = state.weight_blob;",
                "  (void)total_cycles;",
            ]
            if emit_runner_debug_comments:
                avg_pool_step_lines.append(
                    f"  // extern op: {self._cpp_comment(kernel_name)}"
                )
            avg_pool_step_lines.extend(
                [
                    *input_bind_lines,
                    "  if (ensure_buffer_allocated("
                    f"buffers, static_cast<int32_t>({output_buffer_index})) != 0) return -1;",
                    f"  auto* input_ptr = reinterpret_cast<const float*>({input_pointer_expr}) + "
                    f"static_cast<int64_t>({input_offset});",
                    f"  auto* output_ptr = reinterpret_cast<float*>(buffers[{output_buffer_index}]) + "
                    f"static_cast<int64_t>({output_offset});",
                    f"  constexpr int64_t kernel_h = {int(kernel_size[0])};",
                    f"  constexpr int64_t kernel_w = {int(kernel_size[1])};",
                    f"  constexpr int64_t stride_h = {int(stride[0])};",
                    f"  constexpr int64_t stride_w = {int(stride[1])};",
                    f"  constexpr int64_t pad_h = {int(padding[0])};",
                    f"  constexpr int64_t pad_w = {int(padding[1])};",
                    f"  constexpr bool ceil_mode = {self._cpp_bool(ceil_mode)};",
                    f"  constexpr bool count_include_pad = {self._cpp_bool(count_include_pad)};",
                    f"  const bool has_divisor_override = {self._cpp_bool(has_divisor_override)};",
                    f"  const int64_t divisor_override = static_cast<int64_t>({divisor_override_expr});",
                    f"  const int64_t in_n = static_cast<int64_t>({int(input_size[0])});",
                    f"  const int64_t in_c = static_cast<int64_t>({int(input_size[1])});",
                    f"  const int64_t in_h = static_cast<int64_t>({int(input_size[2])});",
                    f"  const int64_t in_w = static_cast<int64_t>({int(input_size[3])});",
                    f"  const int64_t out_n = static_cast<int64_t>({int(output_size[0])});",
                    f"  const int64_t out_c = static_cast<int64_t>({int(output_size[1])});",
                    f"  const int64_t out_h = static_cast<int64_t>({int(output_size[2])});",
                    f"  const int64_t out_w = static_cast<int64_t>({int(output_size[3])});",
                    f"  const int64_t in_stride_0 = static_cast<int64_t>({int(input_stride[0])});",
                    f"  const int64_t in_stride_1 = static_cast<int64_t>({int(input_stride[1])});",
                    f"  const int64_t in_stride_2 = static_cast<int64_t>({int(input_stride[2])});",
                    f"  const int64_t in_stride_3 = static_cast<int64_t>({int(input_stride[3])});",
                    f"  const int64_t out_stride_0 = static_cast<int64_t>({int(output_stride[0])});",
                    f"  const int64_t out_stride_1 = static_cast<int64_t>({int(output_stride[1])});",
                    f"  const int64_t out_stride_2 = static_cast<int64_t>({int(output_stride[2])});",
                    f"  const int64_t out_stride_3 = static_cast<int64_t>({int(output_stride[3])});",
                    "  (void)ceil_mode;",
                    "  for (int64_t n = 0; n < out_n; ++n) {",
                    "    for (int64_t c = 0; c < out_c; ++c) {",
                    "      for (int64_t oh = 0; oh < out_h; ++oh) {",
                    "        const int64_t hstart = oh * stride_h - pad_h;",
                    "        const int64_t hend = std::min(hstart + kernel_h, in_h);",
                    "        const int64_t hbegin = std::max<int64_t>(hstart, 0);",
                    "        for (int64_t ow = 0; ow < out_w; ++ow) {",
                    "          const int64_t wstart = ow * stride_w - pad_w;",
                    "          const int64_t wend = std::min(wstart + kernel_w, in_w);",
                    "          const int64_t wbegin = std::max<int64_t>(wstart, 0);",
                    "          float acc = 0.0f;",
                    "          for (int64_t ih = hbegin; ih < hend; ++ih) {",
                    "            for (int64_t iw = wbegin; iw < wend; ++iw) {",
                    "              const int64_t input_index = "
                    "n * in_stride_0 + c * in_stride_1 + ih * in_stride_2 + iw * in_stride_3;",
                    "              acc += input_ptr[input_index];",
                    "            }",
                    "          }",
                    "          int64_t pool_size = 0;",
                    "          if (has_divisor_override) {",
                    "            pool_size = divisor_override;",
                    "          } else if (count_include_pad) {",
                    "            pool_size = kernel_h * kernel_w;",
                    "          } else {",
                    "            pool_size = std::max<int64_t>(hend - hbegin, 0) * "
                    "std::max<int64_t>(wend - wbegin, 0);",
                    "          }",
                    "          const int64_t output_index = "
                    "n * out_stride_0 + c * out_stride_1 + oh * out_stride_2 + ow * out_stride_3;",
                    "          output_ptr[output_index] = "
                    "pool_size > 0 ? acc / static_cast<float>(pool_size) : 0.0f;",
                    "        }",
                    "      }",
                    "    }",
                    "  }",
                    "  return 0;",
                    "}",
                    "",
                ]
            )
            runner_lines.extend(avg_pool_step_lines)

        for step in self.chipyard_plan:
            if step.get("kind") != "launch":
                continue

            step_index = int(step["index"])
            kernel_name = step.get("kernel_name", "unknown_kernel")
            kernel_info = kernel_map.get(kernel_name, {})
            step_triton_meta = step.get("triton_meta", {})
            step_signature_map: dict[str, str] = {}
            step_signature_names: list[str] = []
            if isinstance(step_triton_meta, dict):
                raw_signature = step_triton_meta.get("signature")
                if isinstance(raw_signature, dict):
                    step_signature_map = {
                        str(name): str(dtype) for name, dtype in raw_signature.items()
                    }
                raw_signature_names = step_triton_meta.get("signature_names")
                if isinstance(raw_signature_names, (list, tuple)):
                    step_signature_names = [
                        str(name) for name in raw_signature_names
                    ]
                signature_items = self._runtime_signature_items(
                    raw_signature,
                    raw_signature_names,
                )
            else:
                signature_items = []
            step_autotune_site_id = ""
            step_autotune_site_index: Optional[int] = None
            step_autotune_site: Optional[dict[str, Any]] = None
            if isinstance(step_triton_meta, dict):
                step_autotune_site_id = str(
                    step_triton_meta.get("chipyard_autotune_site_id", "")
                )
                if step_autotune_site_id:
                    step_autotune_site_index = (
                        deferred_autotune_site_index_by_id.get(step_autotune_site_id)
                    )
                    if step_autotune_site_index is not None:
                        step_autotune_site = ordered_deferred_autotune_sites[
                            step_autotune_site_index
                        ]
            if not signature_items:
                signature_items = kernel_signature_map.get(kernel_name, [])
            extra_launcher_args = self._extra_launcher_args(kernel_info)
            if not step_signature_names and step_signature_map:
                step_signature_names = list(step_signature_map.keys())
            if not step_signature_names:
                step_signature_names = [name for name, _ in signature_items]
            step_arg_names = step_signature_names + extra_launcher_args
            step_arg_types: list[Optional[str]] = [
                step_signature_map.get(name) for name in step_signature_names
            ] + [None] * len(extra_launcher_args)
            runner_lines.extend(
                [
                    "static int "
                    f"launch_step_{step_index}("
                    "RunnerState& state, "
                    "int32_t candidate_index, "
                    "std::uint64_t* total_cycles) {",
                    "  auto& buffers = state.buffers;",
                    "  auto& input_blob = state.input_blob;",
                    "  auto& weight_blob = state.weight_blob;",
                ]
            )
            if step_autotune_site is None:
                runner_lines.append("  (void)candidate_index;")
            if emit_runner_debug_comments:
                runner_lines.append(
                    f"  // kernel_name: {self._cpp_comment(kernel_name)}"
                )
                kernel_path = kernel_info.get("kernel_path")
                if kernel_path is not None:
                    runner_lines.append(
                        f"  // kernel_path: {self._cpp_comment(kernel_path)}"
                    )
                for variant in kernel_info.get("compiled_variants", []):
                    metadata_group = variant.get("metadata_group", {})
                    if not isinstance(metadata_group, dict):
                        continue
                    for artifact_name, artifact_path in sorted(metadata_group.items()):
                        runner_lines.append(
                            "  // artifact: "
                            f"{self._cpp_comment(artifact_name)} -> "
                            f"{self._cpp_comment(artifact_path)}"
                        )
            arg_type_names = step.get("arg_types", [])
            step_args = step.get("call_args", [])
            if not isinstance(step_args, list):
                step_args = []
            while len(step_arg_names) > len(step_args):
                trailing_type = step_arg_types[-1] if step_arg_types else None
                if trailing_type != "constexpr":
                    break
                step_arg_names.pop()
                step_arg_types.pop()
            required_step_args = len(step_arg_names)
            while len(step_arg_names) < len(step_args):
                step_arg_names.append(f"arg_{len(step_arg_names)}")
                step_arg_types.append(None)
            if len(step_args) < required_step_args:
                runner_lines.extend(
                    [
                        "  // insufficient launch args for the lowered kernel signature",
                        "  return -1;",
                        "}",
                        "",
                    ]
                )
                continue

            step_failed = False
            for arg_index, arg in enumerate(step_args):
                arg_type_suffix = ""
                if isinstance(arg_type_names, list) and arg_index < len(arg_type_names):
                    arg_type_suffix = (
                        f" [type={self._cpp_comment(arg_type_names[arg_index])}]"
                    )
                arg_name = step_arg_names[arg_index]
                signature_type = step_arg_types[arg_index]
                if not isinstance(arg, dict):
                    runner_lines.append(
                        f"  // arg{arg_index}: {self._cpp_comment(arg)}{arg_type_suffix}"
                    )
                    runner_lines.append("  // unsupported opaque launch argument")
                    runner_lines.append("  return -1;")
                    step_failed = True
                    continue

                kind = arg.get("kind", "unknown")
                if signature_type is not None and signature_type.startswith("*"):
                    pointer_expr = "nullptr"
                    source_bound = False
                    buffer_entry: Optional[dict[str, Any]] = None
                    source_buffer_entry: Optional[dict[str, Any]] = None
                    if kind == "constant":
                        name = arg.get("name", "unknown")
                        weight_index = weight_index_map.get(name)
                        buffer_entry = self.chipyard_buffers.get(str(name))
                        if weight_index is not None:
                            if emit_runner_debug_comments:
                                runner_lines.append(
                                    "  // "
                                    f"arg{arg_index}: constant "
                                    f"{self._cpp_comment(name)} -> weight_blob + "
                                    f"kChipyardWeights[{weight_index}].offset{arg_type_suffix}"
                                )
                            pointer_expr = (
                                f"weight_blob.data() + kChipyardWeights[{weight_index}].offset"
                            )
                            source_bound = True
                    elif kind == "graph_input":
                        name = arg.get("name", "unknown")
                        input_index = input_index_map.get(name)
                        buffer_entry = self.chipyard_buffers.get(str(name))
                        if input_index is not None:
                            if emit_runner_debug_comments:
                                runner_lines.append(
                                    "  // "
                                    f"arg{arg_index}: graph_input "
                                    f"{self._cpp_comment(name)} -> input_blob + "
                                    f"kChipyardInputs[{input_index}].offset"
                                    f"{arg_type_suffix}"
                                )
                            pointer_expr = (
                                f"input_blob.data() + kChipyardInputs[{input_index}].offset"
                            )
                            source_bound = True
                    elif kind == "buffer":
                        name = arg.get("name", "unknown")
                        source_name = self._resolve_chipyard_alias_name(
                            arg.get("alias_of", name)
                        )
                        display_name = (
                            str(name)
                            if str(source_name) == str(name)
                            else f"{name} (alias_of {source_name})"
                        )
                        buffer_entry = self.chipyard_buffers.get(str(name))
                        source_buffer_entry = self.chipyard_buffers.get(str(source_name))
                        source_role = str(
                            (source_buffer_entry or buffer_entry or {}).get(
                                "role", "intermediate"
                            )
                        )
                        if source_role == "constant":
                            weight_index = weight_index_map.get(source_name)
                            if weight_index is not None:
                                if emit_runner_debug_comments:
                                    runner_lines.append(
                                        "  // "
                                        f"arg{arg_index}: buffer "
                                        f"{self._cpp_comment(display_name)} -> weight_blob + "
                                        f"kChipyardWeights[{weight_index}].offset{arg_type_suffix}"
                                    )
                                pointer_expr = (
                                    f"weight_blob.data() + kChipyardWeights[{weight_index}].offset"
                                )
                                source_bound = True
                        elif source_role == "graph_input":
                            input_index = input_index_map.get(source_name)
                            if input_index is not None:
                                if emit_runner_debug_comments:
                                    runner_lines.append(
                                        "  // "
                                        f"arg{arg_index}: buffer "
                                        f"{self._cpp_comment(display_name)} -> input_blob + "
                                        f"kChipyardInputs[{input_index}].offset{arg_type_suffix}"
                                    )
                                pointer_expr = (
                                    f"input_blob.data() + kChipyardInputs[{input_index}].offset"
                                )
                                source_bound = True
                        else:
                            buffer_index = buffer_index_map.get(source_name)
                            if buffer_index is not None:
                                if emit_runner_debug_comments:
                                    runner_lines.append(
                                        "  // "
                                        f"arg{arg_index}: buffer "
                                        f"{self._cpp_comment(display_name)} -> buffers[{buffer_index}]"
                                        f"{arg_type_suffix}"
                                    )
                                runner_lines.append(
                                    "  if (ensure_buffer_allocated("
                                    f"buffers, static_cast<int32_t>({buffer_index})) != 0) return -1;"
                                )
                                pointer_expr = f"buffers[{buffer_index}]"
                                source_bound = True
                    else:
                        runner_lines.append(
                            "  // "
                            f"arg{arg_index}: unsupported tensor argument kind "
                            f"{self._cpp_comment(kind)}{arg_type_suffix}"
                        )

                    if buffer_entry is None:
                        buffer_entry = source_buffer_entry
                    if buffer_entry is None:
                        runner_lines.append("  // missing buffer metadata for tensor argument")
                        runner_lines.append("  return -1;")
                        step_failed = True
                        continue

                    if not source_bound:
                        runner_lines.append("  // missing pointer source for tensor argument")
                        runner_lines.append("  return -1;")
                        step_failed = True
                        continue

                    size_hint = buffer_entry.get("size_hint", [])
                    stride_hint = buffer_entry.get("stride_hint", [])
                    if not isinstance(size_hint, list) or not isinstance(stride_hint, list):
                        runner_lines.append("  // tensor argument is missing size/stride hints")
                        runner_lines.append("  return -1;")
                        step_failed = True
                        continue

                    rank = len(size_hint)
                    if rank > 4:
                        runner_lines.append(
                            "  // tensor rank > 4 is not supported by the current runner ABI"
                        )
                        runner_lines.append("  return -1;")
                        step_failed = True
                        continue

                    elem_cpp_type = self._cpp_scalar_type(signature_type[1:])
                    offset_elems = int(buffer_entry.get("layout_offset_hint", 0))
                    runner_lines.extend(
                        [
                            f"  auto arg{arg_index}_base = "
                            f"reinterpret_cast<{elem_cpp_type}*>({pointer_expr});",
                            f"  auto desc{arg_index} = "
                            f"StridedMemRefType<{elem_cpp_type}, 4>{{}};",
                            f"  desc{arg_index}.basePtr = arg{arg_index}_base;",
                            f"  desc{arg_index}.data = arg{arg_index}_base + "
                            f"static_cast<int64_t>({offset_elems});",
                            f"  desc{arg_index}.offset = 0;",
                        ]
                    )
                    for dim, size_value in enumerate(size_hint):
                        stride_value = (
                            stride_hint[dim] if dim < len(stride_hint) else 1
                        ) or 1
                        runner_lines.extend(
                            [
                                f"  desc{arg_index}.sizes[{dim}] = "
                                f"static_cast<int64_t>({int(size_value)});",
                                f"  desc{arg_index}.strides[{dim}] = "
                                f"static_cast<int64_t>({int(stride_value)});",
                            ]
                        )
                    runner_lines.append(
                        f"  UnrankedMemRefType<{elem_cpp_type}> arg{arg_index}"
                        f"{{static_cast<int64_t>({rank}), &desc{arg_index}}};"
                    )
                elif kind in {"constant", "graph_input", "buffer"}:
                    name = arg.get("name", "unknown")
                    pointer_expr = "nullptr"
                    source_bound = False
                    buffer_entry: Optional[dict[str, Any]] = None
                    source_buffer_entry: Optional[dict[str, Any]] = None
                    if kind == "constant":
                        weight_index = weight_index_map.get(name)
                        buffer_entry = self.chipyard_buffers.get(str(name))
                        if weight_index is not None:
                            if emit_runner_debug_comments:
                                runner_lines.append(
                                    "  // "
                                    f"arg{arg_index}: scalar constant "
                                    f"{self._cpp_comment(name)} -> weight_blob + "
                                    f"kChipyardWeights[{weight_index}].offset{arg_type_suffix}"
                                )
                            pointer_expr = (
                                f"weight_blob.data() + kChipyardWeights[{weight_index}].offset"
                            )
                            source_bound = True
                    elif kind == "graph_input":
                        input_index = input_index_map.get(name)
                        buffer_entry = self.chipyard_buffers.get(str(name))
                        if input_index is not None:
                            if emit_runner_debug_comments:
                                runner_lines.append(
                                    "  // "
                                    f"arg{arg_index}: scalar graph_input "
                                    f"{self._cpp_comment(name)} -> input_blob + "
                                    f"kChipyardInputs[{input_index}].offset{arg_type_suffix}"
                                )
                            pointer_expr = (
                                f"input_blob.data() + kChipyardInputs[{input_index}].offset"
                            )
                            source_bound = True
                    else:
                        source_name = self._resolve_chipyard_alias_name(
                            arg.get("alias_of", name)
                        )
                        display_name = (
                            str(name)
                            if str(source_name) == str(name)
                            else f"{name} (alias_of {source_name})"
                        )
                        buffer_entry = self.chipyard_buffers.get(str(name))
                        source_buffer_entry = self.chipyard_buffers.get(str(source_name))
                        source_role = str(
                            (source_buffer_entry or buffer_entry or {}).get(
                                "role", "intermediate"
                            )
                        )
                        if source_role == "constant":
                            weight_index = weight_index_map.get(source_name)
                            if weight_index is not None:
                                if emit_runner_debug_comments:
                                    runner_lines.append(
                                        "  // "
                                        f"arg{arg_index}: scalar buffer "
                                        f"{self._cpp_comment(display_name)} -> weight_blob + "
                                        f"kChipyardWeights[{weight_index}].offset{arg_type_suffix}"
                                    )
                                pointer_expr = (
                                    f"weight_blob.data() + kChipyardWeights[{weight_index}].offset"
                                )
                                source_bound = True
                        elif source_role == "graph_input":
                            input_index = input_index_map.get(source_name)
                            if input_index is not None:
                                if emit_runner_debug_comments:
                                    runner_lines.append(
                                        "  // "
                                        f"arg{arg_index}: scalar buffer "
                                        f"{self._cpp_comment(display_name)} -> input_blob + "
                                        f"kChipyardInputs[{input_index}].offset{arg_type_suffix}"
                                    )
                                pointer_expr = (
                                    f"input_blob.data() + kChipyardInputs[{input_index}].offset"
                                )
                                source_bound = True
                        else:
                            buffer_index = buffer_index_map.get(source_name)
                            if buffer_index is not None:
                                if emit_runner_debug_comments:
                                    runner_lines.append(
                                        "  // "
                                        f"arg{arg_index}: scalar buffer "
                                        f"{self._cpp_comment(display_name)} -> buffers[{buffer_index}]"
                                        f"{arg_type_suffix}"
                                    )
                                runner_lines.append(
                                    "  if (ensure_buffer_allocated("
                                    f"buffers, static_cast<int32_t>({buffer_index})) != 0) return -1;"
                                )
                                pointer_expr = f"buffers[{buffer_index}]"
                                source_bound = True

                    if buffer_entry is None:
                        buffer_entry = source_buffer_entry
                    if buffer_entry is None or not source_bound:
                        runner_lines.append("  // missing buffer metadata for scalar argument")
                        runner_lines.append("  return -1;")
                        step_failed = True
                    else:
                        size_hint = buffer_entry.get("size_hint", [])
                        if not isinstance(size_hint, list):
                            size_hint = []
                        numel_hint = 1
                        for size_value in size_hint:
                            numel_hint *= int(size_value)
                        if numel_hint != 1:
                            runner_lines.append(
                                "  // tensor argument in scalar position must have exactly one element"
                            )
                            runner_lines.append("  return -1;")
                            step_failed = True
                        else:
                            elem_cpp_type = self._cpp_scalar_type(signature_type)
                            offset_elems = int(buffer_entry.get("layout_offset_hint", 0))
                            runner_lines.extend(
                                [
                                    f"  auto arg{arg_index}_ptr = "
                                    f"reinterpret_cast<const {elem_cpp_type}*>({pointer_expr});",
                                    f"  {elem_cpp_type} arg{arg_index} = "
                                    f"arg{arg_index}_ptr[static_cast<int64_t>({offset_elems})];",
                                ]
                            )
                elif kind == "scalar":
                    if emit_runner_debug_comments:
                        runner_lines.append(
                            "  // "
                            f"arg{arg_index}: scalar {self._cpp_comment(arg.get('value'))}"
                            f"{arg_type_suffix}"
                        )
                    runner_lines.append(
                        f"  {self._cpp_scalar_type(signature_type)} arg{arg_index} = "
                        f"{self._cpp_scalar_literal(arg.get('value'), signature_type)};"
                    )
                else:
                    value = arg.get("expr", arg)
                    runner_lines.append(
                        "  // "
                        f"arg{arg_index}: {self._cpp_comment(kind)} "
                        f"{self._cpp_comment(value)}{arg_type_suffix}"
                    )
                    runner_lines.append("  // unresolved symbolic launch argument")
                    runner_lines.append("  return -1;")
                    step_failed = True

                if (
                    not step_failed
                    and arg_index < len(step_arg_names)
                    and arg_name.isidentifier()
                    and not (signature_type is not None and signature_type.startswith("*"))
                ):
                    runner_lines.append(f"  auto {arg_name} = arg{arg_index};")

            if isinstance(step_triton_meta, dict):
                raw_constants = step_triton_meta.get("constants", {})
                if isinstance(raw_constants, dict):
                    bound_names = {
                        name
                        for name in step_arg_names[: len(step_args)]
                        if isinstance(name, str)
                    }
                    for raw_name, raw_value in raw_constants.items():
                        name = str(raw_name)
                        if not name.isidentifier() or name in bound_names:
                            continue
                        runner_lines.append(
                            f"  const auto {name} = {self._cpp_untyped_scalar_literal(raw_value)};"
                        )

            if step_failed:
                runner_lines.extend(["}", ""])
                continue

            step_arg_index_by_name: dict[str, int] = {}
            for arg_index, arg_name in enumerate(step_arg_names[: len(step_args)]):
                step_arg_index_by_name.setdefault(arg_name, arg_index)

            call_locals = []
            missing_call_binding = False
            for runtime_name, signature_type in signature_items:
                arg_index = step_arg_index_by_name.get(runtime_name)
                if arg_index is None:
                    runner_lines.extend(
                        [
                            "  // missing runtime arg binding for the lowered kernel signature",
                            "  return -1;",
                            "}",
                            "",
                        ]
                    )
                    missing_call_binding = True
                    break
                if signature_type.startswith("*"):
                    call_locals.extend(
                        [f"arg{arg_index}.rank", f"arg{arg_index}.descriptor"]
                    )
                else:
                    call_locals.append(f"arg{arg_index}")
            if missing_call_binding:
                continue
            call_locals.extend(["gridX", "gridY", "gridZ", "pidX", "pidY", "pidZ"])
            site_choice_entries: list[dict[str, Any]] = []
            if step_autotune_site is not None:
                if bool(step_autotune_site.get("dispatch_supported", False)):
                    site_choice_entries = [
                        choice
                        for choice in step_autotune_site.get("choices", [])
                        if isinstance(choice, dict) and choice.get("kernel_name")
                    ]
            if site_choice_entries:
                runner_lines.append("  const std::uint64_t cycle_start = rdcycle();")
                runner_lines.append("  switch (candidate_index) {")
                for choice_index, choice in enumerate(site_choice_entries):
                    candidate_kernel_name = str(choice.get("kernel_name", kernel_name))
                    candidate_signature_items = list(
                        choice.get("signature_items", signature_items)
                    )
                    candidate_call_locals: list[str] = []
                    candidate_missing_binding = False
                    for runtime_name, candidate_signature_type in candidate_signature_items:
                        arg_index = step_arg_index_by_name.get(runtime_name)
                        if arg_index is None:
                            candidate_missing_binding = True
                            break
                        if candidate_signature_type.startswith("*"):
                            candidate_call_locals.extend(
                                [f"arg{arg_index}.rank", f"arg{arg_index}.descriptor"]
                            )
                        else:
                            candidate_call_locals.append(f"arg{arg_index}")
                    candidate_call_locals.extend(
                        ["gridX", "gridY", "gridZ", "pidX", "pidY", "pidZ"]
                    )
                    candidate_grid_args = self._concrete_grid_args(choice)
                    candidate_grid_expr = (
                        None
                        if candidate_grid_args is not None
                        else self._materialize_grid_placeholders(
                            self._kernel_grid_expr(choice),
                            step_arg_index_by_name,
                            len(step_args),
                        )
                    )
                    runner_lines.append(f"  case {choice_index}: {{")
                    if candidate_missing_binding:
                        runner_lines.extend(
                            [
                                "    // candidate runtime signature does not match this launch step",
                                "    return -1;",
                                "  }",
                            ]
                        )
                        continue
                    if candidate_grid_args is not None:
                        runner_lines.extend(
                            [
                                f"    uint32_t grid_0 = {candidate_grid_args[0]};",
                                f"    uint32_t grid_1 = {candidate_grid_args[1]};",
                                f"    uint32_t grid_2 = {candidate_grid_args[2]};",
                            ]
                        )
                    elif candidate_grid_expr is None:
                        runner_lines.extend(
                            [
                                "    // missing candidate Triton grid metadata; defaulting to a 1x1x1 launch",
                                "    uint32_t grid_0 = 1;",
                                "    uint32_t grid_1 = 1;",
                                "    uint32_t grid_2 = 1;",
                            ]
                        )
                    else:
                        runner_lines.extend(
                            [
                                f"    {line}"
                                for line in getattr(candidate_grid_expr, "prefix", [])
                            ]
                        )
                        runner_lines.extend(
                            [
                                f"    uint32_t grid_0 = {candidate_grid_expr.x_grid};",
                                f"    uint32_t grid_1 = {candidate_grid_expr.y_grid};",
                                f"    uint32_t grid_2 = {candidate_grid_expr.z_grid};",
                            ]
                        )
                    runner_lines.extend(
                        [
                            "    const int32_t gridX = static_cast<int32_t>(grid_0);",
                            "    const int32_t gridY = static_cast<int32_t>(grid_1);",
                            "    const int32_t gridZ = static_cast<int32_t>(grid_2);",
                            "    for (int32_t pidX = 0; pidX < gridX; ++pidX) {",
                            "      for (int32_t pidY = 0; pidY < gridY; ++pidY) {",
                            "        for (int32_t pidZ = 0; pidZ < gridZ; ++pidZ) {",
                            f"          {candidate_kernel_name}({', '.join(candidate_call_locals)});"
                            if candidate_call_locals
                            else f"          {candidate_kernel_name}();",
                            "        }",
                            "      }",
                            "    }",
                            "    break;",
                            "  }",
                        ]
                    )
                runner_lines.extend(
                    [
                        "  default:",
                        "    return -1;",
                        "  }",
                        "  const std::uint64_t cycle_end = rdcycle();",
                        "  if (total_cycles != nullptr) {",
                        "    *total_cycles += (cycle_end - cycle_start);",
                        "  }",
                        "  return 0;",
                        "}",
                        "",
                    ]
                )
                continue

            grid_expr = self._materialize_grid_placeholders(
                self._kernel_grid_expr(kernel_info),
                step_arg_index_by_name,
                len(step_args),
            )
            if grid_expr is None:
                runner_lines.extend(
                    [
                        "  // missing selected Triton grid metadata; defaulting to a 1x1x1 launch",
                        "  uint32_t grid_0 = 1;",
                        "  uint32_t grid_1 = 1;",
                        "  uint32_t grid_2 = 1;",
                    ]
                )
            else:
                runner_lines.extend(
                    [f"  {line}" for line in getattr(grid_expr, "prefix", [])]
                )
                runner_lines.extend(
                    [
                        f"  uint32_t grid_0 = {grid_expr.x_grid};",
                        f"  uint32_t grid_1 = {grid_expr.y_grid};",
                        f"  uint32_t grid_2 = {grid_expr.z_grid};",
                    ]
                )
            runner_lines.extend(
                [
                    "  const int32_t gridX = static_cast<int32_t>(grid_0);",
                    "  const int32_t gridY = static_cast<int32_t>(grid_1);",
                    "  const int32_t gridZ = static_cast<int32_t>(grid_2);",
                    "  const std::uint64_t cycle_start = rdcycle();",
                    "  for (int32_t pidX = 0; pidX < gridX; ++pidX) {",
                    "    for (int32_t pidY = 0; pidY < gridY; ++pidY) {",
                    "      for (int32_t pidZ = 0; pidZ < gridZ; ++pidZ) {",
                    f"        {kernel_name}({', '.join(call_locals)});"
                    if call_locals
                    else f"        {kernel_name}();",
                    "      }",
                    "    }",
                    "  }",
                    "  const std::uint64_t cycle_end = rdcycle();",
                    "  if (total_cycles != nullptr) {",
                    "    *total_cycles += (cycle_end - cycle_start);",
                    "  }",
                    "  return 0;",
                    "}",
                    "",
                ]
            )

        autotune_site_entries: list[str] = []
        if ordered_deferred_autotune_sites:
            for site_index, site in enumerate(ordered_deferred_autotune_sites):
                site_id = str(site.get("site_id", f"site_{site_index}"))
                step_index = int(site.get("step_index", -1))
                default_choice_index = int(site.get("default_choice_index", 0))
                step_kernel_name = str(site.get("step_kernel_name", "unknown_kernel"))
                dispatch_supported = bool(site.get("dispatch_supported", False))
                dispatch_reason = str(site.get("dispatch_reason", ""))
                site_choices = [
                    choice
                    for choice in site.get("choices", [])
                    if isinstance(choice, dict) and choice.get("kernel_name")
                ]
                candidate_array_expr = "nullptr"
                if site_choices:
                    candidate_array_name = (
                        f"kChipyardAutotuneSite{site_index}Candidates"
                    )
                    runner_lines.extend(
                        [
                            "static const ChipyardAutotuneCandidate "
                            f"{candidate_array_name}[] = {{",
                            *[
                                "  {"
                                f"static_cast<int32_t>({choice_index}), "
                                f'"{self._cpp_comment(choice.get("kernel_name", "unknown_kernel"))}"'
                                "},"
                                for choice_index, choice in enumerate(site_choices)
                            ],
                            "};",
                            "",
                        ]
                    )
                    candidate_array_expr = candidate_array_name
                autotune_site_entries.append(
                    "  {"
                    f"static_cast<std::size_t>({site_index}), "
                    f"static_cast<int32_t>({default_choice_index}), "
                    f"static_cast<int32_t>({1 if dispatch_supported else 0}), "
                    f'"{self._cpp_comment(site_id)}", '
                    f'"{self._cpp_comment(dispatch_reason)}", '
                    f'"{self._cpp_comment(step_kernel_name)}", '
                    f"static_cast<std::size_t>({len(site_choices)}), "
                    f"{candidate_array_expr}, "
                    f"&launch_step_{step_index}"
                    "},"
                )
            runner_lines.extend(
                [
                    "static const ChipyardAutotuneSitePlan kChipyardAutotuneSites[] = {",
                    *autotune_site_entries,
                    "};",
                    "",
                ]
            )
        else:
            runner_lines.extend(
                [
                    "static const ChipyardAutotuneSitePlan* kChipyardAutotuneSites = nullptr;",
                    "",
                ]
            )

        step_plan_entries: list[str] = []
        for step in self.chipyard_plan:
            step_index = int(step["index"])
            step_kind = step.get("kind")
            if step_kind == "alloc":
                buffer_name = step.get("name")
                buffer_index = buffer_index_map.get(buffer_name)
                if buffer_index is None:
                    continue
                alias_source_name = self._resolve_chipyard_alias_name(buffer_name)
                if str(alias_source_name) != str(buffer_name):
                    continue
                step_plan_entries.append(
                    "  {ChipyardStepKind::Alloc, "
                    f"static_cast<int32_t>({buffer_index}), "
                    "static_cast<int32_t>(-1), nullptr, nullptr},"
                )
            elif step_kind == "free":
                buffer_name = step.get("name")
                buffer_index = buffer_index_map.get(buffer_name)
                if buffer_index is None:
                    continue
                buffer_entry = self.chipyard_buffers.get(str(buffer_name), {})
                buffer_role = str(buffer_entry.get("role", "intermediate"))
                if buffer_role in {"graph_input", "constant"}:
                    continue
                alias_source_name = self._resolve_chipyard_alias_name(buffer_name)
                if str(alias_source_name) != str(buffer_name):
                    continue
                step_plan_entries.append(
                    "  {ChipyardStepKind::Free, "
                    f"static_cast<int32_t>({buffer_index}), "
                    "static_cast<int32_t>(-1), nullptr, nullptr},"
                )
            elif step_kind == "launch":
                site_index = deferred_autotune_site_index_by_step.get(step_index)
                step_plan_entries.append(
                    "  {ChipyardStepKind::Launch, "
                    "static_cast<int32_t>(-1), "
                    f"static_cast<int32_t>({site_index if site_index is not None else -1}), "
                    f"&launch_step_{step_index}, nullptr"
                    "},"
                )
            elif step_kind == "avg_pool2d":
                step_plan_entries.append(
                    "  {ChipyardStepKind::AvgPool2d, "
                    "static_cast<int32_t>(-1), "
                    "static_cast<int32_t>(-1), "
                    "nullptr, "
                    f"&avg_pool2d_step_{step_index}"
                    "},"
                )

        runner_lines.extend(
            [
                f"constexpr std::size_t kChipyardExecutableStepCount = {len(step_plan_entries)};",
                "",
            ]
        )
        if step_plan_entries:
            runner_lines.extend(
                [
                    "static const ChipyardStepPlan kChipyardExecutableSteps[] = {",
                    *step_plan_entries,
                    "};",
                    "",
                ]
            )
        else:
            runner_lines.extend(
                [
                    "static const ChipyardStepPlan* kChipyardExecutableSteps = nullptr;",
                    "",
                ]
            )

        runner_lines.extend(
            [
                "static const char* chipyard_autotune_kernel_name(",
                "    const ChipyardAutotuneSitePlan& site,",
                "    int32_t candidate_index) {",
                "  if (site.dispatch_supported == 0) {",
                "    return site.step_kernel_name;",
                "  }",
                "  for (std::size_t candidate_offset = 0;",
                "       candidate_offset < site.candidate_count;",
                "       ++candidate_offset) {",
                "    const auto& candidate = site.candidates[candidate_offset];",
                "    if (candidate.candidate_index == candidate_index) {",
                "      return candidate.kernel_name;",
                "    }",
                "  }",
                '  return "unknown_kernel";',
                "}",
                "",
                "static int chipyard_autotune_site(",
                "    RunnerState& state,",
                "    const ChipyardAutotuneSitePlan& site,",
                "    std::uint64_t* autotune_cycles) {",
                "  int32_t chosen_index = site.default_choice_index;",
                "  bool have_best = false;",
                "  std::uint64_t best_cycles = 0;",
                "  if (site.launch_fn == nullptr) {",
                "    return -1;",
                "  }",
                "  if (site.dispatch_supported != 0) {",
                "    for (std::size_t candidate_offset = 0;",
                "         candidate_offset < site.candidate_count;",
                "         ++candidate_offset) {",
                "      const int32_t candidate_index =",
                "          site.candidates[candidate_offset].candidate_index;",
                "      std::uint64_t candidate_cycles = 0;",
                "      if (site.launch_fn(state, candidate_index, &candidate_cycles) != 0) {",
                "        return -1;",
                "      }",
                "      if (autotune_cycles != nullptr) {",
                "        *autotune_cycles += candidate_cycles;",
                "      }",
                "      if (!have_best || candidate_cycles < best_cycles) {",
                "        chosen_index = candidate_index;",
                "        best_cycles = candidate_cycles;",
                "        have_best = true;",
                "      }",
                "    }",
                "    if (!have_best) {",
                "      return -1;",
                "    }",
                "    if (site.launch_fn(state, chosen_index, nullptr) != 0) {",
                "      return -1;",
                "    }",
                "  } else {",
                "    if (site.launch_fn(state, chosen_index, &best_cycles) != 0) {",
                "      return -1;",
                "    }",
                "    if (autotune_cycles != nullptr) {",
                "      *autotune_cycles += best_cycles;",
                "    }",
                "  }",
                "  if (site.site_index < state.best_kernel_indices.size()) {",
                "    state.best_kernel_indices[site.site_index] = chosen_index;",
                "  }",
                '  std::printf("autotune_site=%zu site_id=%s dispatch_supported=%d best_candidate=%d best_kernel=%s best_cycles=%llu\\n",',
                "      site.site_index,",
                "      site.site_id,",
                "      static_cast<int>(site.dispatch_supported),",
                "      static_cast<int>(chosen_index),",
                "      chipyard_autotune_kernel_name(site, chosen_index),",
                "      static_cast<unsigned long long>(best_cycles));",
                "  if (site.dispatch_reason != nullptr && site.dispatch_reason[0] != '\\0') {",
                '    std::printf("autotune_site_reason=%s\\n", site.dispatch_reason);',
                "  }",
                "  return 0;",
                "}",
                "",
                "static int execute_chipyard_step(",
                "    const ChipyardStepPlan& step,",
                "    RunnerState& state,",
                "    bool allow_autotune,",
                "    std::uint64_t* autotune_kernel_cycles,",
                "    std::uint64_t* model_kernel_cycles) {",
                "  auto& buffers = state.buffers;",
                "  switch (step.kind) {",
                "    case ChipyardStepKind::Alloc:",
                "      return ensure_buffer_allocated(buffers, step.buffer_index);",
                "    case ChipyardStepKind::Free:",
                "      if (step.buffer_index < 0) {",
                "        return -1;",
                "      }",
                "      if (static_cast<std::size_t>(step.buffer_index) >= buffers.size()) {",
                "        return -1;",
                "      }",
                "      std::free(buffers[step.buffer_index]);",
                "      buffers[step.buffer_index] = nullptr;",
                "      return 0;",
                "    case ChipyardStepKind::Launch: {",
                "      if (step.launch_fn == nullptr) {",
                "        return -1;",
                "      }",
                "      if (step.autotune_site_index >= 0) {",
                "        if (static_cast<std::size_t>(step.autotune_site_index) >=",
                "            kChipyardAutotuneSiteCount) {",
                "          return -1;",
                "        }",
                "        const auto& site = kChipyardAutotuneSites[step.autotune_site_index];",
                "        int32_t candidate_index = site.default_choice_index;",
                "        if (static_cast<std::size_t>(step.autotune_site_index) <",
                "            state.best_kernel_indices.size()) {",
                "          candidate_index =",
                "              state.best_kernel_indices[step.autotune_site_index];",
                "        }",
                "        if (candidate_index < 0) {",
                "          if (!allow_autotune) {",
                "            candidate_index = site.default_choice_index;",
                "          } else {",
                "            return chipyard_autotune_site(",
                "                state, site, autotune_kernel_cycles);",
                "          }",
                "        }",
                "        return step.launch_fn(state, candidate_index, model_kernel_cycles);",
                "      }",
                "      return step.launch_fn(",
                "          state, static_cast<int32_t>(0), model_kernel_cycles);",
                "    }",
                "    case ChipyardStepKind::AvgPool2d:",
                "      if (step.extern_fn == nullptr) {",
                "        return -1;",
                "      }",
                "      return step.extern_fn(state, model_kernel_cycles);",
                "  }",
                "  return -1;",
                "}",
                "",
                "static void print_best_kernel_table(const RunnerState& state) {",
                "  if (kChipyardAutotuneSiteCount == 0) {",
                "    return;",
                "  }",
                '  std::printf("best_kernel_table_begin count=%zu\\n",',
                "      static_cast<std::size_t>(kChipyardAutotuneSiteCount));",
                "  for (std::size_t site_index = 0;",
                "       site_index < kChipyardAutotuneSiteCount;",
                "       ++site_index) {",
                "    const auto& site = kChipyardAutotuneSites[site_index];",
                "    int32_t chosen_index = site.default_choice_index;",
                "    if (site_index < state.best_kernel_indices.size() &&",
                "        state.best_kernel_indices[site_index] >= 0) {",
                "      chosen_index = state.best_kernel_indices[site_index];",
                "    }",
                '    std::printf("best_kernel_table site=%zu site_id=%s candidate_count=%d default_candidate=%d candidate=%d dispatch_supported=%d kernel=%s\\n",',
                "        site_index,",
                "        site.site_id,",
                "        static_cast<int>(site.candidate_count),",
                "        static_cast<int>(site.default_choice_index),",
                "        static_cast<int>(chosen_index),",
                "        static_cast<int>(site.dispatch_supported),",
                "        chipyard_autotune_kernel_name(site, chosen_index));",
                "  }",
                '  std::printf("best_kernel_table_end\\n");',
                "}",
                "",
                "static int execute_model_steps(",
                "    RunnerState& state,",
                "    const char* outputs_path,",
                "    bool capture_outputs,",
                "    bool allow_autotune,",
                "    std::uint64_t* autotune_kernel_cycles,",
                "    std::uint64_t* model_kernel_cycles) {",
                "  for (std::size_t step_index = 0;",
                "       step_index < kChipyardExecutableStepCount;",
                "       ++step_index) {",
                "    if (execute_chipyard_step(",
                "            kChipyardExecutableSteps[step_index],",
                "            state,",
                "            allow_autotune,",
                "            autotune_kernel_cycles,",
                "            model_kernel_cycles) != 0) {",
                "      return -1;",
                "    }",
                "  }",
            ]
        )

        if outputs:
            runner_lines.extend(
                [
                    "  if (capture_outputs) {",
                    f"    state.output_blob.resize(static_cast<std::size_t>({total_output_bytes}));",
                ]
            )
            for output_index, output_entry in enumerate(outputs):
                output_name = output_entry["name"]
                output_buffer = self.chipyard_buffers.get(str(output_name), {})
                output_source_name = self._resolve_chipyard_alias_name(output_name)
                output_source_buffer = self.chipyard_buffers.get(
                    str(output_source_name), output_buffer
                )
                output_role = str(output_source_buffer.get("role", "intermediate"))
                pointer_expr = "nullptr"
                if output_role == "constant":
                    weight_index = weight_index_map.get(output_source_name)
                    if weight_index is not None:
                        pointer_expr = (
                            f"state.weight_blob.data() + kChipyardWeights[{weight_index}].offset"
                        )
                elif output_role == "graph_input":
                    input_index = input_index_map.get(output_source_name)
                    if input_index is not None:
                        pointer_expr = (
                            f"state.input_blob.data() + kChipyardInputs[{input_index}].offset"
                        )
                else:
                    buffer_index = buffer_index_map.get(output_source_name)
                    if buffer_index is not None:
                        pointer_expr = f"state.buffers[{buffer_index}]"
                runner_lines.extend(
                    [
                        f"    if ({pointer_expr} == nullptr && "
                        f"kChipyardOutputs[{output_index}].nbytes != 0) {{",
                        "      return -1;",
                        "    }",
                        f"    if (kChipyardOutputs[{output_index}].nbytes != 0) {{",
                        "      std::memcpy(",
                        f"          state.output_blob.data() + kChipyardOutputs[{output_index}].offset,",
                        f"          {pointer_expr},",
                        f"          kChipyardOutputs[{output_index}].nbytes);",
                        "    }",
                    ]
                )
            runner_lines.extend(
                [
                    "    int output_status = store_external_blob(outputs_path, state.output_blob);",
                    "    if (output_status != 0) {",
                    "      return -1;",
                    "    }",
                    "  }",
                ]
            )
        else:
            runner_lines.extend(
                [
                    "  (void)outputs_path;",
                    "  (void)capture_outputs;",
                ]
            )

        runner_lines.extend(
            [
                "  return 0;",
                "}",
                "",
                "static int autotune(",
                "    RunnerState& state,",
                "    std::uint64_t* autotune_kernel_cycles) {",
                "  state.best_kernel_indices.assign(",
                "      kChipyardAutotuneSiteCount, static_cast<int32_t>(-1));",
                "  if (autotune_kernel_cycles != nullptr) {",
                "    *autotune_kernel_cycles = 0;",
                "  }",
                "  reset_runner_state_buffers(state);",
                "  const int autotune_status = execute_model_steps(",
                "      state, nullptr, false, true, autotune_kernel_cycles, nullptr);",
                "  if (autotune_status != 0) {",
                "    reset_runner_state_buffers(state);",
                "    return autotune_status;",
                "  }",
                "  print_best_kernel_table(state);",
                "  reset_runner_state_buffers(state);",
                "  return 0;",
                "}",
                "",
                "static int run_model(",
                "    RunnerState& state,",
                "    const char* outputs_path,",
                "    bool capture_outputs,",
                "    std::uint64_t* model_kernel_cycles) {",
                "  if (model_kernel_cycles != nullptr) {",
                "    *model_kernel_cycles = 0;",
                "  }",
                "  reset_runner_state_buffers(state);",
                "  const int model_status = execute_model_steps(",
                "      state, outputs_path, capture_outputs, false, nullptr, model_kernel_cycles);",
                "  reset_runner_state_buffers(state);",
                "  return model_status;",
                "}",
                "",
                "int run_chipyard_model(",
                "    const char* inputs_path,",
                "    const char* weights_path,",
                "    const char* outputs_path) {",
                "  RunnerState state;",
                "  std::uint64_t autotune_kernel_cycles = 0;",
                "  std::uint64_t model_kernel_cycles_sum = 0;",
            ]
        )

        if inputs:
            runner_lines.extend(
                [
                    "  int input_status = load_external_blob(",
                    "      inputs_path,",
                    f"      static_cast<std::size_t>({total_input_bytes}),",
                    "      state.input_blob);",
                    "  if (input_status != 0) {",
                    "    reset_runner_state_buffers(state);",
                    "    return 20 + input_status;",
                    "  }",
                ]
            )

        if weights:
            runner_lines.extend(
                [
                    "  int weight_status = load_external_blob(",
                    "      weights_path,",
                    f"      static_cast<std::size_t>({total_weight_bytes}),",
                    "      state.weight_blob);",
                    "  if (weight_status != 0) {",
                    "    reset_runner_state_buffers(state);",
                    "    return -1;",
                    "  }",
                ]
            )
        if outputs:
            runner_lines.extend(
                [
                    "  if (outputs_path == nullptr) {",
                    "    reset_runner_state_buffers(state);",
                    "    return -1;",
                    "  }",
                ]
            )

        runner_lines.extend(
            [
                "  const int autotune_status = autotune(",
                "      state, &autotune_kernel_cycles);",
                "  if (autotune_status != 0) {",
                "    reset_runner_state_buffers(state);",
                "    return autotune_status;",
                "  }",
                "",
                "  for (int32_t model_run = 0; model_run < kChipyardModelRepeatCount; ++model_run) {",
                "    std::uint64_t model_kernel_cycles = 0;",
                "    int model_status = run_model(",
                "        state,",
                "        outputs_path,",
                "        model_run + 1 == kChipyardModelRepeatCount,",
                "        &model_kernel_cycles);",
                "    if (model_status != 0) {",
                "      reset_runner_state_buffers(state);",
                "      return model_status;",
                "    }",
                "    model_kernel_cycles_sum += model_kernel_cycles;",
                '    std::printf("model_run=%d/%d total_kernel_cycles=%llu\\n",',
                "        static_cast<int>(model_run + 1),",
                "        static_cast<int>(kChipyardModelRepeatCount),",
                "        static_cast<unsigned long long>(model_kernel_cycles));",
                "  }",
                "  const std::uint64_t total_kernel_cycles_avg =",
                "      kChipyardModelRepeatCount > 0",
                "          ? (model_kernel_cycles_sum /",
                "             static_cast<std::uint64_t>(kChipyardModelRepeatCount))",
                "          : 0;",
                "  const double total_kernel_cycles_avg_fp =",
                "      kChipyardModelRepeatCount > 0",
                "          ? (static_cast<double>(model_kernel_cycles_sum) /",
                "             static_cast<double>(kChipyardModelRepeatCount))",
                "          : 0.0;",
                '  std::printf("autotune_kernel_cycles=%llu\\n",',
                "      static_cast<unsigned long long>(autotune_kernel_cycles));",
                '  std::printf("model_repeat_count=%d\\n",',
                "      static_cast<int>(kChipyardModelRepeatCount));",
                '  std::printf("total_kernel_cycles_sum=%llu\\n",',
                "      static_cast<unsigned long long>(model_kernel_cycles_sum));",
                '  std::printf("total_kernel_cycles=%llu\\n",',
                "      static_cast<unsigned long long>(total_kernel_cycles_avg));",
                '  std::printf("total_kernel_cycles_avg=%.2f\\n",',
                "      total_kernel_cycles_avg_fp);",
                "  reset_runner_state_buffers(state);",
                "  return 0;",
                "}",
                "",
                "}  // namespace torch::inductor",
                "",
                "int main(int argc, char** argv) {",
                "  const char* inputs_path = argc > 1 ? argv[1] : nullptr;",
                "  const char* weights_path = argc > 2 ? argv[2] : nullptr;",
                "  const char* outputs_path = argc > 3 ? argv[3] : nullptr;",
                "  return torch::inductor::run_chipyard_model(",
                "      inputs_path, weights_path, outputs_path);",
                "}",
                "",
            ]
        )
        runner_path = chipyard_named_write("\n".join(runner_lines), "runner.cpp")
        build_artifacts = emit_chipyard_model_build_artifacts(
            runner_cpp_path=runner_path,
            model_spec=model_spec,
        )
        run_artifacts = emit_chipyard_run_artifacts(
            model_spec=build_artifacts.materialized_model_spec,
            build_script_path=build_artifacts.build_script_path,
            output_elf_path=build_artifacts.output_elf_path,
            weights_blob_path=self.chipyard_weights_blob_path,
        )
        self.chipyard_run_script_path = run_artifacts.script_path
        self.chipyard_model_build_script_path = build_artifacts.build_script_path
        self.chipyard_model_elf_path = build_artifacts.output_elf_path
        self.additional_files.extend(
            [
                runner_path,
                run_artifacts.script_path,
                run_artifacts.model_spec_path,
                build_artifacts.build_script_path,
            ]
        )
        if self.chipyard_weights_blob_path is not None:
            self.additional_files.append(self.chipyard_weights_blob_path)
        if build_artifacts.built_output_path is not None:
            self.additional_files.append(build_artifacts.built_output_path)
        output_code_log.info("Chipyard runner stub written to: %s", runner_path)
        output_code_log.info(
            "Chipyard run script written to: %s",
            run_artifacts.script_path,
        )
        output_code_log.info(
            "Chipyard model spec written to: %s",
            run_artifacts.model_spec_path,
        )
        if self.chipyard_weights_blob_path is not None:
            output_code_log.info(
                "Chipyard weights blob written to: %s",
                self.chipyard_weights_blob_path,
            )
        output_code_log.info(
            "Chipyard model build script written to: %s",
            build_artifacts.build_script_path,
        )
        if build_artifacts.built_output_path is not None:
            output_code_log.info(
                "Chipyard model ELF written to: %s",
                build_artifacts.built_output_path,
            )

    def generate(self, is_inference):
        wrapper_code, kernel_decls = super().generate(is_inference)
        output_code_log.info(
            "ChipyardWrapperCodegen.generate reached: plan_steps=%d kernels=%d buffers=%d inference=%s",
            len(self.chipyard_plan),
            len(self.chipyard_kernels),
            len(self.chipyard_buffers),
            bool(is_inference),
        )
        self._emit_chipyard_runner_artifacts(is_inference)
        return wrapper_code, kernel_decls


class CpuWrapperCodegen(PythonWrapperCodegen):
    """
    CPU wrapper constructor that can dispatch to a backend-specific wrapper at
    wrapper creation time without re-registering the CPU device.
    """

    @staticmethod
    def create(
        is_subgraph: bool,
        subgraph_name: Optional[str],
        parent_wrapper: Optional[PythonWrapperCodegen],
        partition_signatures: Optional[ir.GraphPartitionSignature] = None,
    ):
        if (
            not is_subgraph
            and config.cpu_backend == "triton_chipyard"
            and _chipyard_runner_codegen_enabled()
        ):
            return ChipyardWrapperCodegen()
        return PythonWrapperCodegen.create(
            is_subgraph, subgraph_name, parent_wrapper, partition_signatures
        )
