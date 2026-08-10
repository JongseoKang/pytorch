# Owner(s): ["module: inductor"]
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import torch
from torch._inductor import config, ir
from torch._inductor.codegen.chipyard.custom_ops import (
    CUSTOM_OP_LIBRARY_ENV,
    _reset_chipyard_custom_ops_for_testing,
    register_chipyard_custom_op,
)
from torch._inductor.codegen.chipyard.chipyard_wrapper import ChipyardWrapperCodegen
from torch._inductor.codegen.wrapper import PythonWrapperCodegen
from torch._inductor.decomposition import decompositions


class TestChipyardCustomOps(unittest.TestCase):
    def setUp(self):
        _reset_chipyard_custom_ops_for_testing()
        self.old_library = os.environ.pop(CUSTOM_OP_LIBRARY_ENV, None)

    def tearDown(self):
        _reset_chipyard_custom_ops_for_testing()
        if self.old_library is None:
            os.environ.pop(CUSTOM_OP_LIBRARY_ENV, None)
        else:
            os.environ[CUSTOM_OP_LIBRARY_ENV] = self.old_library

    def test_conditional_decomposition_route(self):
        @torch.library.custom_op("chipyard_test_route::mv", mutates_args=())
        def custom_mv(matrix: torch.Tensor, vector: torch.Tensor) -> torch.Tensor:
            return torch.mv(matrix, vector) + 1

        register_chipyard_custom_op(
            torch.ops.aten.mv.default,
            custom_mv,
            symbol="chipyard_test_mv",
            supports=lambda matrix, vector: matrix.dtype == torch.float32,
        )

        matrix = torch.randn(4, 4)
        vector = torch.randn(4)
        route = decompositions[torch.ops.aten.mv.default]
        expected = torch.mv(matrix, vector)
        torch.testing.assert_close(route(matrix, vector), expected)

        with tempfile.NamedTemporaryFile(suffix=".a") as archive:
            os.environ[CUSTOM_OP_LIBRARY_ENV] = archive.name
            with config.patch(cpu_backend="triton_chipyard"):
                torch.testing.assert_close(route(matrix, vector), expected + 1)
                matrix_fp64 = matrix.to(torch.float64)
                vector_fp64 = vector.to(torch.float64)
                torch.testing.assert_close(
                    route(matrix_fp64, vector_fp64),
                    torch.mv(matrix_fp64, vector_fp64),
                )

    def test_duplicate_source_registration_is_rejected(self):
        @torch.library.custom_op("chipyard_test_duplicate::mv0", mutates_args=())
        def custom_mv0(matrix: torch.Tensor, vector: torch.Tensor) -> torch.Tensor:
            return torch.mv(matrix, vector)

        @torch.library.custom_op("chipyard_test_duplicate::mv1", mutates_args=())
        def custom_mv1(matrix: torch.Tensor, vector: torch.Tensor) -> torch.Tensor:
            return torch.mv(matrix, vector)

        register_chipyard_custom_op(
            torch.ops.aten.mv.default,
            custom_mv0,
            symbol="chipyard_test_mv0",
        )
        with self.assertRaisesRegex(ValueError, "already registered"):
            register_chipyard_custom_op(
                torch.ops.aten.mv.default,
                custom_mv1,
                symbol="chipyard_test_mv1",
            )

    def test_invalid_symbol_is_rejected(self):
        @torch.library.custom_op("chipyard_test_symbol::mv", mutates_args=())
        def custom_mv(matrix: torch.Tensor, vector: torch.Tensor) -> torch.Tensor:
            return torch.mv(matrix, vector)

        with self.assertRaisesRegex(ValueError, "invalid C symbol"):
            register_chipyard_custom_op(
                torch.ops.aten.mv.default,
                custom_mv,
                symbol="not-a-symbol",
            )

    def test_custom_call_codegen_is_single_call_with_ranked_memrefs(self):
        wrapper = object.__new__(ChipyardWrapperCodegen)
        lines = []
        count = wrapper._emit_chipyard_custom_call_runtime_plans(
            runner_lines=lines,
            custom_call_instances=[
                {
                    "symbol": "chipyard_test_mv",
                    "argument_signature_types": ["*fp32", "*fp32"],
                    "runtime_args": [
                        {"kind": "tensor", "plan_index": 0},
                        {"kind": "tensor", "plan_index": 1},
                    ],
                    "tensor_plans": [
                        {
                            "source_kind": "weight",
                            "source_index": 0,
                            "offset_elems": 0,
                            "rank": 2,
                            "dtype": "fp32",
                            "sizes": [32, 32, 1, 1, 1],
                            "strides": [32, 1, 1, 1, 1],
                        },
                        {
                            "source_kind": "input",
                            "source_index": 0,
                            "offset_elems": 0,
                            "rank": 1,
                            "dtype": "fp32",
                            "sizes": [32, 1, 1, 1, 1],
                            "strides": [1, 1, 1, 1, 1],
                        },
                    ],
                    "scalar_plans": [],
                    "output_plan": {
                        "source_kind": "buffer",
                        "source_index": 0,
                        "offset_elems": 0,
                        "rank": 1,
                        "dtype": "fp32",
                        "sizes": [32, 1, 1, 1, 1],
                        "strides": [1, 1, 1, 1, 1],
                    },
                    "output_signature_type": "*fp32",
                    "output_buffer_index": 0,
                }
            ],
        )
        source = "\n".join(lines)

        self.assertEqual(count, 1)
        self.assertIn("ensure_buffer_allocated", source)
        self.assertIn("StridedMemRefType<float, 2> input_desc_0", source)
        self.assertIn("StridedMemRefType<float, 1> input_desc_1", source)
        self.assertIn("StridedMemRefType<float, 1> output_desc", source)
        self.assertEqual(source.count("  chipyard_test_mv("), 1)
        self.assertNotIn("#pragma omp", source)
        self.assertNotIn("pidX", source)

    def test_fallback_is_recorded_before_wrapper_fx_ir_conversion(self):
        wrapper = object.__new__(ChipyardWrapperCodegen)
        node = object()
        with (
            mock.patch.object(
                ChipyardWrapperCodegen,
                "_record_extern_kernel_alloc_step",
                autospec=True,
            ) as record,
            mock.patch.object(
                PythonWrapperCodegen,
                "generate_fallback_kernel",
                autospec=True,
            ) as parent,
        ):
            wrapper.generate_fallback_kernel(node)  # type: ignore[arg-type]

        record.assert_called_once_with(wrapper, node)
        parent.assert_called_once_with(wrapper, node)

    def test_custom_fallback_records_materialized_multi_output(self):
        wrapper = object.__new__(ChipyardWrapperCodegen)
        wrapper._chipyard_recorded_extern_alloc_ids = set()
        wrapper.chipyard_buffers = {}
        wrapper.chipyard_runner_blockers = []
        output = object()

        def fail_unflatten(*args, **kwargs):
            raise RuntimeError("stop after output selection")

        node = SimpleNamespace(
            python_kernel_name="torch.ops.chipyard_test.mv.default",
            cpp_kernel_name=None,
            op_overload=object(),
            layout=ir.MultiOutputLayout(device=torch.device("cpu")),
            outputs=[output],
            inputs=[],
            constant_args=(),
            unflatten_args=fail_unflatten,
        )
        with (
            mock.patch(
                "torch._inductor.codegen.chipyard.chipyard_wrapper."
                "get_chipyard_custom_op_registration",
                return_value=object(),
            ),
            mock.patch.object(wrapper, "_has_tensor_output", return_value=True),
            mock.patch.object(
                wrapper, "_record_buffer_metadata", return_value="buf1"
            ) as record_buffer,
        ):
            wrapper._record_extern_kernel_alloc_step(node)  # type: ignore[arg-type]

        record_buffer.assert_called_once_with(output, origin="extern_output")
        self.assertIn(
            "failed to reconstruct custom op arguments",
            wrapper.chipyard_runner_blockers[0],
        )

    def test_triton_custom_library_metadata_is_collected(self):
        wrapper = object.__new__(ChipyardWrapperCodegen)
        wrapper.chipyard_triton_custom_libraries = {}
        wrapper.chipyard_runner_blockers = []
        metadata = SimpleNamespace(
            triton_chipyard_custom_library_path="/tmp/libtriton_chipyard.a",
            triton_chipyard_custom_library_sha256="library-sha",
            triton_chipyard_custom_config_path="/tmp/mapping.json",
            triton_chipyard_custom_config_sha256="config-sha",
        )

        wrapper._record_triton_custom_library_metadata(
            SimpleNamespace(metadata=metadata)
        )

        entry = wrapper.chipyard_triton_custom_libraries[
            "/tmp/libtriton_chipyard.a"
        ]
        self.assertEqual(entry["sha256"], "library-sha")
        self.assertEqual(entry["config_sha256"], "config-sha")


if __name__ == "__main__":
    unittest.main()
