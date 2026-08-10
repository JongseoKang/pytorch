# Owner(s): ["module: inductor"]
import json
import tempfile
import unittest
from pathlib import Path

from torch._inductor.codegen.chipyard.extern_calls import (
    _reset_triton_chipyard_extern_call_registry_for_testing,
    freeze_triton_chipyard_extern_call_registry,
    MemRefPattern,
    register_triton_chipyard_extern_call,
)


class TestChipyardExternCalls(unittest.TestCase):
    def setUp(self):
        _reset_triton_chipyard_extern_call_registry_for_testing()
        self.tempdir = tempfile.TemporaryDirectory()
        self.library = Path(self.tempdir.name) / "libtriton_chipyard.a"
        self.library.write_bytes(b"archive")

    def tearDown(self):
        _reset_triton_chipyard_extern_call_registry_for_testing()
        self.tempdir.cleanup()

    def test_decorator_serializes_ordered_type_rules(self):
        vector = MemRefPattern(
            element_type="f32",
            physical_ranks=(2, 1),
            logical_rank=1,
            unit_dims="squeeze_static",
            canonicalize_to_logical_rank=True,
        )
        matrix = MemRefPattern(
            element_type="f32", physical_ranks=(2,), logical_rank=2
        )

        @register_triton_chipyard_extern_call(
            library=self.library,
            target_op="linalg.matmul",
            operands=(vector, matrix, vector),
        )
        def custom_gemv():
            pass

        @register_triton_chipyard_extern_call(
            library=self.library,
            target_op="linalg.matmul",
            operands=(matrix, matrix, matrix),
        )
        def custom_matmul():
            pass

        document = json.loads(freeze_triton_chipyard_extern_call_registry())
        self.assertEqual(document["version"], 2)
        self.assertEqual(Path(document["library"]), self.library.resolve())
        self.assertEqual(len(document["library_sha256"]), 64)
        self.assertEqual(
            [pattern["function"] for pattern in document["patterns"]],
            ["custom_gemv", "custom_matmul"],
        )
        self.assertEqual(
            document["patterns"][0]["operand_types"][0]["physical_ranks"],
            [1, 2],
        )

    def test_registration_after_freeze_is_rejected(self):
        matrix = MemRefPattern(
            element_type="f32", physical_ranks=(2,), logical_rank=2
        )
        freeze_triton_chipyard_extern_call_registry()
        with self.assertRaisesRegex(RuntimeError, "frozen"):
            @register_triton_chipyard_extern_call(
                library=self.library,
                target_op="linalg.matmul",
                operands=(matrix, matrix, matrix),
            )
            def too_late():
                pass


if __name__ == "__main__":
    unittest.main()
