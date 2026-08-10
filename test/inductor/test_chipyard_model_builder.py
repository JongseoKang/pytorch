# Owner(s): ["module: inductor"]
import ast
import os
from pathlib import Path
import types
import unittest


def _load_build_script_source():
    source_path = (
        Path(__file__).resolve().parents[2]
        / "torch"
        / "_inductor"
        / "codegen"
        / "chipyard"
        / "chipyard_model_builder.py"
    )
    module_ast = ast.parse(source_path.read_text(encoding="utf-8"))
    function_node = next(
        node
        for node in module_ast.body
        if isinstance(node, ast.FunctionDef) and node.name == "_build_script_source"
    )
    isolated_module = ast.Module(body=[function_node], type_ignores=[])
    namespace: dict[str, object] = {"os": os}
    exec(compile(isolated_module, str(source_path), "exec"), namespace)
    return types.FunctionType(
        namespace["_build_script_source"].__code__,
        namespace,
        "_build_script_source",
    )


class TestChipyardModelBuilder(unittest.TestCase):
    def test_build_script_enables_openmp_without_static(self):
        build_script_source = _load_build_script_source()
        script = build_script_source(
            runner_cpp_path=os.path.join(os.getcwd(), "runner.cpp"),
            output_path=os.path.join(os.getcwd(), "model.elf"),
            kernel_objects=["/tmp/kernel0.obj", "/tmp/kernel1.obj"],
            missing_kernels=[],
            triton_custom_libraries=[],
            custom_op_libraries=[],
        )

        self.assertIn(
            'CHIPYARD_OMP_NUM_THREADS="${CHIPYARD_OMP_NUM_THREADS:-4}"', script
        )
        self.assertIn('  -lm -fopenmp \\', script)
        self.assertIn(
            '  -DCHIPYARD_OMP_NUM_THREADS="${CHIPYARD_OMP_NUM_THREADS}" \\',
            script,
        )
        self.assertNotIn("-static", script)

    def test_build_script_links_custom_archive_after_kernel_objects(self):
        build_script_source = _load_build_script_source()
        script_dir = os.path.join(os.getcwd(), "artifact")
        custom_archive = os.path.join(script_dir, "kernels", "libpytorch_chipyard.a")
        script = build_script_source(
            runner_cpp_path=os.path.join(script_dir, "runner.cpp"),
            output_path=os.path.join(script_dir, "model.elf"),
            kernel_objects=[os.path.join(script_dir, "kernels", "kernel0.o")],
            missing_kernels=[],
            triton_custom_libraries=[],
            custom_op_libraries=[custom_archive],
        )

        self.assertIn(
            'CUSTOM_OP_LIBRARIES+=("${SCRIPT_DIR}/kernels/libpytorch_chipyard.a")',
            script,
        )
        self.assertLess(
            script.index('  "${KERNEL_OBJECTS[@]}" \\'),
            script.index('  "${CUSTOM_OP_LIBRARIES[@]}" \\'),
        )

    def test_build_script_links_triton_archive_between_objects_and_custom_ops(self):
        build_script_source = _load_build_script_source()
        script_dir = os.path.join(os.getcwd(), "artifact")
        triton_archive = os.path.join(
            script_dir, "kernels", "libtriton_chipyard.a"
        )
        pytorch_archive = os.path.join(
            script_dir, "kernels", "libpytorch_chipyard.a"
        )
        script = build_script_source(
            runner_cpp_path=os.path.join(script_dir, "runner.cpp"),
            output_path=os.path.join(script_dir, "model.elf"),
            kernel_objects=[os.path.join(script_dir, "kernels", "kernel0.o")],
            missing_kernels=[],
            triton_custom_libraries=[triton_archive],
            custom_op_libraries=[pytorch_archive],
        )

        self.assertIn(
            'TRITON_CUSTOM_LIBRARIES+=("${SCRIPT_DIR}/kernels/libtriton_chipyard.a")',
            script,
        )
        object_index = script.index('  "${KERNEL_OBJECTS[@]}" \\')
        triton_index = script.index('  "${TRITON_CUSTOM_LIBRARIES[@]}" \\')
        pytorch_index = script.index('  "${CUSTOM_OP_LIBRARIES[@]}" \\')
        self.assertLess(object_index, triton_index)
        self.assertLess(triton_index, pytorch_index)


if __name__ == "__main__":
    unittest.main()
