# Owner(s): ["module: inductor"]
import ast
import os
from pathlib import Path
import subprocess
import tempfile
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
    def test_build_script_selects_firesim_or_spike_link_flags(self):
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
        self.assertIn("CHIPYARD_LINK_FLAGS=(-lm -fopenmp)", script)
        self.assertIn(
            'if [[ "${PYTORCH_CHIPYARD_SPIKE_EXECUTABLE:-0}" == "1" ]]; then',
            script,
        )
        self.assertIn("  CHIPYARD_OMP_NUM_THREADS=1", script)
        self.assertIn("  CHIPYARD_LINK_FLAGS=(-static -lm)", script)
        self.assertIn('  "${CHIPYARD_LINK_FLAGS[@]}" \\', script)
        self.assertIn(
            '  -DCHIPYARD_OMP_NUM_THREADS="${CHIPYARD_OMP_NUM_THREADS}" \\',
            script,
        )

    def test_generated_build_script_applies_spike_settings_only_when_enabled(self):
        build_script_source = _load_build_script_source()

        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            script_path = temp_path / "build.sh"
            script_path.write_text(
                build_script_source(
                    runner_cpp_path=str(temp_path / "runner.cpp"),
                    output_path=str(temp_path / "model.elf"),
                    kernel_objects=[str(temp_path / "kernel0.obj")],
                    missing_kernels=[],
                    triton_custom_libraries=[],
                    custom_op_libraries=[],
                ),
                encoding="utf-8",
            )

            fake_bin = temp_path / "bin"
            fake_bin.mkdir()
            fake_conda_base = temp_path / "conda"
            conda_hook = fake_conda_base / "etc" / "profile.d" / "conda.sh"
            conda_hook.parent.mkdir(parents=True)
            conda_hook.write_text("", encoding="utf-8")
            chipyard_env = temp_path / "env.sh"
            chipyard_env.write_text("", encoding="utf-8")

            fake_conda = fake_bin / "conda"
            fake_conda.write_text(
                "#!/usr/bin/env bash\n"
                'printf "%s\\n" "${FAKE_CONDA_BASE:?}"\n',
                encoding="utf-8",
            )
            fake_conda.chmod(0o755)

            fake_compiler = fake_bin / "riscv64-unknown-linux-gnu-g++"
            fake_compiler.write_text(
                "#!/usr/bin/env bash\n"
                'printf "%s\\n" "$@" > "${CAPTURE_ARGS:?}"\n',
                encoding="utf-8",
            )
            fake_compiler.chmod(0o755)

            base_env = os.environ.copy()
            base_env.update(
                {
                    "PATH": f"{fake_bin}{os.pathsep}{base_env['PATH']}",
                    "FAKE_CONDA_BASE": str(fake_conda_base),
                    "CHIPYARD_ENV_PATH": str(chipyard_env),
                    "LLVM_PROJECT_PATH": str(temp_path / "llvm"),
                }
            )

            for spike_enabled in (False, True):
                with self.subTest(spike_enabled=spike_enabled):
                    capture_path = temp_path / f"args-{int(spike_enabled)}.txt"
                    env = base_env.copy()
                    env["CAPTURE_ARGS"] = str(capture_path)
                    env["CHIPYARD_OMP_NUM_THREADS"] = "8"
                    if spike_enabled:
                        env["PYTORCH_CHIPYARD_SPIKE_EXECUTABLE"] = "1"
                    else:
                        env.pop("PYTORCH_CHIPYARD_SPIKE_EXECUTABLE", None)

                    subprocess.run(
                        ["bash", str(script_path)],
                        check=True,
                        env=env,
                        cwd=temp_path,
                    )
                    compiler_args = capture_path.read_text(
                        encoding="utf-8"
                    ).splitlines()

                    if spike_enabled:
                        self.assertIn("-static", compiler_args)
                        self.assertNotIn("-fopenmp", compiler_args)
                        self.assertIn("-DCHIPYARD_OMP_NUM_THREADS=1", compiler_args)
                    else:
                        self.assertNotIn("-static", compiler_args)
                        self.assertIn("-fopenmp", compiler_args)
                        self.assertIn("-DCHIPYARD_OMP_NUM_THREADS=8", compiler_args)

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
