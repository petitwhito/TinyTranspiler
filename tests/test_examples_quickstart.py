"""Tests for examples/quickstart.py (sklearn-free library example).

The generated C is compiled with strict warnings and ASan/UBSan and its
printed result is compared with the exact expected value (17 for the
linear demo, 0.5 for the logistic demo, both exact in float32).
"""

import ast
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
QUICKSTART = REPO_ROOT / "examples" / "quickstart.py"
EXAMPLES_README = REPO_ROOT / "examples" / "README.md"
ENV = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}


def run_quickstart(model_name, workdir):
    return subprocess.run(
        [sys.executable, str(QUICKSTART), model_name, "model_code.c"],
        cwd=workdir, env=ENV, capture_output=True, text=True, timeout=60,
    )


@unittest.skipUnless(shutil.which("gcc"), "gcc required to compile generated C")
class QuickstartTest(unittest.TestCase):
    def compile_and_run(self, workdir):
        compile_result = subprocess.run(
            ["gcc", "-std=c99", "-Wall", "-Wextra", "-Werror",
             "-fsanitize=address,undefined", "model_code.c", "-o", "app_model"],
            cwd=workdir, capture_output=True, text=True, timeout=60,
        )
        self.assertEqual(compile_result.returncode, 0, compile_result.stderr)
        run_result = subprocess.run(
            ["./app_model"], cwd=workdir, capture_output=True, text=True,
            timeout=60,
        )
        self.assertEqual(run_result.returncode, 0, run_result.stderr)
        match = re.search(r"Result: ([0-9.]+)", run_result.stdout)
        self.assertIsNotNone(match, run_result.stdout)
        return float(match.group(1))

    def test_linear_demo_generates_c_printing_exactly_17(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = run_quickstart("linear", tmp)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("Expected result: 17.0", result.stdout)
            self.assertEqual(self.compile_and_run(tmp), 17.0)

    def test_logistic_demo_generates_c_printing_exactly_0_5(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = run_quickstart("logistic", tmp)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("Expected result: 0.5", result.stdout)
            self.assertEqual(self.compile_and_run(tmp), 0.5)

    def test_unknown_model_is_rejected_with_usage(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = run_quickstart("tree", tmp)
            self.assertEqual(result.returncode, 2)
            self.assertIn("usage:", result.stderr)
            self.assertFalse((Path(tmp) / "model_code.c").exists())


class QuickstartShapeTest(unittest.TestCase):
    def test_quickstart_needs_no_training_stack(self):
        self.assertTrue(QUICKSTART.is_file(), "examples/quickstart.py missing")
        tree = ast.parse(QUICKSTART.read_text(encoding="utf-8"))
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        self.assertTrue(
            imported.isdisjoint({"pandas", "sklearn", "joblib"}),
            f"quickstart imports the training stack: {sorted(imported)}",
        )

    def test_examples_readme_documents_commands_and_expected_results(self):
        self.assertTrue(EXAMPLES_README.is_file(), "examples/README.md missing")
        readme = EXAMPLES_README.read_text(encoding="utf-8")
        for needle in (
            "python examples/quickstart.py linear",
            "python examples/quickstart.py logistic",
            "gcc -std=c99 -Wall -Wextra -Werror model_code.c -o app_model",
            "Result: 17.000000",
            "Result: 0.500000",
        ):
            self.assertIn(needle, readme)


if __name__ == "__main__":
    unittest.main()
