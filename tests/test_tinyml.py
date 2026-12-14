"""Tests for the C code generators in :mod:`tinyml`.

The numeric tests compile the generated C with gcc (when available)
and compare its output against the expected prediction, so a broken
template fails here rather than on a microcontroller.

Run with:  python -m unittest discover -s tests -v
"""

import math
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from tinyml import generate_linear_code, generate_logistic_code, generate_tree_code

GCC = shutil.which("gcc")


def compile_and_run(c_code, main_body):
    """Compile *c_code* plus a main() running *main_body*, return stdout."""
    source = (
        "#include <stdio.h>\n"
        + c_code
        + "\nint main(void) {\n"
        + main_body
        + "\n    return 0;\n}\n"
    )
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "model.c"
        exe = Path(tmp) / "model"
        src.write_text(source)
        subprocess.run(
            [GCC, "-std=c99", "-Wall", "-Wextra", "-Werror",
             str(src), "-o", str(exe)],
            check=True, capture_output=True, text=True,
        )
        result = subprocess.run(
            [str(exe)], check=True, capture_output=True, text=True,
        )
    return result.stdout.strip()


def fake_tree(classes=None, leaf_values=((0.1, 0.9),)):
    """A single-leaf stand-in for a fitted scikit-learn decision tree."""
    model = SimpleNamespace(
        tree_=SimpleNamespace(
            feature=np.array([-2]),
            threshold=np.array([-2.0]),
            children_left=np.array([-1]),
            children_right=np.array([-1]),
            value=np.array([[list(leaf_values[0])]], dtype=float),
        )
    )
    if classes is not None:
        model.classes_ = np.array(classes)
    return model


class TestCodeGeneration(unittest.TestCase):
    def test_linear_rejects_non_finite_and_empty(self):
        with self.assertRaises(ValueError):
            generate_linear_code([1.0, float("inf")], 0.0)
        with self.assertRaises(ValueError):
            generate_linear_code([1.0], float("nan"))
        with self.assertRaises(ValueError):
            generate_linear_code([], 0.0)

    def test_logistic_rejects_non_finite(self):
        with self.assertRaises(ValueError):
            generate_logistic_code([float("nan")], 0.0)

    def test_tree_returns_class_label_not_index(self):
        code = generate_tree_code(fake_tree(classes=[10, 20]))
        self.assertIn("return 20.0f;", code)

    def test_tree_regressor_returns_leaf_value(self):
        code = generate_tree_code(fake_tree(leaf_values=((42.5,),)))
        self.assertIn("return 42.5f;", code)


@unittest.skipUnless(GCC, "gcc is required to compile the generated C")
class TestCompiledPredictions(unittest.TestCase):
    def test_linear_prediction(self):
        code = generate_linear_code([2.0, 3.0], 1.0)
        out = compile_and_run(
            code,
            "float f[] = {10.0f, 10.0f};"
            ' printf("%.4f", prediction(f, 2));',
        )
        self.assertAlmostEqual(float(out), 51.0, places=3)

    def test_linear_never_reads_past_coefficients(self):
        # n_feature larger than the coefficient count must be clamped,
        # not read out of bounds.
        code = generate_linear_code([2.0, 3.0], 1.0)
        out = compile_and_run(
            code,
            "float f[] = {10.0f, 10.0f, 999.0f};"
            ' printf("%.4f", prediction(f, 3));',
        )
        self.assertAlmostEqual(float(out), 51.0, places=3)

    def test_logistic_prediction(self):
        code = generate_logistic_code([1.0], 0.0)
        out = compile_and_run(
            code,
            "float f[] = {0.0f};"
            ' printf("%.6f", prediction(f, 1));',
        )
        self.assertAlmostEqual(float(out), 0.5, places=5)

    def test_logistic_extreme_inputs_stay_accurate(self):
        # A raw 10-term Taylor series for exp(-x) is far off here;
        # the range-reduced version must stay close to the true sigmoid.
        code = generate_logistic_code([1.0], 0.0)
        for z in (-20.0, -10.0, 10.0, 20.0):
            out = compile_and_run(
                code,
                f"float f[] = {{{z}f}};"
                ' printf("%.10g", prediction(f, 1));',
            )
            expected = 1.0 / (1.0 + math.exp(-z))
            self.assertAlmostEqual(
                float(out), expected, delta=abs(expected) * 1e-3 + 1e-9,
                msg=f"sigmoid({z})",
            )

    def test_tree_prediction(self):
        code = generate_tree_code(fake_tree(classes=[10, 20]))
        out = compile_and_run(
            code,
            "float f[] = {0.0f};"
            ' printf("%.1f", prediction(f, 1));',
        )
        self.assertEqual(float(out), 20.0)


if __name__ == "__main__":
    unittest.main()
