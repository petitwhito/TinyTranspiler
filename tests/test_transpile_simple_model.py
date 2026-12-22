"""Regression tests for transpile_simple_model.build_c_code.

Covers two silent-corruption bugs:
- multi-class coef_ (n_classes, n_features) was flattened into one
  vector, mixing every class's weights into a single prediction();
- the demo main() hard-coded a 3-element features array while passing
  the model's true feature count, so models with > 3 features read
  out of bounds in the generated C (AddressSanitizer stack-buffer-
  overflow).

Run: python -m unittest discover -s tests -v   (needs numpy; gcc for
the compile-and-run tests, skipped without it)
"""
import os
import shutil
import subprocess
import sys
import tempfile
import types
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
# joblib is only used to load the model file; stub it so importing the
# module does not require it.
sys.modules.setdefault("joblib", types.ModuleType("joblib"))

from transpile_simple_model import build_c_code  # noqa: E402


class LinearRegression:
    def __init__(self, coef, intercept=0.5):
        self.coef_ = np.asarray(coef, dtype=float)
        self.intercept_ = intercept
        self.n_features_in_ = self.coef_.shape[-1]


class LogisticRegression:
    def __init__(self, coef, intercept):
        self.coef_ = np.asarray(coef, dtype=float)
        self.intercept_ = np.asarray(intercept, dtype=float)
        self.n_features_in_ = self.coef_.shape[-1]


def compile_and_run(c_source):
    with tempfile.TemporaryDirectory() as tmp:
        src = os.path.join(tmp, "model_code.c")
        exe = os.path.join(tmp, "model")
        with open(src, "w") as f:
            f.write(c_source)
        subprocess.run(
            ["gcc", "-std=c99", "-Wall", "-Wextra", "-Werror",
             "-fsanitize=address,undefined", "-g", src, "-o", exe],
            check=True, capture_output=True, text=True,
        )
        return subprocess.run([exe], capture_output=True, text=True)


@unittest.skipUnless(shutil.which("gcc"), "gcc required")
class TestGeneratedC(unittest.TestCase):
    def test_five_feature_linear_model_runs_clean(self):
        # Before the fix: features[3] with n = 5 -> ASan overflow.
        code = build_c_code(LinearRegression([1, 2, 3, 4, 5]))
        self.assertIn("int n = 5;", code)
        result = compile_and_run(code)
        self.assertEqual(result.returncode, 0, result.stderr)
        # 0.5 + 1*205.99 + 2*2 + 3*0 + 4*0 + 5*0
        self.assertIn("Result: 210.490", result.stdout)

    def test_two_feature_model_array_is_not_oversized(self):
        code = build_c_code(LinearRegression([1, 1], intercept=0.0))
        self.assertIn("int n = 2;", code)
        result = compile_and_run(code)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Result: 207.990", result.stdout)

    def test_binary_logistic_still_works(self):
        code = build_c_code(LogisticRegression([[0.01, -0.5]], [0.1]))
        result = compile_and_run(code)
        self.assertEqual(result.returncode, 0, result.stderr)


class TestRejectedModels(unittest.TestCase):
    def test_multiclass_logistic_is_rejected_not_flattened(self):
        model = LogisticRegression(
            [[1, 0], [0, 1], [1, 1]], [0.0, 0.0, 0.0]
        )
        with self.assertRaises(ValueError):
            build_c_code(model)

    def test_multioutput_linear_is_rejected(self):
        model = LinearRegression([[1, 2], [3, 4]])
        model.intercept_ = np.array([0.0, 0.0])
        with self.assertRaises(ValueError):
            build_c_code(model)

    def test_unsupported_model_is_rejected(self):
        class RandomForestRegressor:
            pass

        with self.assertRaises(ValueError):
            build_c_code(RandomForestRegressor())


if __name__ == "__main__":
    unittest.main()
