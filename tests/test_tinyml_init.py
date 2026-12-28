"""Tests for the lazy public API in ``tinyml/__init__.py``.

``tinyml.tree`` is the only generator that needs numpy, but the package
``__init__`` used to import it eagerly: ``from tinyml import
generate_linear_code`` therefore failed with ``ModuleNotFoundError:
numpy`` even though ``tinyml/linear.py`` is pure Python. The generators
are now loaded on first attribute access (PEP 562), so the linear and
logistic generators work without numpy installed, and only the tree
generator requires it.

The numpy-absent cases run in a subprocess with numpy blocked via
``sys.modules``, so they work whether or not numpy is installed here.

Run with:  python -m unittest discover -s tests -v
"""

import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
GCC = shutil.which("gcc")

BLOCK_NUMPY = "import sys; sys.modules['numpy'] = None\n"


def run_python(code):
    """Run *code* in a fresh interpreter rooted at the repository."""
    env = dict(os.environ, PYTHONPATH=str(REPO_ROOT))
    return subprocess.run(
        [sys.executable, "-c", BLOCK_NUMPY + textwrap.dedent(code)],
        capture_output=True, text=True, cwd=REPO_ROOT, env=env,
    )


class TestLazyInitWithoutNumpy(unittest.TestCase):
    def test_linear_generator_works_without_numpy(self):
        result = run_python("""
            from tinyml import generate_linear_code
            code = generate_linear_code([2.0, 3.0], 1.0)
            assert "float prediction" in code, code
            print("ok")
        """)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "ok")

    def test_logistic_generator_works_without_numpy(self):
        result = run_python("""
            from tinyml import generate_logistic_code
            code = generate_logistic_code([1.0], 0.0)
            assert "float sigmoid" in code, code
            print("ok")
        """)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "ok")

    def test_tree_generator_still_requires_numpy(self):
        # Importing the package must succeed; only touching the tree
        # generator may fail, and it must say why (numpy).
        result = run_python("""
            import tinyml
            try:
                tinyml.generate_tree_code
            except ImportError as exc:
                assert "numpy" in str(exc), exc
                print("ok")
            else:
                raise AssertionError("tree generator loaded without numpy")
        """)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "ok")


class TestLazyInitApi(unittest.TestCase):
    def test_public_api_unchanged(self):
        import tinyml

        self.assertEqual(
            sorted(tinyml.__all__),
            ["generate_linear_code", "generate_logistic_code",
             "generate_tree_code"],
        )
        for name in tinyml.__all__:
            self.assertTrue(callable(getattr(tinyml, name)), name)
            self.assertIn(name, dir(tinyml))

    def test_unknown_attribute_raises_attribute_error(self):
        import tinyml

        with self.assertRaises(AttributeError):
            tinyml.no_such_generator

    @unittest.skipUnless(GCC, "gcc is required to compile the generated C")
    def test_generated_linear_c_compiles_and_runs(self):
        from tinyml import generate_linear_code

        source = (
            "#include <stdio.h>\n"
            + generate_linear_code([2.0, 3.0], 1.0)
            + "\nint main(void) {\n"
              "    float f[] = {10.0f, 10.0f};\n"
              "    printf(\"%.4f\", prediction(f, 2));\n"
              "    return 0;\n}\n"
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
            out = subprocess.run(
                [str(exe)], check=True, capture_output=True, text=True,
            ).stdout.strip()
        self.assertAlmostEqual(float(out), 51.0, places=3)


if __name__ == "__main__":
    unittest.main()
