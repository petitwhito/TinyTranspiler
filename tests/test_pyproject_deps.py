"""Packaging metadata: library deps vs training-script deps.

The tinyml package only imports numpy (tree.py); pandas, scikit-learn
and joblib are used solely by train_model.py / transpile_simple_model.py.
They must live in the "train" extra, not in the core dependencies, so
installing the library does not drag in the whole training stack.
The uv workflow must keep installing that stack by default.
"""

import ast
import unittest
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10: no tomllib in stdlib
    tomllib = None

ROOT = Path(__file__).resolve().parents[1]

# import name -> distribution name, for the third-party imports in play
DIST = {
    "numpy": "numpy",
    "pandas": "pandas",
    "sklearn": "scikit-learn",
    "joblib": "joblib",
}
TRAINING_DISTS = {"pandas", "scikit-learn", "joblib"}


def _dist_name(requirement):
    name = requirement.split(";")[0].strip()
    for sep in ("<", ">", "=", "!", "~", "[", " "):
        name = name.split(sep)[0]
    return name.strip().lower()


def _imports(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            found.add(node.module.split(".")[0])
    return found


@unittest.skipIf(tomllib is None, "tomllib requires Python >= 3.11")
class TestPyprojectDeps(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.meta = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        cls.core = {_dist_name(d) for d in cls.meta["project"].get("dependencies", [])}
        extras = cls.meta["project"].get("optional-dependencies", {})
        cls.train_extra = {_dist_name(d) for d in extras.get("train", [])}

    def test_core_deps_match_library_imports(self):
        lib_imports = set()
        for path in (ROOT / "tinyml").glob("*.py"):
            lib_imports |= _imports(path)
        needed = {DIST[name] for name in lib_imports if name in DIST}
        self.assertEqual(self.core, needed)

    def test_training_stack_is_an_extra_not_core(self):
        self.assertTrue(TRAINING_DISTS.isdisjoint(self.core))
        self.assertEqual(self.train_extra, TRAINING_DISTS)

    def test_scripts_imports_covered_by_core_plus_extra(self):
        script_imports = _imports(ROOT / "train_model.py") | _imports(
            ROOT / "transpile_simple_model.py"
        )
        needed = {DIST[name] for name in script_imports if name in DIST}
        self.assertTrue(needed <= self.core | self.train_extra)

    def test_uv_installs_train_extra_by_default(self):
        default_extras = self.meta.get("tool", {}).get("uv", {}).get("default-extras", [])
        self.assertIn("train", default_extras)


if __name__ == "__main__":
    unittest.main()
