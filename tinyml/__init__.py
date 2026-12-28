"""Public API of the tinyml transpiler generators.

The generators are loaded lazily (PEP 562 module ``__getattr__``)
instead of being imported eagerly: ``tinyml.tree`` is the only
generator that needs numpy, so importing this package -- or using the
pure-Python linear/logistic generators -- must not fail on a machine
without numpy. Accessing ``generate_tree_code`` still imports numpy
(through ``tinyml.tree``) and raises the usual ``ImportError`` if it
is missing.
"""

import importlib

__all__ = [
    "generate_linear_code",
    "generate_logistic_code",
    "generate_tree_code",
]

_LAZY_GENERATORS = {
    "generate_linear_code": ".linear",
    "generate_logistic_code": ".logistic",
    "generate_tree_code": ".tree",
}


def __getattr__(name):
    module_name = _LAZY_GENERATORS.get(name)
    if module_name is None:
        raise AttributeError(
            f"module {__name__!r} has no attribute {name!r}"
        )
    generator = getattr(importlib.import_module(module_name, __name__), name)
    globals()[name] = generator  # cache: load each generator once
    return generator


def __dir__():
    return sorted(set(globals()) | set(__all__))
