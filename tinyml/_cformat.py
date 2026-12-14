"""Helpers to emit valid C float literals from Python numbers."""

import math


def c_float(value):
    """Return *value* as a C ``float`` literal, e.g. ``2.0f`` or ``1e-05f``.

    Raises:
        ValueError: if the value is not finite. ``inf``/``nan`` have no
            portable C literal spelling, so emitting them would produce
            C code that does not compile; failing here, in Python, gives
            a much clearer error.
    """
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"cannot emit non-finite value {value!r} as C code")
    text = format(number, ".9g")
    if "." not in text and "e" not in text:
        text += ".0"
    return text + "f"


def c_float_array(values):
    """Return *values* as a comma-separated list of C float literals."""
    values = list(values)
    if not values:
        raise ValueError("cannot emit an empty coefficient array as C code")
    return ", ".join(c_float(value) for value in values)
