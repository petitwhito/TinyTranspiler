"""Sklearn-free quickstart for the tinyml library.

The README workflow trains models first (pandas / scikit-learn / joblib),
so there is no way to see what the library generates without the full
training stack. This example feeds hand-picked coefficients straight to
the generators and writes a self-contained C file with a demo ``main``:

    python examples/quickstart.py            # linear model -> model_code.c
    python examples/quickstart.py logistic   # logistic model -> model_code.c
    gcc -std=c99 -Wall -Wextra -Werror model_code.c -o app_model
    ./app_model

Expected results (also printed by this script): the linear model
computes 1.5*10 - 0.5*4 + 4*0.5 + 2 = 17, and the logistic model
computes sigmoid(0.5*2 - 1*1 + 0) = sigmoid(0) = 0.5. Both values are
exact in float32, so the C output can be checked digit for digit.

Note: importing ``tinyml`` still requires numpy on current ``main``
(``tinyml/__init__.py`` eagerly imports the tree generator), even
though the linear/logistic generators themselves are pure Python.
"""

import math
import sys
from pathlib import Path

# Allow running from a bare checkout (not installed): make the repo root
# importable so ``tinyml`` is found next to this examples/ directory.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tinyml import generate_linear_code, generate_logistic_code  # noqa: E402

MODELS = {
    "linear": {
        "coefs": [1.5, -0.5, 4.0],
        "intercept": 2.0,
        "features": [10.0, 4.0, 0.5],
        "generate": generate_linear_code,
    },
    "logistic": {
        "coefs": [0.5, -1.0],
        "intercept": 0.0,
        "features": [2.0, 1.0],
        "generate": generate_logistic_code,
    },
}


def expected_prediction(model_name):
    """Reference prediction computed in Python for the demo features."""
    model = MODELS[model_name]
    score = model["intercept"] + sum(
        coef * feature for coef, feature in zip(model["coefs"], model["features"])
    )
    if model_name == "logistic":
        return 1.0 / (1.0 + math.exp(-score))
    return score


def build_demo_c(model_name):
    """Return (C source with demo main, expected prediction)."""
    if model_name not in MODELS:
        raise ValueError(
            f"unknown model {model_name!r}, expected one of {sorted(MODELS)}"
        )
    model = MODELS[model_name]
    features = ", ".join(f"{feature}f" for feature in model["features"])
    main = f"""
int main(void) {{
    float features[] = {{ {features} }};
    float res = prediction(features, {len(model["features"])});
    printf("Result: %f\\n", res);
    return 0;
}}
"""
    return "#include <stdio.h>\n" + model["generate"](
        model["coefs"], model["intercept"]
    ) + main, expected_prediction(model_name)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    model_name = argv[0] if argv else "linear"
    output = argv[1] if len(argv) > 1 else "model_code.c"
    if len(argv) > 2 or model_name not in MODELS:
        print(
            "usage: python examples/quickstart.py [linear|logistic] [output.c]",
            file=sys.stderr,
        )
        return 2
    c_code, expected = build_demo_c(model_name)
    Path(output).write_text(c_code, encoding="utf-8")
    print(f"Wrote {output} ({model_name} model)")
    print(f"Expected result: {expected}")
    print(f"Compile and run: gcc -std=c99 -Wall -Wextra -Werror {output} "
          "-o app_model && ./app_model")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
