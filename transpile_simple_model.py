import sys
import joblib
# Import our library
from tinyml import generate_linear_code, generate_logistic_code, generate_tree_code


def _extract_linear_params(model):
    """Return (coefs, intercept) for a single-output linear model.

    Raises ValueError for multi-class / multi-output models: flattening
    coef_ (shape (n_classes, n_features)) into one vector would silently
    generate a C prediction() that mixes every class's weights and reads
    past the end of the demo features array.
    """
    coef = model.coef_
    # coef_ is 1-D for LinearRegression, (1, n_features) for binary
    # LogisticRegression, and (n_classes, n_features) beyond that.
    shape = getattr(coef, "shape", None)
    if shape is not None and len(shape) == 2:
        if shape[0] != 1:
            raise ValueError(
                f"multi-class/multi-output model (coef_ shape {shape}) "
                "is not supported: only single-output linear models "
                "can be transpiled"
            )
        coef = coef[0]
    coefs = list(coef)
    if not coefs:
        raise ValueError("model has no coefficients")

    intercept = model.intercept_
    shape = getattr(intercept, "shape", None)
    if shape is not None and len(shape) > 0:
        if shape[0] != 1:
            raise ValueError(
                f"multi-class/multi-output model (intercept_ shape "
                f"{shape}) is not supported"
            )
        intercept = intercept[0]
    return coefs, intercept


def _demo_main(n_features):
    """Test main() whose features array really holds n_features floats.

    The previous version hard-coded 3 values while passing the model's
    true feature count as n, so any model with more than 3 features
    read out of bounds in the generated C.
    """
    demo = [205.99, 2.0, 0.0]
    values = (demo + [0.0] * n_features)[:n_features]
    values_str = ", ".join(f"{v}f" for v in values)
    return f"""
int main() {{
    float features[] = {{{values_str}}};
    int n = {n_features};

    printf("Test prediction C...\\n");
    float res = prediction(features, n);
    printf("Result: %f\\n", res);

    return 0;
}}
"""


def build_c_code(model):
    """Return the full C source for a supported model, or raise."""
    model_type = type(model).__name__

    if "LinearRegression" in model_type or "LogisticRegression" in model_type:
        coefs, intercept = _extract_linear_params(model)
        n_features = len(coefs)
        if "LinearRegression" in model_type:
            c_model_code = generate_linear_code(coefs, intercept)
        else:
            c_model_code = generate_logistic_code(coefs, intercept)
    elif "DecisionTree" in model_type:
        if not hasattr(model, "n_features_in_"):
            raise ValueError(
                "cannot determine the model's feature count "
                "(no n_features_in_); refusing to guess"
            )
        n_features = int(model.n_features_in_)
        c_model_code = generate_tree_code(model)
    else:
        raise ValueError(f"Unsupported model type: {model_type}")

    return "#include <stdio.h>\n" + c_model_code + _demo_main(n_features)


def generate_c_code(model_path):
    # 1. Load the model
    try:
        model = joblib.load(model_path)
    except FileNotFoundError:
        print(f"Error: The file {model_path} does not exist.")
        return

    # 2. Transpile (single-output linear models and decision trees)
    try:
        full_code = build_c_code(model)
    except ValueError as exc:
        print(f"Error: {exc}")
        return

    output_filename = "model_code.c"
    with open(output_filename, "w") as f:
        f.write(full_code)

    print(f"Success! Model transpiled via tinyml: {type(model).__name__}")
    print(f"Generated file: {output_filename}")


if __name__ == "__main__":
    file_to_load = sys.argv[1] if len(sys.argv) > 1 else "regression.joblib"
    generate_c_code(file_to_load)
