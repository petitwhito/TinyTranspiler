import numpy as np
import pandas as pd

FEATURE_COLUMNS = ["size", "nb_rooms", "garden"]
TARGET_COLUMN = "price"
# Arbitrary class boundary for the classifier models: price > threshold.
PRICE_CLASS_THRESHOLD = 280000


def load_training_data(csv_path="houses.csv"):
    """Load and clean the training data.

    Rows whose feature/target values are missing or non-finite, and rows
    with a non-positive price, are dropped (with a printed warning):
    houses.csv ships 3 negative prices out of 40 rows, and training on
    them silently wrecks the linear model (R^2 0.16 instead of 0.77)
    and forces those rows into class 0 for the classifiers. The true
    prices are unknown, so the rows are dropped rather than "fixed"
    with abs().

    Returns (X, y, y_class): features DataFrame, price Series and the
    binary class Series derived from PRICE_CLASS_THRESHOLD.
    """
    df = pd.read_csv(csv_path)
    required = FEATURE_COLUMNS + [TARGET_COLUMN]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(
            f"{csv_path}: missing required column(s): {', '.join(missing)}"
        )

    data = df[required].apply(pd.to_numeric, errors="coerce")
    n_rows = len(data)

    data = data.replace([np.inf, -np.inf], np.nan).dropna()
    n_invalid = n_rows - len(data)
    if n_invalid:
        print(f"Warning: dropped {n_invalid} row(s) with missing or "
              "non-numeric values.")

    n_non_positive = int((data[TARGET_COLUMN] <= 0).sum())
    if n_non_positive:
        print(f"Warning: dropped {n_non_positive} row(s) with a "
              "non-positive price.")
        data = data[data[TARGET_COLUMN] > 0]

    if data.empty:
        raise ValueError(f"{csv_path}: no usable training rows left "
                         "after cleaning.")

    y_class = (data[TARGET_COLUMN] > PRICE_CLASS_THRESHOLD).astype(int)
    if y_class.nunique() < 2:
        raise ValueError(
            f"{csv_path}: all remaining prices are on the same side of "
            f"{PRICE_CLASS_THRESHOLD}; cannot train the classifiers."
        )

    return data[FEATURE_COLUMNS], data[TARGET_COLUMN], y_class


def train(csv_path="houses.csv"):
    # Imported here so load_training_data() (and its tests) only need
    # pandas/numpy, not scikit-learn/joblib.
    import joblib
    from sklearn.linear_model import LinearRegression, LogisticRegression
    from sklearn.tree import DecisionTreeClassifier

    X, y, y_class = load_training_data(csv_path)
    print(f"Training on {len(X)} rows.")

    # 1. Linear Regression
    model_lin = LinearRegression()
    model_lin.fit(X, y)
    joblib.dump(model_lin, "linear.joblib")
    print("Linear model saved.")

    # 2. Logistic Regression
    model_log = LogisticRegression()
    model_log.fit(X, y_class)
    joblib.dump(model_log, "logistic.joblib")
    print("Logistic model saved.")

    # 3. Decision Tree
    model_tree = DecisionTreeClassifier(max_depth=3)
    model_tree.fit(X, y_class)
    joblib.dump(model_tree, "tree.joblib")
    print("Tree model saved.")


if __name__ == "__main__":
    train()
