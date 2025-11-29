![Python](https://img.shields.io/badge/python-3.10-blue.svg)
![Machine Learning](https://img.shields.io/badge/field-Embedded%20ML-brightgreen)
![Status](https://img.shields.io/badge/status-Completed-success)
![License](https://img.shields.io/badge/license-MIT-lightgrey)

# TinyTranspiler (Sklearn to C)

A lightweight Python tool designed to convert trained **Scikit-learn** models into standalone **C code**. This project aims to facilitate the deployment of Machine Learning algorithms onto microcontrollers and embedded devices by generating dependency-free inference code.

## Overview

This tool loads trained models saved via `joblib` and generates a corresponding C source file. The generated code contains the hardcoded model parameters, allowing for efficient compilation and execution on resource-constrained hardware.

## Supported Models

- **Linear Regression**: Standard regression implementation.
- **Logistic Regression**: Implementation including a custom Sigmoid approximation.
- **Decision Trees**: Conversion of tree structures into nested C conditional statements.

## Project Structure

```text
.
├── houses.csv                 # Dataset used for training
├── train_model.py             # Script to train Scikit-learn models and save .joblib files
├── transpile_simple_model.py  # Main entry point: loads model and generates C code
├── tinyml/                    # The Python Library containing transpilation logic
│   ├── __init__.py
│   ├── linear.py              # Linear regression code generation
│   ├── logistic.py            # Logistic regression code generation
│   └── tree.py                # Decision tree code generation
├── pyproject.toml             # Project configuration
└── requirements.txt           # Python dependencies
```

## Installation

This project uses `uv` for dependency management. Make sure you have `uv` installed, then:

```bash
# Install dependencies and create virtual environment
uv sync

# Or if you prefer pip
pip install -r requirements.txt
```

## Usage

### 1. Training Models

Train all three model types (Linear Regression, Logistic Regression, Decision Tree) on the `houses.csv` dataset:

```bash
uv run train_model.py
```

This will generate three `.joblib` files:
- `linear.joblib` - Linear Regression model
- `logistic.joblib` - Logistic Regression model
- `tree.joblib` - Decision Tree model

### 2. Transpilation

Use the main script to convert a trained model into a C file:

```bash
# Transpile Linear Regression
uv run transpile_simple_model.py linear.joblib

# Transpile Logistic Regression
uv run transpile_simple_model.py logistic.joblib

# Transpile Decision Tree
uv run transpile_simple_model.py tree.joblib
```

The script will generate `model_code.c` containing the transpiled model.

### 3. Compilation & Test

The generated C file contains a `main` function for testing:

```bash
# Compile the generated C code
gcc model_code.c -o app_model

# Run the test
./app_model
```

## Workflow

1. **Train**: Train a model in Python using Scikit-learn.
2. **Save**: Export the model using `joblib`.
3. **Transpile**: Run the Python script to generate the C code.
4. **Compile**: Compile the generated C file with your embedded toolchain.

## Implementation Details

- **Library Approach**: The core logic is encapsulated in the `tinyml` package to allow extensibility.
- **Zero Dependency**: The generated C code uses only the standard C library.
- **Embedded Ready**: Model parameters are stored in static arrays (Flash memory friendly).

## License

This project was created for an academic practical assignment on Embedded Machine Learning.
