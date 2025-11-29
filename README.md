![Python](https://img.shields.io/badge/python-3.8%2B-blue)
![Scikit-Learn](https://img.shields.io/badge/scikit--learn-compatible-orange)
![Field](https://img.shields.io/badge/Field-Embedded_ML-green)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

# Sklearn to C Transpiler

A lightweight Python tool designed to convert trained Scikit-learn models into standalone C code. This project aims to facilitate the deployment of Machine Learning algorithms onto microcontrollers and embedded devices by generating dependency-free inference code.

## Overview

This tool loads trained models saved via `joblib` and generates a corresponding C source file. The generated code contains the hardcoded model parameters, allowing for efficient compilation and execution on resource-constrained hardware.

## Supported Models

- **Linear Regression**: Standard regression implementation.
- **Logistic Regression**: Implementation including a custom Sigmoid approximation.
- **Decision Trees**: Conversion of tree structures into nested C conditional statements.

## Workflow

1.  **Train**: Train a model in Python using Scikit-learn.
2.  **Save**: Export the model using `joblib`.
3.  **Transpile**: Run the python script to generate the C code.
4.  **Compile**: Compile the generated C file with your embedded toolchain.

## Structure

*   `src/`: Source code for the transpiler.
*   `examples/`: Training scripts and usage examples.
*   `tests/`: Verification of C predictions against Python ground truth.

## License

This project was created for an academic practical assignment on Embedded Machine Learning.