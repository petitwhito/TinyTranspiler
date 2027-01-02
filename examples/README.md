# Examples

## Quickstart without scikit-learn

`quickstart.py` shows the library API directly: hand-picked coefficients
go into `tinyml.generate_linear_code` / `generate_logistic_code`, and a
self-contained C file with a demo `main` comes out. No training, no
pandas / scikit-learn / joblib needed (numpy is still required to import
`tinyml` on current `main`, because the package eagerly imports the
decision-tree generator).

```bash
# Linear model: 1.5*10 - 0.5*4 + 4*0.5 + 2 = 17
python examples/quickstart.py linear
gcc -std=c99 -Wall -Wextra -Werror model_code.c -o app_model
./app_model        # Result: 17.000000

# Logistic model: sigmoid(0.5*2 - 1*1 + 0) = sigmoid(0) = 0.5
python examples/quickstart.py logistic
gcc -std=c99 -Wall -Wextra -Werror model_code.c -o app_model
./app_model        # Result: 0.500000
```

Both expected values are exact in float32, so the printed C result can
be compared digit for digit with the `Expected result:` line printed by
the script. An optional second argument changes the output path
(default `model_code.c`, already covered by `.gitignore`).

For real trained models, see the training + transpilation workflow in
the top-level README.
