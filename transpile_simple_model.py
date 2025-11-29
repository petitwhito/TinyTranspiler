import sys
import joblib
# Import our library
from tinyml import generate_linear_code, generate_logistic_code, generate_tree_code

def generate_c_code(model_path):
    # 1. Load the model
    try:
        model = joblib.load(model_path)
    except FileNotFoundError:
        print(f"Error: The file {model_path} does not exist.")
        return

    model_type = type(model).__name__
    
    # 2. Extract data (only for linear models)
    n_features = None
    if hasattr(model, 'coef_'):
        coefs = model.coef_.flatten()
        intercept = model.intercept_
        
        # Handle scalar/array case for intercept
        try:
            intercept = intercept[0]
        except (IndexError, TypeError):
            pass 
        
        n_features = len(coefs)
    elif hasattr(model, 'n_features_in_'):
        n_features = model.n_features_in_
    else:
        # Fallback: try to get from training data shape if available
        n_features = 3  # Default for houses.csv
    
    # 3. Call the library (Here we use tinyml)
    c_model_code = ""
    
    if "LinearRegression" in model_type:
        c_model_code = generate_linear_code(coefs, intercept)
    elif "LogisticRegression" in model_type:
        c_model_code = generate_logistic_code(coefs, intercept)
    elif "DecisionTree" in model_type:
        c_model_code = generate_tree_code(model)
    else:
        print(f"Unsupported model type: {model_type}")
        return

    # 4. Generate the complete file with test Main
    head = "#include <stdio.h>\n"
    
    main_func = f"""
int main() {{
    float features[] = {{205.99f, 2.0f, 0.0f}};
    int n = {n_features};
    
    printf("Test prediction C...\\n");
    float res = prediction(features, n);
    printf("Result: %f\\n", res);
    
    return 0;
}}
"""

    full_code = head + c_model_code + main_func
    output_filename = "model_code.c"
    
    with open(output_filename, "w") as f:
        f.write(full_code)

    print(f"Success! Model transpiled via tinyml: {model_type}")
    print(f"Generated file: {output_filename}")

if __name__ == "__main__":
    file_to_load = sys.argv[1] if len(sys.argv) > 1 else "regression.joblib"
    generate_c_code(file_to_load)
