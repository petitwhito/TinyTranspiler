import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeClassifier
import joblib

def train():
    df = pd.read_csv('houses.csv')
    X = df[['size', 'nb_rooms', 'garden']]
    y = df['price']
    
    # 1. Linear Regression
    model_lin = LinearRegression()
    model_lin.fit(X, y)
    joblib.dump(model_lin, "linear.joblib")
    print("Linear model saved.")

    # 2. Logistic Regression
    # Create an arbitrary class: Price > 280000
    y_class = (df['price'] > 280000).astype(int)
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
