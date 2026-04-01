## Inference and Evaluation

from pathlib import Path

import joblib
import pandas as pd
from sklearn.datasets import load_diabetes
from sklearn.metrics import accuracy_score, r2_score
from sklearn.model_selection import train_test_split

model_dir = Path("models")
data_dir = Path("data")

# Read back Iris test CSV
X_iris_test = pd.read_csv(data_dir / "iris_test_data.csv")
y_iris_test = pd.read_csv(data_dir / "iris_test_target.csv")["target"]

# Read back Diabetes test CSV
X_diabetes_test = pd.read_csv(data_dir / "diabetes_test_data.csv")
y_diabetes_test = pd.read_csv(data_dir / "diabetes_test_target.csv")["target"]

# Read back joblib models
iris_model = joblib.load(model_dir / "iris_random_forest.joblib")
diabetes_model = joblib.load(model_dir / "diabetes_linear_regression.joblib")

# Iris Classification Inference and Accuracy
iris_pred = iris_model.predict(X_iris_test.to_numpy())
iris_accuracy = accuracy_score(y_iris_test, iris_pred)

# Diabetes Regression Inference and R^2
diabetes_pred = diabetes_model.predict(X_diabetes_test.to_numpy())
diabetes_r2 = r2_score(y_diabetes_test, diabetes_pred)

print(f"Iris reloaded test accuracy: {iris_accuracy:.4f}")
print(f"Diabetes reloaded test R^2: {diabetes_r2:.4f}")