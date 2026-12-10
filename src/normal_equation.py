
import numpy as np
import pandas as pd
from pathlib import Path

# Locate and load dataset
project_folder = Path(__file__).resolve().parent.parent
file_path = project_folder / "data" / "simulated_student_data.csv"

data = pd.read_csv(file_path)

# Extract input features and target
sleep = data["sleep_hours"].values
study = data["study_hours"].values
Y = data["exam_score"].values

# Create feature matrix with bias column
X = np.column_stack((
    np.ones(len(data)),
    sleep,
    study
))

# -------------------------------
# 1. NORMAL EQUATION
# -------------------------------

# Calculate X transpose multiplied by X
X_transpose = X.T
XTX = X_transpose @ X

# Calculate X transpose multiplied by Y
XTY = X_transpose @ Y

# Solve the Normal Equation
normal_weights = np.linalg.solve(XTX, XTY)

# Calculate predictions
normal_predictions = X @ normal_weights

# Calculate MSE
normal_mse = np.mean((Y - normal_predictions) ** 2)

# Calculate R-squared
total_variation = np.sum((Y - np.mean(Y)) ** 2)
residual_variation = np.sum((Y - normal_predictions) ** 2)

normal_r2 = 1 - (residual_variation / total_variation)

print("NORMAL EQUATION RESULTS")
print("-----------------------")

print("Intercept:", normal_weights[0])
print("Sleep coefficient:", normal_weights[1])
print("Study coefficient:", normal_weights[2])
print("MSE:", normal_mse)
print("R-squared:", normal_r2)

# -------------------------------
# 2. GRADIENT DESCENT
# -------------------------------

# Standardize the input features
features = np.column_stack((sleep, study))

feature_mean = np.mean(features, axis=0)
feature_std = np.std(features, axis=0)

X_scaled = (features - feature_mean) / feature_std

# Initialize parameters
weights = np.zeros(2)
bias = 0.0

learning_rate = 0.05
maximum_iterations = 10000
tolerance = 1e-10

number_of_students = len(Y)

# Perform Gradient Descent
for iteration in range(maximum_iterations):

    predictions = X_scaled @ weights + bias

    errors = predictions - Y

    weight_gradient = (2 / number_of_students) * (
        X_scaled.T @ errors
    )

    bias_gradient = 2 * np.mean(errors)

    new_weights = weights - learning_rate * weight_gradient
    new_bias = bias - learning_rate * bias_gradient

    change = max(
        np.max(np.abs(new_weights - weights)),
        abs(new_bias - bias)
    )

    weights = new_weights
    bias = new_bias

    if change < tolerance:
        break

# Convert coefficients to original units
gd_weights = weights / feature_std

gd_bias = bias - np.sum(gd_weights * feature_mean)

# Calculate predictions using original features
gd_predictions = (
    gd_bias
    + gd_weights[0] * sleep
    + gd_weights[1] * study
)

gd_mse = np.mean((Y - gd_predictions) ** 2)

gd_residual_variation = np.sum((Y - gd_predictions) ** 2)

gd_r2 = 1 - (gd_residual_variation / total_variation)

print("\nGRADIENT DESCENT RESULTS")
print("------------------------")

print("Iterations:", iteration + 1)
print("Intercept:", gd_bias)
print("Sleep coefficient:", gd_weights[0])
print("Study coefficient:", gd_weights[1])
print("MSE:", gd_mse)
print("R-squared:", gd_r2)

# -------------------------------
# 3. MODEL COMPARISON
# -------------------------------

print("\nMODEL COMPARISON")
print("----------------")

results = pd.DataFrame({
    "Method": ["Normal Equation", "Gradient Descent"],
    "Intercept": [normal_weights[0], gd_bias],
    "Sleep Weight": [normal_weights[1], gd_weights[0]],
    "Study Weight": [normal_weights[2], gd_weights[1]],
    "MSE": [normal_mse, gd_mse],
    "R2": [normal_r2, gd_r2],
    "Epochs": [1, iteration + 1]
})

print(results.to_string(index=False))

# Save results
results_folder = project_folder / "results"
results_folder.mkdir(exist_ok=True)

results.to_csv(
    results_folder / "model_comparison.csv",
    index=False
)

print("\nComparison saved in results/model_comparison.csv")
