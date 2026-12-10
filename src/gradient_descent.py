
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Locate and load the dataset
project_folder = Path(__file__).resolve().parent.parent
file_path = project_folder / "data" / "simulated_student_data.csv"

data = pd.read_csv(file_path)

# Extract input features and target values
sleep = data["sleep_hours"].values
study = data["study_hours"].values
actual_scores = data["exam_score"].values

# Create feature matrix
X = np.column_stack((sleep, study))
Y = actual_scores

# Standardize input features for stable gradient descent
feature_mean = np.mean(X, axis=0)
feature_std = np.std(X, axis=0)

X_scaled = (X - feature_mean) / feature_std

# Initialize weights and bias
number_of_students = len(Y)
weights = np.zeros(2)
bias = 0.0

# Set learning parameters
learning_rate = 0.05
maximum_iterations = 10000
tolerance = 1e-10

loss_history = []

# Gradient Descent
for iteration in range(maximum_iterations):

    # Calculate predictions
    predictions = X_scaled @ weights + bias

    # Calculate prediction errors
    errors = predictions - Y

    # Calculate Mean Squared Error
    mse = np.mean(errors ** 2)
    loss_history.append(mse)

    # Calculate partial derivatives
    weight_gradient = (2 / number_of_students) * (X_scaled.T @ errors)
    bias_gradient = 2 * np.mean(errors)

    # Update weights and bias
    new_weights = weights - learning_rate * weight_gradient
    new_bias = bias - learning_rate * bias_gradient

    # Check convergence
    change = max(
        np.max(np.abs(new_weights - weights)),
        abs(new_bias - bias)
    )

    weights = new_weights
    bias = new_bias

    if change < tolerance:
        print("Convergence reached at iteration:", iteration + 1)
        break

# Calculate final predictions
final_predictions = X_scaled @ weights + bias

# Calculate final MSE
final_mse = np.mean((Y - final_predictions) ** 2)

print("\nGRADIENT DESCENT RESULTS")
print("-----------------------")

print("Number of iterations:", iteration + 1)
print("Learned weights:", weights)
print("Learned bias:", bias)
print("Final MSE:", final_mse)

print("\nWeights in original feature units:")
original_weights = weights / feature_std
original_bias = bias - np.sum(original_weights * feature_mean)

print("Sleep coefficient:", original_weights[0])
print("Study coefficient:", original_weights[1])
print("Intercept:", original_bias)

# Plot loss curve
plt.figure(figsize=(9, 5))
plt.plot(loss_history)
plt.title("Gradient Descent - Loss Curve")
plt.xlabel("Iteration")
plt.ylabel("Mean Squared Error")
plt.grid(True)

# Save the plot
plots_folder = project_folder / "plots"
plots_folder.mkdir(exist_ok=True)

plt.savefig(plots_folder / "loss_curve.png")
plt.show()

print("\nLoss curve saved in plots/loss_curve.png")
