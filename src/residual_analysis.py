
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from statistics import NormalDist

# Locate and load the dataset
project_folder = Path(__file__).resolve().parent.parent
file_path = project_folder / "data" / "simulated_student_data.csv"

data = pd.read_csv(file_path)

# Extract features and actual scores
sleep = data["sleep_hours"].values
study = data["study_hours"].values
actual_scores = data["exam_score"].values

# Create feature matrix
X = np.column_stack((
    np.ones(len(data)),
    sleep,
    study
))

# Calculate weights using Normal Equation
weights = np.linalg.solve(
    X.T @ X,
    X.T @ actual_scores
)

# Calculate predicted scores
predicted_scores = X @ weights

# Calculate residuals
residuals = actual_scores - predicted_scores

# Calculate residual statistics
mean_residual = np.mean(residuals)
std_residual = np.std(residuals)

skewness = np.mean(
    ((residuals - mean_residual) / std_residual) ** 3
)

kurtosis = np.mean(
    ((residuals - mean_residual) / std_residual) ** 4
) - 3

print("RESIDUAL ANALYSIS")
print("-----------------")
print("Mean residual:", mean_residual)
print("Standard deviation:", std_residual)
print("Skewness:", skewness)
print("Excess kurtosis:", kurtosis)

# Create plots folder
plots_folder = project_folder / "plots"
plots_folder.mkdir(exist_ok=True)

# Plot 1: Residual plot
plt.figure(figsize=(9, 5))
plt.scatter(predicted_scores, residuals)
plt.axhline(y=0, linestyle="--")
plt.title("Residual Plot")
plt.xlabel("Predicted Exam Scores")
plt.ylabel("Residuals")
plt.grid(True)
plt.savefig(plots_folder / "residual_plot.png")

# Plot 2: Residual distribution
plt.figure(figsize=(9, 5))
plt.hist(residuals, bins=15, edgecolor="black")
plt.title("Distribution of Residuals")
plt.xlabel("Residual Value")
plt.ylabel("Frequency")
plt.grid(True)
plt.savefig(plots_folder / "residual_distribution.png")

# Plot 3: Normal Q-Q plot
sorted_residuals = np.sort(residuals)
number_of_residuals = len(residuals)

probabilities = (
    np.arange(1, number_of_residuals + 1) - 0.5
) / number_of_residuals

normal_distribution = NormalDist()

theoretical_quantiles = np.array([
    normal_distribution.inv_cdf(probability)
    for probability in probabilities
])

plt.figure(figsize=(7, 5))
plt.scatter(theoretical_quantiles, sorted_residuals)

# Add reference line
reference_line = (
    mean_residual + std_residual * theoretical_quantiles
)

plt.plot(
    theoretical_quantiles,
    reference_line,
    linestyle="--"
)

plt.title("Normal Q-Q Plot of Residuals")
plt.xlabel("Theoretical Normal Quantiles")
plt.ylabel("Observed Residual Quantiles")
plt.grid(True)
plt.savefig(plots_folder / "qq_plot.png")

print("\nAll residual plots saved successfully:")
print("1. plots/residual_plot.png")
print("2. plots/residual_distribution.png")
print("3. plots/qq_plot.png")

# Display all figures after saving them
plt.show()
