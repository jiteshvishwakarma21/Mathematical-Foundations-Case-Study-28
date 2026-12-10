
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Locate and load the dataset
project_folder = Path(__file__).resolve().parent.parent
file_path = project_folder / "data" / "simulated_student_data.csv"

data = pd.read_csv(file_path)

# Extract exam scores
exam_scores = data["exam_score"].values

# Set random generator for reproducibility
random_generator = np.random.default_rng(42)

# Calculate population statistics
population_mean = np.mean(exam_scores)
population_std = np.std(exam_scores)

# CLT settings
number_of_samples = 10000
sample_size = 30

# Store sample means
sample_means = []

# Draw repeated samples
for i in range(number_of_samples):

    sample = random_generator.choice(
        exam_scores,
        size=sample_size,
        replace=True
    )

    sample_mean = np.mean(sample)
    sample_means.append(sample_mean)

sample_means = np.array(sample_means)

# Calculate sample mean statistics
mean_of_sample_means = np.mean(sample_means)
std_of_sample_means = np.std(sample_means)

# Theoretical standard error
theoretical_standard_error = (
    population_std / np.sqrt(sample_size)
)

print("CENTRAL LIMIT THEOREM DEMONSTRATION")
print("----------------------------------")

print("Population mean:", population_mean)
print("Population standard deviation:", population_std)

print("\nNumber of samples:", number_of_samples)
print("Sample size:", sample_size)

print("\nMean of sample means:", mean_of_sample_means)
print("Standard deviation of sample means:", std_of_sample_means)

print(
    "Theoretical standard error:",
    theoretical_standard_error
)

# Plot sample means distribution
plt.figure(figsize=(9, 5))

plt.hist(
    sample_means,
    bins=35,
    density=True,
    edgecolor="black"
)

plt.title("Central Limit Theorem - Distribution of Sample Means")
plt.xlabel("Sample Mean of Exam Scores")
plt.ylabel("Density")
plt.grid(True)

# Save plot
plots_folder = project_folder / "plots"
plots_folder.mkdir(exist_ok=True)

plt.savefig(plots_folder / "clt_distribution.png")

print("\nCLT plot saved in plots/clt_distribution.png")

plt.show()
