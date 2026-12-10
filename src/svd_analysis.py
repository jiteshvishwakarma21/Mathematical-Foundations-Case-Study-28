
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Load dataset
project_folder = Path(__file__).resolve().parent.parent
file_path = project_folder / "data" / "simulated_student_data.csv"

data = pd.read_csv(file_path)

# Create feature matrix with bias column
X = np.column_stack((
    np.ones(len(data)),
    data["sleep_hours"].values,
    data["study_hours"].values
))

# Perform Singular Value Decomposition
U, singular_values, VT = np.linalg.svd(
    X,
    full_matrices=False
)

# Calculate total information
total_energy = np.sum(singular_values ** 2)

# Calculate information retained using top singular values
print("SVD INFORMATION RETENTION")
print("-------------------------")

for number_kept in range(1, len(singular_values) + 1):

    retained_energy = np.sum(
        singular_values[:number_kept] ** 2
    )

    information_percentage = (
        retained_energy / total_energy
    ) * 100

    print(
        f"Keeping {number_kept} singular value(s): "
        f"{information_percentage:.2f}% information retained"
    )

# Reconstruct matrix using top two singular values
number_kept = 2

reduced_U = U[:, :number_kept]
reduced_S = np.diag(singular_values[:number_kept])
reduced_VT = VT[:number_kept, :]

reconstructed_X = reduced_U @ reduced_S @ reduced_VT

# Calculate reconstruction error
reconstruction_error = np.linalg.norm(
    X - reconstructed_X
)

print("\nOriginal matrix shape:", X.shape)
print("Reduced matrix shape:", reduced_U.shape)
print("Reconstruction error:", reconstruction_error)

# Plot singular values
plots_folder = project_folder / "plots"
plots_folder.mkdir(exist_ok=True)

plt.figure(figsize=(8, 5))
plt.bar(
    range(1, len(singular_values) + 1),
    singular_values
)

plt.title("Singular Values of Feature Matrix")
plt.xlabel("Singular Value Number")
plt.ylabel("Singular Value")
plt.xticks(range(1, len(singular_values) + 1))
plt.grid(axis="y")

plt.savefig(plots_folder / "svd_analysis.png")

print("\nSVD plot saved in plots/svd_analysis.png")

plt.show()
