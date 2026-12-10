
import numpy as np
import pandas as pd
from pathlib import Path

# Load dataset
project_folder = Path(__file__).resolve().parent.parent
file_path = project_folder / "data" / "simulated_student_data.csv"

data = pd.read_csv(file_path)

# Extract input features
sleep_hours = data["sleep_hours"].values
study_hours = data["study_hours"].values

# Extract target values
exam_scores = data["exam_score"].values

# Create feature matrix
X = np.column_stack((
    np.ones(len(data)),
    sleep_hours,
    study_hours
))

# Create target vector
Y = exam_scores.reshape(-1, 1)

print("LINEAR ALGEBRA ANALYSIS")
print("----------------------")

print("\nFeature Matrix X:")
print(X[:5])

print("\nTarget Vector Y:")
print(Y[:5])

print("\nShape of X:", X.shape)
print("Shape of Y:", Y.shape)

# Matrix transpose
X_transpose = X.T

print("\nTranspose of X shape:", X_transpose.shape)

# Matrix multiplication
XTX = X_transpose @ X

print("\nX Transpose multiplied by X:")
print(XTX)

# Calculate determinant
determinant = np.linalg.det(XTX)

print("\nDeterminant of XTX:", determinant)

# Calculate matrix rank
matrix_rank = np.linalg.matrix_rank(XTX)

print("\nRank of XTX:", matrix_rank)

# Singular Value Decomposition
U, S, VT = np.linalg.svd(X)

print("\nSingular Values:")
print(S)

print("\nRank of Feature Matrix X:", np.linalg.matrix_rank(X))
