
import numpy as np
import pandas as pd
from pathlib import Path

# Load the dataset
project_folder = Path(__file__).resolve().parent.parent
file_path = project_folder / "data" / "simulated_student_data.csv"

data = pd.read_csv(file_path)

# Extract numerical columns
sleep = data["sleep_hours"].values
study = data["study_hours"].values
score = data["exam_score"].values

print("PROBABILITY AND STATISTICS ANALYSIS")
print("-----------------------------------")

# 1. Calculate means
print("\n1. MEAN")
print("Sleep mean:", np.mean(sleep))
print("Study mean:", np.mean(study))
print("Exam score mean:", np.mean(score))

# 2. Calculate variance
print("\n2. VARIANCE")
print("Sleep variance:", np.var(sleep))
print("Study variance:", np.var(study))
print("Exam score variance:", np.var(score))

# 3. Calculate standard deviation
print("\n3. STANDARD DEVIATION")
print("Sleep standard deviation:", np.std(sleep))
print("Study standard deviation:", np.std(study))
print("Exam score standard deviation:", np.std(score))

# 4. Calculate covariance matrix
print("\n4. COVARIANCE MATRIX")

covariance_matrix = np.cov(
    np.column_stack((sleep, study, score)),
    rowvar=False
)

print(covariance_matrix)

# 5. Calculate correlation matrix
print("\n5. CORRELATION MATRIX")

correlation_matrix = np.corrcoef(
    np.column_stack((sleep, study, score)),
    rowvar=False
)

print(correlation_matrix)

# 6. Calculate individual correlations
print("\n6. INDIVIDUAL CORRELATIONS")

print(
    "Sleep and exam score:",
    np.corrcoef(sleep, score)[0, 1]
)

print(
    "Study and exam score:",
    np.corrcoef(study, score)[0, 1]
)

print(
    "Sleep and study:",
    np.corrcoef(sleep, study)[0, 1]
)

# 7. Calculate sample variance
print("\n7. SAMPLE VARIANCE")

print("Sleep sample variance:", np.var(sleep, ddof=1))
print("Study sample variance:", np.var(study, ddof=1))
print("Score sample variance:", np.var(score, ddof=1))
