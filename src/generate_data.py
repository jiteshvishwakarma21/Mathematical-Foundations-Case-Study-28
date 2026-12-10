
import numpy as np
import pandas as pd
from pathlib import Path

# Keep the dataset reproducible
np.random.seed(42)

# Number of simulated students
number_of_students = 100

# Generate student sleep and study hours
sleep_hours = np.random.uniform(4, 10, number_of_students)
study_hours = np.random.uniform(1, 10, number_of_students)

# Generate random variation
random_error = np.random.normal(0, 5, number_of_students)

# Generate exam scores using a mathematical relationship
exam_scores = (
    25
    + (4 * sleep_hours)
    + (5 * study_hours)
    + random_error
)

# Keep exam scores between 0 and 100
exam_scores = np.clip(exam_scores, 0, 100)

# Create a DataFrame
student_data = pd.DataFrame({
    "student_id": [
        f"S{i:03d}" for i in range(1, number_of_students + 1)
    ],
    "sleep_hours": np.round(sleep_hours, 2),
    "study_hours": np.round(study_hours, 2),
    "exam_score": np.round(exam_scores, 2)
})

# Find the project data folder
project_folder = Path(__file__).resolve().parent.parent
data_folder = project_folder / "data"

# Save the dataset
data_folder.mkdir(parents=True, exist_ok=True)
file_path = data_folder / "simulated_student_data.csv"

student_data.to_csv(file_path, index=False)

# Display dataset information
print("SIMULATED STUDENT DATASET CREATED")
print("---------------------------------")
print("Total students:", len(student_data))
print("\nFirst 5 records:")
print(student_data.head())

print("\nDataset summary:")
print(student_data.describe())

print("\nSaved at:", file_path)
