
import numpy as np
import pandas as pd
from pathlib import Path

# Locate and load dataset
project_folder = Path(__file__).resolve().parent.parent
file_path = project_folder / "data" / "simulated_student_data.csv"

data = pd.read_csv(file_path)

# Extract features and target
sleep = data["sleep_hours"].values
study = data["study_hours"].values
scores = data["exam_score"].values

# Create feature matrix with bias column
X = np.column_stack((
    np.ones(len(data)),
    sleep,
    study
))

# Train model using Normal Equation
weights = np.linalg.solve(
    X.T @ X,
    X.T @ scores
)

# Display model equation
print("EXAM SCORE PREDICTOR")
print("--------------------")

print("\nLearned model equation:")
print(
    f"Score = {weights[0]:.4f}"
    f" + {weights[1]:.4f} * Sleep"
    f" + {weights[2]:.4f} * Study"
)

# Get new student information
print("\nEnter new student details:")

new_sleep = float(input("Sleep hours per day: "))
new_study = float(input("Study hours per day: "))

# Validate inputs
if not (4 <= new_sleep <= 10):
    print("Warning: Sleep hours are outside the simulated data range.")

if not (1 <= new_study <= 10):
    print("Warning: Study hours are outside the simulated data range.")

# Predict exam score
new_student = np.array([
    1,
    new_sleep,
    new_study
])

predicted_score = new_student @ weights

# Display prediction
print("\nPREDICTION RESULT")
print("-----------------")

print("Sleep hours:", new_sleep)
print("Study hours:", new_study)

print("Predicted exam score:", round(predicted_score, 2))

# Keep prediction within the examination scale
reported_score = np.clip(predicted_score, 0, 100)

print("Score on 0-100 scale:", round(reported_score, 2))

if predicted_score != reported_score:
    print("Note: Prediction was capped to the valid score range.")

# Display recommendation
print("\nRECOMMENDATION")

if new_sleep < 7:
    print("Consider improving sleep duration.")

if new_study < 4:
    print("Consider maintaining a more consistent study schedule.")

if new_sleep >= 7 and new_study >= 4:
    print("Your sleep and study schedule is within the selected ranges.")

print("\nThis is an educational prediction based on simulated data.")
