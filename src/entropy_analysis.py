
import numpy as np
import pandas as pd
from pathlib import Path

# Load dataset
project_folder = Path(__file__).resolve().parent.parent
file_path = project_folder / "data" / "simulated_student_data.csv"

data = pd.read_csv(file_path)

# Extract sleep hours and exam scores
sleep = data["sleep_hours"].values
scores = data["exam_score"].values

# Divide exam scores into three categories
categories = np.where(
    scores < 60,
    "Low",
    np.where(scores < 80, "Medium", "High")
)

# Calculate entropy
def calculate_entropy(values):

    _, counts = np.unique(values, return_counts=True)

    probabilities = counts / len(values)

    entropy = -np.sum(
        probabilities * np.log2(probabilities)
    )

    return entropy


# Calculate initial entropy
initial_entropy = calculate_entropy(categories)

# Split students based on sleep hours
sleep_threshold = np.median(sleep)

left_group = categories[sleep <= sleep_threshold]
right_group = categories[sleep > sleep_threshold]

# Calculate weighted entropy after splitting
left_entropy = calculate_entropy(left_group)
right_entropy = calculate_entropy(right_group)

weighted_entropy = (
    (len(left_group) / len(categories)) * left_entropy
    + (len(right_group) / len(categories)) * right_entropy
)

# Calculate information gain
information_gain = initial_entropy - weighted_entropy

print("ENTROPY AND INFORMATION GAIN")
print("-----------------------------")

print("\nExam score categories:")
print(pd.Series(categories).value_counts())

print("\nInitial entropy:", initial_entropy)

print("\nSleep hour split threshold:", sleep_threshold)
print("Students in left group:", len(left_group))
print("Students in right group:", len(right_group))

print("\nLeft group entropy:", left_entropy)
print("Right group entropy:", right_entropy)

print("\nWeighted entropy:", weighted_entropy)
print("Information gain:", information_gain)

# Display interpretation
if information_gain > 0:
    print("\nThe sleep-hour split reduces uncertainty.")
else:
    print("\nThe sleep-hour split does not reduce uncertainty.")
