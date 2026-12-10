
import pandas as pd
from pathlib import Path

# Locate the dataset
project_folder = Path(__file__).resolve().parent.parent
file_path = project_folder / "data" / "simulated_student_data.csv"

# Load the dataset
data = pd.read_csv(file_path)

print("DATASET INFORMATION")
print("-------------------")

print("\nDataset shape:")
print(data.shape)

print("\nColumn names:")
print(data.columns.tolist())

print("\nMissing values:")
print(data.isnull().sum())

print("\nDuplicate records:")
print(data.duplicated().sum())

print("\nData types:")
print(data.dtypes)

print("\nFirst 10 student records:")
print(data.head(10))
