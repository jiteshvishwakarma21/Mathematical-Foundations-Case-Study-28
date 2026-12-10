# Data Dictionary
## Case Study 28: Sleep, Study and Exam Score

**Dataset:** simulated_student_data.csv

**Number of records:** 100

**Data source:** Synthetic data generated using Python and NumPy with a fixed random seed of 42.

| Column | Data type | Description |
|---|---|---|
| student_id | String | Unique identifier for each simulated student |
| sleep_hours | Float | Simulated average sleep hours per night |
| study_hours | Float | Simulated average daily study hours |
| exam_score | Float | Simulated examination score out of 100 |

## Data Generation

Sleep hours were generated between 4 and 10 hours.

Study hours were generated between 1 and 10 hours.

Exam scores were generated using:

Score = 25 + (4 × Sleep Hours) + (5 × Study Hours) + Random Error

Random error was generated using a Normal distribution with mean 0 and standard deviation 5.

Scores were restricted to the range 0–100.

## Dataset Limitations

This dataset contains simulated rather than real student survey responses. It is intended for demonstrating mathematical and machine-learning techniques and should not be treated as empirical evidence about actual students.
