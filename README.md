
# Mathematical Foundations with Python
## Case Study 28 – Analysis of Sleep, Study Hours and Exam Performance

### 1. Project Overview

This project applies mathematical concepts using Python to study the relationship between students' sleep hours, study hours and examination scores.

The project demonstrates how mathematical foundations such as linear algebra, descriptive statistics, probability, gradient descent, linear regression, singular value decomposition and information theory can be implemented using Python libraries.

The analysis is performed using a simulated dataset of 100 student records.

**Important:** The dataset contains simulated responses generated using NumPy. It is intended for educational and mathematical analysis and does not represent an actual student survey.

### 2. Project Objectives

- Generate and analyse a structured student dataset.
- Apply descriptive statistics to understand the data.
- Understand matrices and linear algebra using NumPy.
- Implement linear regression using the Normal Equation.
- Understand and implement Gradient Descent.
- Compare two approaches to linear regression.
- Perform residual analysis to evaluate model errors.
- Demonstrate the Central Limit Theorem.
- Apply Singular Value Decomposition (SVD).
- Calculate entropy and information gain.
- Predict an examination score using a regression model.

### 3. Dataset Description

The dataset is stored in:

`data/simulated_student_data.csv`

It contains 100 records and the following four columns:

| Column | Description |
|---|---|
| student_id | Unique student identifier |
| sleep_hours | Daily sleep hours |
| study_hours | Daily study hours |
| exam_score | Examination score |

The dataset was generated using NumPy with a fixed random seed of 42 to make the results reproducible.

### 4. Mathematical Concepts Implemented

#### A. Linear Algebra
- Matrices and vectors
- Matrix multiplication
- Transpose of a matrix
- Determinant
- Matrix rank
- Singular values

#### B. Descriptive Statistics
- Mean
- Variance
- Standard deviation
- Correlation
- Correlation matrix

#### C. Gradient Descent
- Cost function
- Learning rate
- Weight updates
- Model convergence
- Loss curve

#### D. Linear Regression
- Normal Equation
- Regression coefficients
- Mean Squared Error (MSE)
- R-squared score
- Model comparison

#### E. Residual Analysis
- Residual calculation
- Residual distribution
- Histogram
- Q-Q plot
- Residual scatter plot

#### F. Central Limit Theorem
- Random sampling
- Sampling distribution
- Sample means
- Standard error
- Comparison with theoretical standard error

#### G. Singular Value Decomposition
- Matrix decomposition
- Singular values
- Information retention
- Matrix reconstruction
- Reconstruction error

#### H. Information Theory
- Entropy
- Data categorisation
- Weighted entropy
- Information gain

#### I. Prediction
- Applying regression coefficients
- Predicting examination scores
- Categorising predicted scores

### 5. Important Results

The following results were obtained from the analysis:

**Regression Model**

Exam Score = 30.0410 + 3.2730 × Sleep Hours + 4.9245 × Study Hours

**Model Performance**

| Metric | Result |
|---|---:|
| Mean Squared Error | 21.5612 |
| R-squared | 0.9008 |
| Gradient Descent Iterations | 133 |

**Correlation Results**

| Variables | Correlation |
|---|---:|
| Sleep Hours and Exam Score | 0.3645 |
| Study Hours and Exam Score | 0.8634 |
| Sleep Hours and Study Hours | -0.0340 |

**SVD Information Retention**

| Singular Values Retained | Information Retained |
|---|---:|
| 1 | 93.62% |
| 2 | 99.95% |
| 3 | 100.00% |

**Prediction Example**

For a student sleeping 7 hours and studying 5 hours daily, the model predicts an examination score of approximately 77.57.

These results describe the simulated dataset only and should not be interpreted as evidence of real-world student behaviour.

### 6. Technologies and Libraries

- Python
- NumPy
- Pandas
- Matplotlib
- SciPy
- JupyterLab

### 7. Project Structure

```text
Mathematical_Foundations_Case_Study_28/
│
├── data/
│   └── simulated_student_data.csv
│
├── documentation/
│   └── data_dictionary.md
│
├── notebooks/
│   └── Case_Study_28_Sleep_Study_Exam_Score.ipynb
│
├── plots/
│   ├── notebook_clt_distribution.png
│   ├── notebook_loss_curve.png
│   ├── notebook_qq_plot.png
│   ├── notebook_residual_distribution.png
│   ├── notebook_residual_plot.png
│   └── notebook_svd_analysis.png
│
├── results/
│   ├── model_comparison.csv
│   └── notebook_model_comparison.csv
│
├── src/
│   ├── clt_demo.py
│   ├── data_analysis.py
│   ├── descriptive_statistics.py
│   ├── entropy_analysis.py
│   ├── generate_data.py
│   ├── gradient_descent.py
│   ├── linear_algebra.py
│   ├── normal_equation.py
│   ├── predict_score.py
│   ├── residual_analysis.py
│   └── svd_analysis.py
│
├── README.md
└── requirements.txt
```

### 8. Installation and Setup

Clone or download the project and open its folder in Terminal.

Create a virtual environment:

```bash
python -m venv venv
```

Activate the environment on macOS:

```bash
source venv/bin/activate
```

Install the required libraries:

```bash
python -m pip install -r requirements.txt
```

### 9. Running the Project

Open the project folder in Terminal and activate the virtual environment.

Start JupyterLab:

```bash
jupyter lab notebooks
```

Open the notebook:

`Case_Study_28_Sleep_Study_Exam_Score.ipynb`

Select the project Python kernel and execute the notebook cells from beginning to end.

### 10. Conclusion

This project demonstrates the practical application of mathematical foundations using Python.

It combines statistical analysis, linear algebra, probability, optimisation and machine learning concepts to analyse a simulated student dataset.

The project also demonstrates how mathematical methods can be implemented computationally, visualised through graphs and interpreted through numerical results.

The exercise provides a practical understanding of how mathematics supports data analysis and predictive modelling.

---

**Project:** Mathematical Foundations with Python  
**Case Study:** 28  
**Academic Level:** MCA Semester I
