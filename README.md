# Loan-Approval-Prediction-Model
# Loan Approval Decision System Using Machine Learning

A machine learning project developed using Python for predicting whether a loan application should be approved or rejected based on applicant information and financial data.

The project uses historical loan application records and applies machine learning techniques to automate the loan approval process and improve decision consistency. 

---

# Project Overview

The system analyzes applicant information such as income, education, employment status, credit history, and loan amount to predict loan approval decisions.

The project includes:

* Data preprocessing and cleaning
* Handling missing values
* Feature encoding
* Decision Tree Classification
* Gradient Boosting Classification
* Model evaluation and comparison

---

# Dataset Features

The dataset contains information about loan applicants, including:

* Gender
* Married
* Dependents
* Education
* Self_Employed
* ApplicantIncome
* CoapplicantIncome
* LoanAmount
* Loan_Amount_Term
* Credit_History
* Property_Area
* Loan_Status (Target Variable)



---

# Data Preprocessing

Before training the models, the dataset was cleaned and prepared by:

* Removing unnecessary columns
* Converting categorical data into numerical values
* Handling missing values using median and mode
* Converting special values such as `3+` into numerical format



---

# Machine Learning Models Used

## Decision Tree Classifier

Used for predicting loan approval by splitting data based on feature importance.

### Advantages

* Easy to understand
* Fast predictions
* Handles numerical and categorical data

### Limitations

* Can overfit on small datasets
* Sensitive to data changes



---

## Gradient Boosting Classifier

An ensemble learning model that combines multiple decision trees to improve prediction accuracy.

### Advantages

* Higher prediction performance
* Handles complex relationships

### Limitations

* Slower training
* More computationally expensive



---

# Model Evaluation

The models were evaluated using prediction accuracy.

| Model             | Performance             |
| ----------------- | ----------------------- |
| Decision Tree     | Higher Accuracy         |
| Gradient Boosting | Slightly Lower Accuracy |

The Decision Tree performed better due to the small dataset size and the importance of features such as `Credit_History`. 

---

# Technologies Used

| Technology       | Purpose                   |
| ---------------- | ------------------------- |
| Python           | Main programming language |
| Pandas           | Data preprocessing        |
| NumPy            | Numerical operations      |
| Scikit-learn     | Machine learning models   |
| Matplotlib       | Visualization             |
| Jupyter Notebook | Development environment   |
| Git & GitHub     | Version control           |

---

# Project Structure

```
Loan Approval Decision System/
│
├── Dataset
├── Python Scripts
├── Jupyter Notebook
├── Trained Models
├── Report
└── README.md
```

---

# Example Code

## Decision Tree

```
from sklearn.tree import DecisionTreeClassifier

model = DecisionTreeClassifier()
model.fit(X_train, y_train)
```

---

## Gradient Boosting

```
from sklearn.ensemble import GradientBoostingClassifier

gb_model = GradientBoostingClassifier()
gb_model.fit(X_train, y_train)
```

---

# Applications

This project can be applied to:

* Loan approval systems
* Credit scoring
* Financial decision systems
* Fraud detection



---

# Future Improvements

Possible improvements include:

* Using larger datasets
* Trying advanced machine learning models
* Hyperparameter tuning
* Building a web application interface
* Real-time prediction systems

---

# Learning Outcomes

This project demonstrates practical understanding of:

* Data preprocessing
* Machine learning workflows
* Classification algorithms
* Model evaluation
* Python data science tools

---

# Project Purpose

This repository was created to demonstrate practical machine learning and Python development skills through the implementation of a Loan Approval Decision System using supervised learning techniques.
