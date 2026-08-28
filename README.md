# CreditWise Loan Approval System
## 🚀 Live Demo

[Try CreditWise Loan Approval System](https://credit-wise-loan-system-production.up.railway.app/)

A machine learning based loan approval prediction system that evaluates an applicant's financial, employment, personal and credit information to predict whether a loan application should be approved or rejected.

## Project Overview

CreditWise is designed to assist loan officers by providing a fast preliminary assessment of loan applications before final human verification.

The system uses historical loan application data to learn patterns associated with approved and rejected applications.

The trained machine learning model is integrated into a Flask web application where users can enter applicant information and receive an instant prediction.

## Problem Statement

Manual loan evaluation can be time-consuming, inconsistent and potentially biased.

The goal of this project is to build an intelligent loan approval system that can:

- Analyze applicant information automatically
- Identify patterns in historical loan applications
- Predict loan approval or rejection
- Provide a fast preliminary assessment
- Assist human loan officers in the decision-making process

> The prediction is intended as a preliminary machine-learning assessment and should not replace authorized human or financial review.

## Dataset

The dataset contains loan application records with personal, financial, employment and credit-related information.

### Features

- Applicant Income
- Coapplicant Income
- Employment Status
- Age
- Marital Status
- Dependents
- Credit Score
- Existing Loans
- DTI Ratio
- Savings
- Collateral Value
- Loan Amount
- Loan Term
- Loan Purpose
- Property Area
- Education Level
- Gender
- Employer Category

### Target

`Loan_Approved`

- `Yes` → Loan Approved
- `No` → Loan Rejected

## Data Preprocessing

The following preprocessing techniques were used:

- Missing value handling
- Numerical feature imputation
- Categorical feature imputation
- One-hot encoding for categorical variables
- Label encoding where required
- Feature scaling using StandardScaler
- Feature engineering for selected numerical variables

## Machine Learning Models

Multiple classification algorithms were evaluated:

1. Logistic Regression
2. K-Nearest Neighbors (KNN)
3. Gaussian Naive Bayes

Logistic Regression provided the best overall performance for this dataset and was selected as the final model.

## Model Performance

The final Logistic Regression model achieved approximately:

| Metric | Score |
|---|---:|
| Accuracy | 87.5% |
| Precision | 79.03% |
| Recall | 80.33% |
| F1 Score | 79.67% |

These results are based on the project's test data.

## Web Application

The trained model is integrated with a Flask web application.

The application provides:

- Applicant information form
- Financial information input
- Employment information input
- Loan details
- Credit profile information
- Loan approval prediction
- Modern responsive interface

## Project Structure

```text
Credit-Wise-Loan-System/
│
├── app.py
├── creditwise_model.pkl
├── loan_approval_data.csv
├── requirements.txt
├── .gitignore
│
├── static/
│   └── style.css
│
└── templates/
    └── index.html
