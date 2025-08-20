# Credit Delinquency Prediction using Logistic Regression

## 📌 Project Overview

    This project predicts whether a customer will become delinquent (miss loan/credit payments) using financial and behavioral features. I implemented Logistic Regression from scratch (no built-in sklearn model). The model was trained and evaluated on a structured dataset. The application is deployed using Streamlit, providing an interactive web-based interface for predictions. This project demonstrates both mathematical understanding of Logistic Regression and practical deployment of ML models.

## 🚀 Features

    Logistic Regression implementation from scratch (gradient descent optimization).

    Model evaluation using metrics: Accuracy, Precision, Recall, F1-score, ROC-AUC.

    Interactive Streamlit app to input customer data and get predictions in real-time.

    Clean workflow: data preprocessing → model training → evaluation → deployment.

## 📂 Project Structure
    ├── data/                      # Dataset (if not private)
    ├── app.py                     # Streamlit app script
    ├── logistic_regression.py     # Custom Logistic Regression class
    ├── utils.py                   # Helper functions (preprocessing, metrics)
    ├── requirements.txt           # Dependencies
    ├── README.md                  # Project documentation


## ⚙️ Installation

### Clone the repo:
    git clone https://github.com/ishivanim/Account_Delinquency_jobsim
    cd credit-delinquency-logistic

### Install dependencies:
    pandas numpy streamlit scikit.learn joblib imblearn

### Run the Streamlit app:
    streamlit run deliquency.py

## 📊 Model Training

    The model was trained on customer financial data with features such as:

        1. Income
        2. Credit Score
        3. Credit Utilization
        4. Account Tenure
        5. Missed payments
        6. Debt to income ratio
        7. Employment status
        8. Loan balance

## Workflow:

    Data Cleaning & Imputation

    Feature Scaling (Standardization)

    Logistic Regression Training with Gradient Descent

    Model Evaluation

## 🖥️ Streamlit App

Users can enter customer details via a form.

The model outputs:
    Risk classification (Delinquent / Non-Delinquent).

## Licence
    This is an open source program. Feel free to improve the model's performance

## Author 
    Shivani Lange