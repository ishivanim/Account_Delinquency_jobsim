import numpy as np
import joblib
import streamlit as st
import pandas as pd

encoder = joblib.load("Label_encoder.pkl")
min_values = joblib.load("min_values.pkl")
max_values = joblib.load("max_values.pkl")
weights = joblib.load("weights.pkl")
intercepts = joblib.load("intercepts.pkl")

st.set_page_config(page_title = "Account Delinquency Checker", layout = "centered")

st.title("📅Account Delinquency Checker📅")

st.write("Enter the following credentials to understand if the account is Deliquent or Not")

Income = st.number_input("Enter your income",min_value = 0.0, format = "%.4f")
Credit_Score = st.number_input("Enter your credit score",min_value = 0.0, format = "%.4f")
Credit_Utilization = st.number_input("How much is your credit utilization",min_value = 0.0, format = "%.4f")
Missed_Payments = st.number_input("Total number of missed payments",min_value = 0.0, format = "%.4f")
Loan_Balance = st.number_input("Enter your loan balance",min_value = 0.0, format = "%.4f")
Debt_to_Income_Ratio = st.number_input("Enter your debt to income ratio",min_value = 0.0, format = "%.4f")
Account_Tenure = st.number_input("Enter your account tenure",min_value = 0.0, format = "%.4f")
Employment_Status = st.selectbox("What is your employment status", ["Employed", "Self-employed", "Unemployed", "Retired"])

user_input = {
    "Income" : Income,
    "Credit_Score" : Credit_Score,
    "Credit_Utilization" : Credit_Utilization,
    "Missed_Payments" : Missed_Payments,
    "Loan_Balance" : Loan_Balance,
    "Debt_to_Income_Ratio" : Debt_to_Income_Ratio,
    "Account_Tenure" : Account_Tenure,
    "Employment_Status" : Employment_Status
}

def label_employment(x):
    s = str(user_input["Employment_Status"]).strip().lower()
    if s == "employed":
        return 0
    elif s == "self-employed":
        return 2
    elif s == "unemployed":
        return 3
    elif s == "retired":
        return 1
    return x.title()


user_input["Employment_Status"] =label_employment(user_input["Employment_Status"])

normalized_data = pd.DataFrame([{
    "Income" : (user_input["Income"] - min_values["Income"])/(max_values["Income"] - min_values["Income"]),
    "Credit_Score" : (user_input["Credit_Score"] - min_values["Credit_Score"])/(max_values["Credit_Score"] - min_values["Credit_Score"]),
    "Credit_Utilization" : (user_input["Credit_Utilization"] - min_values["Credit_Utilization"])/(max_values["Credit_Utilization"] - min_values["Credit_Utilization"]),
    "Missed_Payments" : (user_input["Missed_Payments"] - min_values["Missed_Payments"])/(max_values["Missed_Payments"] - min_values["Missed_Payments"]),
    "Loan_Balance" : (user_input["Loan_Balance"] - min_values["Loan_Balance"])/(max_values["Loan_Balance"] - min_values["Loan_Balance"]),
    "Debt_to_Income_Ratio" : (user_input["Debt_to_Income_Ratio"] - min_values["Debt_to_Income_Ratio"])/(max_values["Debt_to_Income_Ratio"] - min_values["Debt_to_Income_Ratio"]),
    "Account_Tenure" : (user_input["Account_Tenure"] - min_values["Account_Tenure"])/(max_values["Account_Tenure"] - min_values["Account_Tenure"]),
    "Employment_Status" : (user_input["Employment_Status"] - min_values["Employment_Status"])/(max_values["Employment_Status"] - min_values["Employment_Status"]),
}])


if st.button("Predict deliquency status"):

    x = normalized_data.values
    z = np.dot(x, weights.T) + intercepts
    pred = 1/(1 + np.exp(-z))
    
    predictions = 1 if pred>0.45 else 0

    if predictions == 0:
        st.success("This account is not deliquent")
    elif predictions == 1:
        st.success("This account is deliquent")