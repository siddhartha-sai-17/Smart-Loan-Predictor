
import joblib
import pandas as pd
import numpy as np
import sys

try:
    print("Loading resources...")
    model = joblib.load("rbf_loan_model.pkl")
    scaler = joblib.load("scaler.pkl")
    encoders = joblib.load("encoders.pkl")
    
    # Inputs mimicking UI
    applicant_income = 50000
    loan_amount = 100
    credit_history = "Yes"
    employment_status = "Self-Employed"
    property_area = "Urban"
    
    print("Preparing input data...")
    dummy_loan_id = "LP001002"
    if "Loan_ID" in encoders and len(encoders["Loan_ID"].classes_) > 0:
        dummy_loan_id = encoders["Loan_ID"].classes_[0]

    input_data = {
        "Loan_ID": [dummy_loan_id],
        "Gender": ["Male"],
        "Married": ["Yes"],
        "Dependents": ["0"],
        "Education": ["Graduate"],
        "Self_Employed": [1 if employment_status == "Self-Employed" else 0], # Note: this will be overwritten
        "ApplicantIncome": [applicant_income],
        "CoapplicantIncome": [0],
        "LoanAmount": [loan_amount],
        "Loan_Amount_Term": [360],
        "Credit_History": [1.0 if credit_history == "Yes" else 0.0],
        "Property_Area": [property_area]
    }
    
    se_val = "Yes" if employment_status == "Self-Employed" else "No"
    input_data["Self_Employed"] = [se_val]
    
    input_df = pd.DataFrame(input_data)
    
    expected_cols = ['Loan_ID', 'Gender', 'Married', 'Dependents', 'Education', 'Self_Employed', 
                     'ApplicantIncome', 'CoapplicantIncome', 'LoanAmount', 'Loan_Amount_Term', 
                     'Credit_History', 'Property_Area']
    input_df = input_df[expected_cols]
    
    print("Encoding...")
    for col in input_df.columns:
        if col in encoders:
            le = encoders[col]
            val = input_df[col][0]
            if isinstance(val, int) and le.classes_.dtype == object:
                val = str(val)
            elif isinstance(val, str) and np.issubdtype(le.classes_.dtype, np.integer):
                val = int(val)
            
            if val in le.classes_:
                input_df[col] = le.transform([val])
            else:
                input_df[col] = le.transform([le.classes_[0]])
                
    print("Scaling...")
    input_df_scaled = scaler.transform(input_df)
    
    print("Predicting...")
    pred = model.predict(input_df_scaled)[0]
    print(f"Prediction success! Result: {pred}")

except Exception as e:
    print(f"FAILED: {e}")
    sys.exit(1)
