
import joblib
import sys

with open("debug_info.txt", "w") as f:
    try:
        scaler = joblib.load('scaler.pkl')
        f.write(f"Scaler Type: {type(scaler)}\n")
        if hasattr(scaler, "feature_names_in_"):
            f.write(f"Feature Names In: {scaler.feature_names_in_}\n")
        
        encoders = joblib.load('encoders.pkl')
        f.write(f"Encoder Keys: {list(encoders.keys())}\n")
        
        if "Loan_ID" in encoders:
            f.write("Loan_ID is in encoders.\n")
        else:
            f.write("Loan_ID is NOT in encoders.\n")
            
    except Exception as e:
        f.write(f"Error: {e}\n")
