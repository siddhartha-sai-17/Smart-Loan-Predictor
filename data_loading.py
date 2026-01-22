import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
import os

# Constants
DATA_PATH = "train_u6lujuX_CVtuZ9i.csv"
ARTIFACTS_DIR = "artifacts"
ENCODERS_PATH = os.path.join(ARTIFACTS_DIR, "encoders.pkl")
SCALER_PATH = os.path.join(ARTIFACTS_DIR, "scaler.pkl")

# Ensure artifacts dir exists
os.makedirs(ARTIFACTS_DIR, exist_ok=True)

def load_and_preprocess_data():
    """
    Loads dataset, imputes missing values, encodes categoricals, scales numericals.
    Returns: X_train, X_test, y_train, y_test
    """
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Dataset not found at {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)
    
    # 1. Handling Missing Values (Simple Imputation)
    # Categorical -> Mode
    cat_cols = ['Gender', 'Married', 'Dependents', 'Self_Employed', 'Credit_History', 'Loan_Amount_Term']
    for col in cat_cols:
        df[col] = df[col].fillna(df[col].mode()[0])

    # Numerical -> Median
    num_cols = ['LoanAmount', 'ApplicantIncome', 'CoapplicantIncome'] # LoanAmount is main one with NaN
    for col in num_cols:
        if col in df.columns:
             df[col] = df[col].fillna(df[col].median())

    # 2. Drop Loan_ID (not predictive)
    if 'Loan_ID' in df.columns:
        df = df.drop('Loan_ID', axis=1)

    # 3. Encoding Categorical Features
    # We must save encoders to handle inference later
    encoders = {}
    
    # Identify object columns (and Credit_History which is float but categorical)
    object_cols = df.select_dtypes(include=['object']).columns.tolist()
    
    # 'Credit_History' is effectively categorical (0.0 or 1.0), best to encode or treat as is.
    # We will treat 1.0/0.0 as numerical binary for SVM, so no label encoding needed if it's already 0/1.
    # However, missing values made it float. After fillna, we can ensure it is int.
    df['Credit_History'] = df['Credit_History'].astype(int)
    
    for col in object_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        encoders[col] = le
        
    # Save Encoders
    joblib.dump(encoders, ENCODERS_PATH)
    print(f"✅ Encoders saved to {ENCODERS_PATH}")

    # 4. Splitting Target
    X = df.drop('Loan_Status', axis=1)
    y = df['Loan_Status'] # Already encoded via loop above (Loan_Status is object 'Y'/'N')

    # 5. Scaling Numerical Features
    # SVM requires scaling. We scale ALL features or just numericals? 
    # Usually better to standard scale everything for SVM, or at least the continuous ones.
    # Let's scale everything for simplicity and consistency with RBF kernels.
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Save Scaler
    joblib.dump(scaler, SCALER_PATH)
    print(f"✅ Scaler saved to {SCALER_PATH}")

    # 6. Train/Test Split
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
    
    return X_train, X_test, y_train, y_test

if __name__ == "__main__":
    try:
        X_train, X_test, y_train, y_test = load_and_preprocess_data()
        print(f"Data processed successfully. Training Shape: {X_train.shape}")
    except Exception as e:
        print(f"Error: {e}")
