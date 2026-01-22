import joblib
import pandas as pd
import numpy as np
import os

# Constants
ARTIFACTS_DIR = "artifacts"
MODELS_DIR = "models"
ENCODERS_PATH = os.path.join(ARTIFACTS_DIR, "encoders.pkl")
SCALER_PATH = os.path.join(ARTIFACTS_DIR, "scaler.pkl")

class LoanPredictor:
    def __init__(self):
        """Initializes the predictor by loading resources."""
        self.encoders = self._load_encoders()
        self.scaler = self._load_scaler()
        self.models = self._load_models()
        
    def _load_encoders(self):
        if not os.path.exists(ENCODERS_PATH):
            raise FileNotFoundError("Encoders not found. Run model_training.py first.")
        return joblib.load(ENCODERS_PATH)
        
    def _load_scaler(self):
        if not os.path.exists(SCALER_PATH):
            raise FileNotFoundError("Scaler not found. Run model_training.py first.")
        return joblib.load(SCALER_PATH)
        
    def _load_models(self):
        model_files = {
            "Linear SVM": "svm_linear.pkl",
            "RBF SVM": "svm_rbf.pkl",
            "Polynomial SVM": "svm_polynomial.pkl"
        }
        loaded_models = {}
        for name, filename in model_files.items():
            path = os.path.join(MODELS_DIR, filename)
            if os.path.exists(path):
                loaded_models[name] = joblib.load(path)
        return loaded_models

    def predict(self, input_data):
        """
        Predicts approval probability using all loaded models.
        Args:
            input_data (dict): Dictionary containing all 11 features.
        Returns:
            list of dict: [{"model": name, "probability": float, "approved": bool}, ...]
        """
        # 1. Convert Input to DataFrame
        # Ensure column order matches training, minus Loan_ID
        cols = ['Gender', 'Married', 'Dependents', 'Education', 'Self_Employed', 
                'ApplicantIncome', 'CoapplicantIncome', 'LoanAmount', 
                'Loan_Amount_Term', 'Credit_History', 'Property_Area']
        
        df = pd.DataFrame([input_data])
        
        # 2. Encode Categoricals
        for col, le in self.encoders.items():
            if col in df.columns:
                val = df[col].iloc[0]
                # Safe transformation
                try:
                    df[col] = le.transform([val])
                except ValueError:
                    # Fallback for unseen labels
                    df[col] = le.transform([le.classes_[0]])
        
        # Ensure Credit_History is int if it was passed as something else
        # (Though UI usually passes correct type, validation helps)
        
        # 3. Scale Features
        # Scaler expects all columns.
        df_scaled = self.scaler.transform(df)
        
        # 4. Predict with each model
        results = []
        for name, model in self.models.items():
            # Handle probability extraction robustly
            # Case 1: Classes are strings ['N', 'Y']
            # Case 2: Classes are encoded ints [0, 1] (where 1 is usually 'Y')
            
            prob = 0.0
            positive_class_index = -1
            
            # Try to find 'Y' or 1
            if 'Y' in model.classes_:
                positive_class_index = list(model.classes_).index('Y')
            elif 1 in model.classes_:
                positive_class_index = list(model.classes_).index(1)
            else:
                # Fallback: assume the last class is the positive/agreed one (e.g. sorted 0, 1)
                positive_class_index = 1 if len(model.classes_) > 1 else 0
            
            if hasattr(model, "predict_proba"):
                probs = model.predict_proba(df_scaled)[0]
                prob = probs[positive_class_index]
            else:
                # Fallback if no probability (shouldn't happen with probability=True)
                pred = model.predict(df_scaled)[0]
                prob = 1.0 if (pred == 'Y' or pred == 1) else 0.0
            
            results.append({
                "Model": name,
                "Probability": prob,
                "Approved": prob > 0.5
            })
            
        return results

    def get_model_comparison(self):
        """Returns the training comparison CSV if it exists."""
        path = os.path.join(MODELS_DIR, "model_comparison.csv")
        if os.path.exists(path):
            return pd.read_csv(path)
        return None
