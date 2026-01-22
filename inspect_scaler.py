
import joblib
import sys

try:
    scaler = joblib.load('scaler.pkl')
    print("Features:", scaler.feature_names_in_)
except Exception as e:
    print(e)
