import joblib
import os
import pandas as pd
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix
from data_loading import load_and_preprocess_data

# Constants
MODELS_DIR = "models"
os.makedirs(MODELS_DIR, exist_ok=True)

def train_models():
    """
    Trains 3 SVM models (Linear, RBF, Polynomial) with probability=True.
    Saves models to models/ directory.
    Returns: A DataFrame comparing their performance.
    """
    print("🔄 Loading and preprocessing data...")
    X_train, X_test, y_train, y_test = load_and_preprocess_data()
    
    models = {
        "Linear SVM": SVC(kernel='linear', probability=True, random_state=42),
        "RBF SVM": SVC(kernel='rbf', probability=True, random_state=42),
        "Polynomial SVM": SVC(kernel='poly', degree=3, probability=True, random_state=42)
    }
    
    results = []
    
    print("🚀 Starting training of 3 SVM Kernels...")
    
    for name, model in models.items():
        print(f"   training: {name}...")
        model.fit(X_train, y_train)
        
        # Predictions
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1] # Probability of Class 1 (Approved/Y)
        
        # Metrics
        acc = accuracy_score(y_test, y_pred)
        try:
            auc = roc_auc_score(y_test, y_prob)
        except:
            auc = 0.5 # Should not happen usually
            
        print(f"   ✅ {name} -> Accuracy: {acc:.4f}, AUC: {auc:.4f}")
        
        # Save Model
        filename = os.path.join(MODELS_DIR, f"svm_{name.split()[0].lower()}.pkl")
        joblib.dump(model, filename)
        
        results.append({
            "Model": name,
            "Accuracy": acc,
            "ROC_AUC": auc,
            "Filename": filename
        })
        
    # Save comparison results
    results_df = pd.DataFrame(results)
    results_df.to_csv(os.path.join(MODELS_DIR, "model_comparison.csv"), index=False)
    print("\n🏆 Model Training Complete!")
    print(results_df)
    return results_df

if __name__ == "__main__":
    train_models()
