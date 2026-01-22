import streamlit as st
import pandas as pd
import time
from prediction import LoanPredictor

# -----------------------------------------------------------------------------
# 1️⃣ Page Layout & Configuration
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Smart Loan Approval (v2.0)",
    page_icon="🎓",
    layout="wide", # Wide layout for comparison tables
    initial_sidebar_state="collapsed"
)

# Initialize Predictor
@st.cache_resource
def get_predictor():
    return LoanPredictor()

try:
    predictor = get_predictor()
except Exception as e:
    st.error(f"❌ System Error: Could not initialize AI Core. {e}")
    st.stop()

# -----------------------------------------------------------------------------
# 2️⃣ Global CSS: Professional & Academic Theme
# -----------------------------------------------------------------------------
style_css = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Roboto:wght@300;400;500;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Roboto', sans-serif;
        font-size: 18px; /* Increased base size */
    }

    /* Professional Background */
    .stApp {
        background-color: #f0f2f6;
    }
    
    /* Main Content Card & Text Visibility Fix */
    div.block-container {
        background-color: white;
        padding: 3rem;
        border-radius: 12px;
        box-shadow: 0 4px 20px rgba(0,0,0,0.08);
        max-width: 1200px;
        color: #1e293b !important; 
    }

    h1, h2, h3, h4, h5, h6, p, label, .stMarkdown, .stRadio div[role="radiogroup"] p {
        color: #1e293b !important; 
        font-size: 1.1rem !important; /* Slightly larger text elements */
    }

    h1 {
        font-weight: 700;
        color: #1e3a8a !important; 
        font-size: 3rem !important; /* Main Title */
    }
    
    h3 {
        color: #334155 !important;
        font-weight: 500;
        margin-top: 2rem;
        font-size: 1.5rem !important;
    }
    
    /* Inputs - Dark Text & Visible Borders */
    .stTextInput input, .stNumberInput input, .stSelectbox div[data-baseweb="select"] > div {
        background-color: #f8fafc !important;
        border: 1px solid #cbd5e1 !important;
        color: #0f172a !important; 
        font-size: 1.1rem !important; /* Larger input text */
    }
    
    /* Input Label fix */
    .stNumberInput label p, .stSelectbox label p, .stTextInput label p {
        color: #334155 !important;
        font-size: 1.15rem !important; /* Larger labels */
    }
    
    /* Result Badges */
    .metric-card {
        background-color: #f1f5f9;
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        padding: 15px;
        text-align: center;
    }
    
    .probability-bar {
        height: 10px;
        background-color: #e2e8f0;
        border-radius: 5px;
        overflow: hidden;
        margin-top: 5px;
    }
</style>
"""
st.markdown(style_css, unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# 3️⃣ Header & Introduction
# -----------------------------------------------------------------------------
col_h1, col_h2 = st.columns([3, 1])
with col_h1:
    st.title("🎓 Smart Loan Approval System")
    st.markdown("**Production-Grade SVM Ensemble** | *Academic Verification Wrapper*")
with col_h2:
    st.image("https://img.icons8.com/color/96/000000/university.png", width=60) # Placeholder icon

st.markdown("---")

# -----------------------------------------------------------------------------
# 4️⃣ Sample Applicant Buttons (Quick Fill)
# -----------------------------------------------------------------------------
st.markdown("### 🧪 Test Scenarios")
col_s1, col_s2, col_s3 = st.columns(3)

# Session State for Inputs
if 'income' not in st.session_state: st.session_state['income'] = 5000
if 'loan_amt' not in st.session_state: st.session_state['loan_amt'] = 120
if 'credit' not in st.session_state: st.session_state['credit'] = "Yes"
if 'emp_status' not in st.session_state: st.session_state['emp_status'] = "Employed"
if 'prop_area' not in st.session_state: st.session_state['prop_area'] = "Urban"

if col_s1.button("🟢 Low Risk (Ideal)"):
    st.session_state['income'] = 8000
    st.session_state['loan_amt'] = 100
    st.session_state['credit'] = "Yes"
    st.session_state['emp_status'] = "Employed"
    st.session_state['prop_area'] = "Urban"
    st.rerun()

if col_s2.button("🟡 Medium Risk"):
    st.session_state['income'] = 4000
    st.session_state['loan_amt'] = 150
    st.session_state['credit'] = "Yes"
    st.session_state['emp_status'] = "Self-Employed"
    st.session_state['prop_area'] = "Semiurban"
    st.rerun()

if col_s3.button("🔴 High Risk (Uncertain)"):
    st.session_state['income'] = 2500
    st.session_state['loan_amt'] = 200
    st.session_state['credit'] = "No"
    st.session_state['emp_status'] = "Employed"
    st.session_state['prop_area'] = "Rural"
    st.rerun()

# -----------------------------------------------------------------------------
# 5️⃣ Inputs Form (2 Column Grid)
# -----------------------------------------------------------------------------
st.markdown("### 📝 Application Details")

with st.container():
    c1, c2 = st.columns(2, gap="large")
    
    with c1:
        st.subheader("Financial Profile")
        applicant_income = st.number_input("Monthly Income ($)", min_value=0, value=st.session_state['income'], step=100)
        coapplicant_income = st.number_input("Co-Applicant Income ($)", min_value=0, value=0, step=100)
        loan_amount = st.number_input("Loan Amount requested (in $1000s)", min_value=0, value=st.session_state['loan_amt'], step=10)
        loan_term = st.selectbox("Loan Term (Months)", (360, 180, 120, 60))

    with c2:
        st.subheader("Personal & Credit")
        credit_history = st.radio("Credit History Meets Guidelines?", ("Yes", "No"), index=0 if st.session_state['credit']=="Yes" else 1, horizontal=True)
        employment_status = st.selectbox("Employment Status", ("Employed", "Self-Employed"), index=0 if st.session_state['emp_status']=="Employed" else 1)
        property_area = st.selectbox("Property Area", ("Urban", "Semiurban", "Rural"), index=["Urban", "Semiurban", "Rural"].index(st.session_state['prop_area']))
        
        # Hidden inputs fixed for simplicity in demo
        gender = "Male"
        married = "Yes" 
        dependents = "0"
        education = "Graduate" 

# -----------------------------------------------------------------------------
# 6️⃣ Analysis Engine
# -----------------------------------------------------------------------------
st.markdown("---")
analyze_btn = st.button("🚀 Analyze Application with AI Models", type="primary", use_container_width=True)

if analyze_btn:
    with st.spinner("Running Ensemble SVM Inference..."):
        time.sleep(1) # Dramatic pause for demo effect
        
        # Prepare Input
        input_data = {
            "Gender": gender,
            "Married": married,
            "Dependents": dependents,
            "Education": education,
            "Self_Employed": "No" if employment_status == "Employed" else "Yes",
            "ApplicantIncome": applicant_income,
            "CoapplicantIncome": coapplicant_income,
            "LoanAmount": loan_amount,
            "Loan_Amount_Term": loan_term,
            "Credit_History": 1.0 if credit_history == "Yes" else 0.0,
            "Property_Area": property_area
        }
        
        # 1. Get Predictions (list of dicts)
        results = predictor.predict(input_data)
        
        # 2. Get Model Stats (Accuracy/AUC)
        stats_df = predictor.get_model_comparison()
        
        # 3. Determine "Best Code" Winner (Assuming linear often good, but we pick highest probability for display or best AUC)
        # Strategy: Pick RBF as default champion if we don't have dynamic selection logic, 
        # or verify which had best training metric.
        best_model_name = "RBF SVM"
        if stats_df is not None:
             # Pick model with highest ROC_AUC
             best_model_row = stats_df.loc[stats_df['ROC_AUC'].idxmax()]
             best_model_name = best_model_row['Model']
        
        # Get result for the best model
        main_result = next(r for r in results if r['Model'] == best_model_name)
        
        # -----------------------------------------------------------------
        # 7️⃣ display Results
        # -----------------------------------------------------------------
        
        # A. Main Verdict
        st.markdown("### 📊 Decision Outcome")
        
        outcome_color = "green" if main_result['Approved'] else "red"
        outcome_icon = "✅" if main_result['Approved'] else "🚫"
        outcome_text = "APPROVED" if main_result['Approved'] else "REJECTED"
        
        st.markdown(
            f"""
            <div style="background-color: {'#d1fae5' if main_result['Approved'] else '#fee2e2'}; padding: 20px; border-radius: 10px; text-align: center; border: 2px solid {outcome_color};">
                <h1 style="color: {outcome_color}; margin: 0;">{outcome_icon} {outcome_text}</h1>
                <p style="margin-top: 10px; font-size: 1.2rem; color: #333;">
                    Based on <strong>{best_model_name}</strong> assessment.
                </p>
                <div style="margin-top: 15px;">
                    <span style="font-weight: bold;">Confidence Score:</span> {main_result['Probability']:.1%}
                </div>
            </div>
            """, unsafe_allow_html=True
        )
        
        # B. Explainability Section
        st.markdown("### 🧠 AI Explanation")
        why_text = []
        if credit_history == "No": 
            why_text.append("🔴 **Credit History Warning**: Lack of credit history significantly penalized the score.")
        else:
            why_text.append("🟢 **Credit History**: Good credit history provided a strong base for approval.")
            
        income_to_loan_ratio = (applicant_income + coapplicant_income) / (loan_amount * 1000 / 12) # monthly approximation
        # Simple heuristic for explanation text
        if income_to_loan_ratio < 1.5:
            why_text.append("🟠 **Financial Strain**: Income may be tight relative to loan size.")
        else:
            why_text.append("🟢 **Income Sufficiency**: Verified income effectively covers estimated installments.")
            
        if property_area == "Semiurban":
             why_text.append("🟢 **Property Value**: Semiurban properties historically show slightly better repayment stability.")

        for line in why_text:
            st.info(line)

        # C. Academic Model Comparison
        st.markdown("### 🔬 Model Performance Comparison (Validation Phase)")
        
        # Merge inference results with training stats
        display_rows = []
        for res in results:
            model_name = res['Model']
            prob = res['Probability']
            
            # Find stats
            train_acc = 0.0
            train_auc = 0.0
            if stats_df is not None and not stats_df.empty:
                row = stats_df[stats_df['Model'] == model_name]
                if not row.empty:
                    train_acc = row.iloc[0]['Accuracy']
                    train_auc = row.iloc[0]['ROC_AUC']
            
            display_rows.append({
                "Algorithm": model_name,
                "Kernel": model_name.split()[0],
                "Training Accuracy": f"{train_acc:.1%}",
                "ROC-AUC Score": f"{train_auc:.3f}",
                "Approval Probability": f"{prob:.1%}"
            })
            
        comp_df = pd.DataFrame(display_rows)
        st.table(comp_df)
        
        # D. Logs Console
        with st.expander("🛠️ Developer Logs (Feature Vector)"):
            st.write("Raw Processed Input Vector (Before Scaling):")
            st.json(input_data)
            st.write("Note: This data is transformed via LabelEncoder and StandardScaler before inference.")
