import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# Load the model
model = joblib.load('combined_random_forest_model.pkl')

# App title
st.title("Heart Disease & Stroke Risk Predictor (Sensitive Mode)")
st.write("Now more sensitive: Flags risk if probability > 30% for any class.")
st.markdown("""
Outcomes:  
- **0**: No risk (neither)  
- **1**: Heart disease only  
- **2**: Stroke only  
- **3**: Both heart disease and stroke
""")

# Inputs
age = st.number_input("Age", min_value=0, max_value=120, value=50)
gender = st.selectbox("Gender", options=["Male", "Female"])
hypertension = st.selectbox("Hypertension", options=["No", "Yes"])
avg_glucose_level = st.number_input("Average Glucose Level (mg/dL)", min_value=0.0, max_value=300.0, value=100.0)
bmi = st.number_input("BMI", min_value=0.0, max_value=100.0, value=25.0)
smoking_status = st.selectbox("Smoking Status", options=["never smoked", "formerly smoked", "smokes", "Unknown"])

# Predict button
if st.button("Predict Risk"):
    # Input data (no heart_disease column)
    input_data = pd.DataFrame({
        'age': [age],
        'gender': [gender],
        'hypertension': [1 if hypertension == "Yes" else 0],
        'avg_glucose_level': [avg_glucose_level],
        'bmi': [bmi],
        'smoking_status': [smoking_status],
    })

    # Encode (match training)
    gender_map = {'Male': 1, 'Female': 0}
    smoking_map = {'never smoked': 0, 'formerly smoked': 1, 'smokes': 2, 'Unknown': 3}
    input_data['gender'] = input_data['gender'].map(gender_map)
    input_data['smoking_status'] = input_data['smoking_status'].map(smoking_map)

    # Get probabilities (not hard prediction)
    probabilities = model.predict_proba(input_data)[0]

    # Custom sensitive thresholds
    RISK_THRESHOLD = 0.30  # 30% — change to 0.20 or 0.40 if you want more/less sensitive

    heart_prob = probabilities[1] + probabilities[3]   # heart only + both
    stroke_prob = probabilities[2] + probabilities[3]  # stroke only + both

    if heart_prob > RISK_THRESHOLD and stroke_prob > RISK_THRESHOLD:
        prediction = 3
        result = "Heart disease and stroke (both) — **HIGH RISK**"
        color = "warning"
    elif heart_prob > RISK_THRESHOLD:
        prediction = 1
        result = "Heart disease only — **ELEVATED RISK**"
        color = "warning"
    elif stroke_prob > RISK_THRESHOLD:
        prediction = 2
        result = "Stroke only — **ELEVATED RISK**"
        color = "warning"
    else:
        prediction = 0
        result = "No risk (neither) — **LOW RISK**"
        color = "success"

    # Show result
    st.markdown("---")
    if color == "success":
        st.success(f"**{result}**")
        st.balloons()
    else:
        st.warning(f"**{result}**")
        st.warning("Recommendation: See a doctor for screening/tests.")

    # Probabilities table
    st.subheader("Raw Probabilities")
    labels = ["No risk", "Heart only", "Stroke only", "Both"]
    probs_df = pd.DataFrame({
        "Outcome": labels,
        "Probability": [f"{p:.1%}" for p in probabilities]
    })
    st.table(probs_df)

    # Feature importance
    st.subheader("Top Risk Factors")
    try:
        importances = pd.DataFrame({
            'Feature': input_data.columns,
            'Importance': model.feature_importances_
        }).sort_values('Importance', ascending=False).head(6)

        fig, ax = plt.subplots(figsize=(8, 4))
        sns.barplot(x='Importance', y='Feature', data=importances, palette='viridis', ax=ax)
        ax.set_title("Most Important Features")
        st.pyplot(fig)
    except:
        st.info("Feature importance not available.")

# Footer
st.markdown("---")
st.caption("Educational project • Random Forest model • Not medical advice • Made more sensitive for demo purposes.")