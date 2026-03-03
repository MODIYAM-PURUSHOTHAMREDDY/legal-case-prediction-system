import streamlit as st
import joblib
import re

# Load trained model and vectorizer
model = joblib.load("legal_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

# Page configuration
st.set_page_config(
    page_title="Legal Case Outcome Predictor",
    page_icon="⚖️",
    layout="centered"
)

# Custom CSS Styling
st.markdown("""
<style>
body {
    background: linear-gradient(135deg, #1f1f2e, #2c3e50);
}
.main {
    background-color: rgba(255,255,255,0.05);
    padding: 20px;
    border-radius: 15px;
}
h1 {
    text-align: center;
}
.result-box {
    padding: 20px;
    border-radius: 10px;
    margin-top: 15px;
}
</style>
""", unsafe_allow_html=True)

st.title("⚖️ Legal Case Outcome Prediction System")

st.markdown("### 🏛 AI Powered Legal Analytics Dashboard")

st.write("Enter legal case judgment text below:")

# Input area
case_text = st.text_area("📄 Paste Legal Judgment Text", height=200)

# Prediction button
if st.button("🔍 Predict Case Outcome"):

    if case_text.strip() == "":
        st.warning("⚠ Please enter legal case text!")
    else:

        text_vector = vectorizer.transform([case_text])
        prediction = model.predict(text_vector)[0]
        probability = model.predict_proba(text_vector).max() * 100

        st.markdown("## 📊 Prediction Result")

        if prediction == "WIN":
            st.markdown(f"""
            <div class="result-box" style="background-color:#14532d;">
                <h3 style="color:white;">✅ Predicted Outcome: {prediction}</h3>
                <p style="color:white;">Confidence: {probability:.2f}%</p>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="result-box" style="background-color:#7f1d1d;">
                <h3 style="color:white;">❌ Predicted Outcome: {prediction}</h3>
                <p style="color:white;">Confidence: {probability:.2f}%</p>
            </div>
            """, unsafe_allow_html=True)

        # Keyword extraction
        keywords = ["guilty", "acquitted", "judgment", "appeal", "plaintiff", "defendant"]

        found_words = []
        for word in keywords:
            if re.search(word, case_text.lower()):
                found_words.append(word)

        st.markdown("## 🧠 Extracted Legal Keywords")

        if found_words:
            for w in found_words:
                st.write(f"• **{w}**")
        else:
            st.write("No major legal keywords detected")

st.markdown("---")
st.markdown("© 2026 Legal AI System | Developed by You ⚖️")