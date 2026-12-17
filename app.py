
import streamlit as st
import joblib
import re
import os

st.set_page_config(
    page_title="PhishGuard AI",
    page_icon="🛡️",
    layout="wide"
)

st.title("🛡️ PhishGuard AI")
st.subheader("Intelligent Phishing Message Detection System")

st.write("Detect potentially dangerous messages using Machine Learning.")

# Load trained model
if not os.path.exists("phishing_model.pkl"):
    st.error("Model file not found. Please run train_model.py first.")
    st.stop()

model = joblib.load("phishing_model.pkl")

st.divider()

st.header("Message Analysis")

message = st.text_area(
    "Enter your message below:",
    placeholder="Paste your SMS or email here...",
    height=150
)

if st.button("Analyse Message", type="primary"):

    if not message.strip():
        st.warning("Please enter a message.")

    else:
        prediction = model.predict([message])[0]
        probabilities = model.predict_proba([message])[0]
        confidence = max(probabilities) * 100

        st.subheader("Detection Result")

        if prediction == "PHISHING":
            st.error("⚠️ Potential Phishing Message Detected!")
        else:
            st.success("✅ Classified as Legitimate")

        st.metric("Model Confidence", f"{confidence:.2f}%")

        keywords = [
            "urgent", "click", "verify", "password",
            "otp", "prize", "free", "claim",
            "bank", "reward", "blocked"
        ]

        found = [
            word for word in keywords
            if re.search(r"\b" + re.escape(word) + r"\b",
                         message, re.IGNORECASE)
        ]

        st.subheader("Suspicious Keyword Analysis")

        if found:
            st.warning("Keywords found: " + ", ".join(found))
        else:
            st.info("No listed suspicious keywords found.")

        st.subheader("Safety Recommendation")
        st.write(
            "Never share OTPs, passwords or banking details "
            "through unknown links. Always verify the sender."
        )

st.divider()
st.caption("PhishGuard AI | Machine Learning Security Project")


