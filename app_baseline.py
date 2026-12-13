
import streamlit as st
import joblib
import os

st.set_page_config(
    page_title="PhishGuard AI",
    page_icon="🛡️",
    layout="centered"
)

MODEL_PATH = "baseline_url_model.joblib"

st.title("🛡️ PhishGuard AI")
st.subheader("Phishing URL Detection System")

st.write(
    "Enter a URL to check whether it looks legitimate "
    "or potentially suspicious."
)

st.warning(
    "Demo only: This model can make mistakes. "
    "Do not rely on it as your only security protection."
)

url = st.text_input(
    "Enter URL",
    placeholder="https://example.com"
)

if st.button("Analyze URL", type="primary"):
    if not url.strip():
        st.error("Please enter a URL first.")

    elif not os.path.exists(MODEL_PATH):
        st.error(
            f"Model file not found: {MODEL_PATH}. "
            "Make sure it is in the project folder."
        )

    else:
        try:
            model = joblib.load(MODEL_PATH)
            phishing_score = float(
                model.predict_proba([url.strip()])[0][1]
            )

            st.metric(
                "Model phishing score",
                f"{phishing_score * 100:.2f}%"
            )

            if phishing_score >= 0.5:
                st.error("⚠️ Potentially Phishing URL")
                st.write(
                    "The model classifies this URL as suspicious. "
                    "Avoid entering passwords or payment details "
                    "until you verify it."
                )
            else:
                st.success("✅ Classified as Likely Legitimate")
                st.write(
                    "The model considers this URL less suspicious. "
                    "This does not guarantee that it is safe."
                )

        except Exception as e:
            st.error(f"Analysis failed: {e}")
