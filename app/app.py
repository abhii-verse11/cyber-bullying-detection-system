"""Streamlit front-end for the Cyber Bullying Detection System."""
from pathlib import Path
import sys
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from predict import predict_comment, load_model

st.set_page_config(page_title="Cyber Bullying Detection", page_icon="🛡️", layout="centered")
st.title("🛡️ Cyber Bullying Detection System")
st.caption("NLP + TF-IDF + Machine Learning")
st.write(
    "Enter a social-media comment to check whether the model identifies potentially "
    "toxic language. This is an educational text-classification prototype."
)

@st.cache_resource
def get_model():
    return load_model()

try:
    model = get_model()
except FileNotFoundError:
    st.error("Trained model not found. Train the model locally and include the model artifact, or configure training during deployment.")
    st.code("python src/train.py")
    st.stop()

comment = st.text_area("Enter a comment", height=130, placeholder="Type or paste a comment...")
if st.button("Analyze comment", type="primary", use_container_width=True):
    if not comment.strip():
        st.warning("Please enter a comment first.")
    else:
        try:
            result = predict_comment(comment, model)
            if result["label"] == 1:
                st.error(f"Prediction: {result['category']}")
            else:
                st.success(f"Prediction: {result['category']}")
            st.metric("Toxicity score", f"{result['score']:.1%}")
            st.caption(result["score_note"])
            st.info("A model prediction is not a definitive judgement. Context, sarcasm, dialect and quoting can affect results.")
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")

with st.expander("About this project"):
    st.markdown("""
    - **Preprocessing:** lowercasing, URL/mention cleanup and text normalization.
    - **Features:** TF-IDF unigrams and bigrams.
    - **Models:** Logistic Regression, Multinomial Naive Bayes and Linear SVM.
    - **Evaluation:** accuracy, precision, recall, F1-score and confusion matrix.
    """)
st.divider()
st.caption("For educational use only. Do not use this prototype as the sole basis for moderation or disciplinary decisions.")
