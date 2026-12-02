"""Load the trained pipeline and classify one comment."""
from pathlib import Path
import joblib

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "cyberbullying_pipeline.joblib"

def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Model not found. Run `python src/train.py` first.")
    return joblib.load(MODEL_PATH)

def predict_comment(text: str, model=None) -> dict:
    if not text or not text.strip():
        raise ValueError("Please enter a non-empty comment.")
    model = model or load_model()
    label = int(model.predict([text])[0])
    classifier = model.named_steps["classifier"]
    if hasattr(classifier, "predict_proba"):
        probs = model.predict_proba([text])[0]
        classes = list(classifier.classes_)
        score = float(probs[classes.index(1)])
        confidence_note = "Model-estimated probability (not necessarily calibrated)"
    else:
        decision = float(classifier.decision_function(model.named_steps["tfidf"].transform([text]))[0])
        # A bounded score for display only; it is not a calibrated probability.
        import math
        score = 1.0 / (1.0 + math.exp(-max(min(decision, 20), -20)))
        confidence_note = "Transformed SVM decision score (not a probability)"
    return {
        "label": label,
        "category": "Potentially toxic" if label == 1 else "Non-toxic",
        "score": score,
        "score_note": confidence_note,
    }
