"""Train and compare Logistic Regression, Naive Bayes and Linear SVM."""
from pathlib import Path
import argparse
import json
import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, ConfusionMatrixDisplay
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from data_utils import load_dataset
from preprocessing import clean_text

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
RESULTS = ROOT / "results"

def make_pipeline(name: str):
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1500, class_weight="balanced"),
        "Naive Bayes": MultinomialNB(),
        "Linear SVM": LinearSVC(class_weight="balanced", random_state=42),
    }
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            preprocessor=clean_text, ngram_range=(1, 2),
            min_df=2, max_features=50000, sublinear_tf=True
        )),
        ("classifier", models[name]),
    ])

def train(data_path: Path):
    df = load_dataset(data_path)
    x_train, x_test, y_train, y_test = train_test_split(
        df["comment_text"], df["label"], test_size=0.2,
        random_state=42, stratify=df["label"]
    )
    MODELS.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    rows, reports = [], {}
    best_name, best_f1, best_pipeline = None, -1, None

    for name in ["Logistic Regression", "Naive Bayes", "Linear SVM"]:
        pipe = make_pipeline(name)
        pipe.fit(x_train, y_train)
        pred = pipe.predict(x_test)
        metrics = {
            "accuracy": float(accuracy_score(y_test, pred)),
            "precision": float(precision_score(y_test, pred, zero_division=0)),
            "recall": float(recall_score(y_test, pred, zero_division=0)),
            "f1_score": float(f1_score(y_test, pred, zero_division=0)),
        }
        rows.append({"model": name, **metrics})
        reports[name] = {
            **metrics,
            "confusion_matrix": confusion_matrix(y_test, pred, labels=[0, 1]).tolist(),
            "classification_report": classification_report(
                y_test, pred, labels=[0, 1],
                target_names=["non-toxic", "toxic"], output_dict=True, zero_division=0
            ),
        }
        if metrics["f1_score"] > best_f1:
            best_name, best_f1, best_pipeline = name, metrics["f1_score"], pipe

    comparison = pd.DataFrame(rows).sort_values("f1_score", ascending=False)
    comparison.to_csv(RESULTS / "model_comparison.csv", index=False)
    payload = {
        "dataset": str(data_path),
        "rows": int(len(df)),
        "train_rows": int(len(x_train)),
        "test_rows": int(len(x_test)),
        "positive_label": "toxic",
        "models": reports,
        "best_model": best_name,
        "selection_metric": "toxic-class F1-score",
        "warning": "Metrics are dataset- and split-dependent; evaluate on representative data before real-world use."
    }
    (RESULTS / "evaluation.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    best_pipe_path = MODELS / "cyberbullying_pipeline.joblib"
    joblib.dump(best_pipeline, best_pipe_path)

    # Confusion matrix for selected model
    pred_best = best_pipeline.predict(x_test)
    disp = ConfusionMatrixDisplay.from_predictions(
        y_test, pred_best, display_labels=["Non-toxic", "Toxic"],
        cmap="Blues", values_format="d"
    )
    disp.ax_.set_title(f"Confusion Matrix — {best_name}")
    plt.tight_layout()
    plt.savefig(RESULTS / "confusion_matrix.png", dpi=160)
    plt.close()

    ax = comparison.set_index("model")[["accuracy", "precision", "recall", "f1_score"]].plot(
        kind="bar", figsize=(10, 5), ylim=(0, 1), rot=15
    )
    ax.set_ylabel("Score")
    ax.set_title("Model Performance Comparison")
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(RESULTS / "model_comparison.png", dpi=160)
    plt.close()

    print(comparison.to_string(index=False))
    print(f"\nBest model by toxic-class F1: {best_name}")
    print(f"Saved model: {best_pipe_path}")
    print(f"Saved evaluation: {RESULTS / 'evaluation.json'}")
    return payload

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "dataset.csv")
    args = parser.parse_args()
    train(args.data)
