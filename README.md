# Cyber Bullying Detection System

**Python | Machine Learning | NLP | TF-IDF | Streamlit**

A resume-aligned machine-learning project that analyzes social-media text and classifies comments as **potentially toxic** or **non-toxic**. It applies NLP text normalization, TF-IDF feature extraction, and compares three traditional machine-learning classifiers. A Streamlit interface allows a user to enter a comment and view the prediction.

> **Scope note:** Toxic-comment classification is not the same as fully understanding cyberbullying. Real cyberbullying detection may require conversation history, repeated targeting, user reports and contextual signals. This project classifies individual text comments and should be described accurately in interviews.

## Features

- Text normalization: lowercase, HTML entity handling, URL and mention cleanup, punctuation cleanup, repeated-character normalization.
- Preserves negation words such as `not`.
- TF-IDF with unigrams and bigrams.
- Compares Logistic Regression, Multinomial Naive Bayes and Linear SVM.
- Selects the best model using toxic-class F1-score on a stratified hold-out split.
- Reports accuracy, precision, recall, F1-score, classification report and confusion matrix.
- Generates model comparison charts.
- Streamlit web interface for comment prediction.
- Tests for preprocessing.

## Project structure

```text
Cyber-Bullying-Detection-System/
├── app/app.py
├── data/README.md
├── models/                 # generated after training
├── results/                # generated after training
├── src/
│   ├── data_utils.py
│   ├── predict.py
│   ├── preprocessing.py
│   └── train.py
├── tests/test_preprocessing.py
├── .streamlit/config.toml
├── DATASET_GUIDE.md
├── Procfile
├── README.md
├── requirements.txt
└── runtime.txt
```

## Setup

Python 3.10 or 3.11 is recommended.

```bash
git clone https://github.com/YOUR-USERNAME/Cyber-Bullying-Detection-System.git
cd Cyber-Bullying-Detection-System
python -m venv .venv
```

Activate the environment:

**Windows**
```bash
.venv\Scripts\activate
```

**macOS/Linux**
```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Dataset

The repository includes `data/sample_dataset.csv`, a small hand-written demonstration dataset so you can run the app immediately. It is **not** suitable for reporting meaningful model performance. For a stronger portfolio result, download the Jigsaw dataset and prepare `data/dataset.csv` by following [DATASET_GUIDE.md](DATASET_GUIDE.md).

The training CSV must be named `data/dataset.csv` and contain:

| Column | Meaning |
|---|---|
| `comment_text` | Comment text |
| `label` | `0` non-toxic, `1` toxic |

A small sample dataset is deliberately not used to report project performance. Do not invent or publish performance numbers before training on your chosen dataset.

## Train the models

For a quick demonstration using the bundled sample data:

```bash
python src/train.py --data data/sample_dataset.csv
```

For training on the prepared Jigsaw dataset:

```bash
python src/train.py --data data/dataset.csv
```

The script creates (the repository includes a pre-trained model generated from the small demonstration dataset, solely so the Streamlit app can start immediately):
- `models/cyberbullying_pipeline.joblib`
- `results/evaluation.json`
- `results/model_comparison.csv`
- `results/confusion_matrix.png`
- `results/model_comparison.png`

Generated model and result files can be committed if you want the hosted app to load the trained pipeline. Make sure the dataset licence and repository size allow the files you publish. Do not upload the raw Kaggle dataset unless its terms explicitly permit redistribution.

## Run the web application locally

A demo model is included. For meaningful experiments, retrain it on your prepared dataset first. Then run:

```bash
streamlit run app/app.py
```

Open the local URL printed by Streamlit, enter a comment and select **Analyze comment**.

## Run tests

```bash
pytest -q
```

## Deploy online with Streamlit Community Cloud

1. Download and prepare the Jigsaw dataset, then train the model locally using the instructions above. The pre-included model is only a demo model trained on the small sample dataset.
2. Push this repository to GitHub.
3. Ensure the newly trained `models/cyberbullying_pipeline.joblib` is included in the GitHub repository (the model file is generated and may be large; check GitHub file-size limits).
4. Open https://share.streamlit.io/ and sign in with GitHub.
5. Select **Create app**, choose this repository and branch, and set the main file path to `app/app.py`.
6. Deploy. Streamlit Cloud installs packages from `requirements.txt`.

If the trained model artifact is too large for GitHub, use an appropriate model-artifact hosting option and update `src/predict.py` to retrieve it securely. Do not commit credentials or API tokens.

## Evaluation and interpretation

The model comparison uses:
- **Accuracy:** overall fraction of correct predictions.
- **Precision (toxic class):** among comments predicted toxic, the fraction that are toxic.
- **Recall (toxic class):** among toxic comments, the fraction detected.
- **F1-score (toxic class):** harmonic mean of toxic precision and recall.

For moderation-like applications, false negatives and false positives both matter. Choose thresholds based on the intended use and representative validation data, not accuracy alone. Linear SVM's displayed score is a transformed decision score, not a calibrated probability; Logistic Regression's output is a model-estimated probability and may also need calibration.

## Limitations and responsible use

- Individual comments may be misclassified due to sarcasm, dialect, slang, context, quotations or reclaimed language.
- Training data can contain demographic and language biases.
- A toxic-language label does not prove that cyberbullying occurred.
- Do not automatically punish, report or restrict people based only on this model.
- Avoid entering personal, private or sensitive information into a public demo.
- This is an educational prototype, not a production safety or moderation system.

## Resume description

**Cyber Bullying Detection System | Python, Machine Learning, NLP**
- Developed a machine-learning-based system to classify potentially harmful social-media comments.
- Applied NLP text preprocessing and TF-IDF feature extraction to convert text into numerical features.
- Compared Logistic Regression, Naive Bayes and Linear SVM using classification metrics.
- Built a Streamlit interface for interactive comment classification.

Only retain claims that match the work you have actually run and can explain.

## Future enhancements

- Context-aware transformer models.
- Conversation-level signals for repeated targeting.
- Bias and subgroup evaluation.
- Cross-validation and hyperparameter tuning.
- Human review workflow and feedback collection.

## License

Add a licence appropriate for your code. The licence for this repository does not change the terms of any third-party dataset used.
