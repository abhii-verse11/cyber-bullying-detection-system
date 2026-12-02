# Dataset download and preparation

## Recommended source

Use the **Jigsaw Toxic Comment Classification Challenge** dataset from Kaggle:
https://www.kaggle.com/c/jigsaw-toxic-comment-classification-challenge/data

You need the `train.csv` file. Download it only after signing in and accepting the dataset/competition rules. Review the current Kaggle terms and the dataset's licence/usage conditions before using or redistributing it.

## Convert to this project's binary format

The original training file contains a `comment_text` field and several toxicity category columns, such as `toxic`, `severe_toxic`, `obscene`, `threat`, `insult`, and `identity_hate`.

For a simple binary target, this project guide defines `label = 1` when the original `toxic` column is 1; otherwise `label = 0`. This is a modelling choice, not a claim that the other category columns are equivalent to the toxic label.

From the repository root, after downloading `train.csv` into `data/raw/`, run:

```bash
python -c "import pandas as pd; d=pd.read_csv('data/raw/train.csv'); d[['comment_text','toxic']].rename(columns={'toxic':'label'}).to_csv('data/dataset.csv', index=False)"
```

Create the folder `data/raw/` first. The generated `data/dataset.csv` is the file used by the training script.

## Train and evaluate

```bash
python src/train.py
```

The script uses a stratified hold-out split and puts TF-IDF inside each scikit-learn Pipeline, so the vocabulary/IDF are fitted on training data only. It compares Logistic Regression, Multinomial Naive Bayes and Linear SVM and selects the pipeline with the highest toxic-class F1-score on the validation split.

For more rigorous evaluation, use cross-validation, tune the decision threshold on validation data, and retain a separate untouched test set for final reporting.
