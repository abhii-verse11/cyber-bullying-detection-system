"""Dataset loading and validation."""
from pathlib import Path
import pandas as pd

TEXT_COLUMN = "comment_text"
LABEL_COLUMN = "label"

def load_dataset(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}. See DATASET_GUIDE.md to download and prepare it."
        )
    df = pd.read_csv(path)
    missing = {TEXT_COLUMN, LABEL_COLUMN} - set(df.columns)
    if missing:
        raise ValueError(
            f"Missing columns: {', '.join(sorted(missing))}. "
            f"Required columns are '{TEXT_COLUMN}' and '{LABEL_COLUMN}'."
        )
    df = df[[TEXT_COLUMN, LABEL_COLUMN]].dropna().copy()
    df[TEXT_COLUMN] = df[TEXT_COLUMN].astype(str)
    df[LABEL_COLUMN] = pd.to_numeric(df[LABEL_COLUMN], errors="coerce")
    df = df.dropna(subset=[LABEL_COLUMN])
    df[LABEL_COLUMN] = df[LABEL_COLUMN].astype(int)
    if not set(df[LABEL_COLUMN].unique()).issubset({0, 1}):
        raise ValueError("Labels must be binary: 0 = non-toxic, 1 = toxic.")
    if set(df[LABEL_COLUMN].unique()) != {0, 1}:
        raise ValueError("Dataset must contain both label classes (0 and 1).")
    if df[LABEL_COLUMN].value_counts().min() < 2:
        raise ValueError("At least two examples per class are required.")
    return df
