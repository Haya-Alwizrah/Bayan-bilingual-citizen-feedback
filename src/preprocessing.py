"""Bayan preprocessing v2.0.0. Shared by training, retrieval and inference."""
import re
import unicodedata
from pathlib import Path

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

PREPROCESS_VERSION = "2.0.0"
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
SEED = 42

PHONE_PATTERN = r"(?<!\d)(?:0[ -]?5|(?:\+?966|00966)[ -]?5)(?:[ -]?\d){8}(?!\d)"
ID_PATTERN = r"(?<!\d)[12](?:[ -]?\d){9}(?!\d)"
EMAIL_PATTERN = r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"
PII_PATTERNS = [(EMAIL_PATTERN, "<EMAIL>"), (PHONE_PATTERN, "<PHONE>"),
                (ID_PATTERN, "<NATIONAL_ID>")]
MARKER_PATTERN = r"<(?:PHONE|NATIONAL_ID|EMAIL)>"


def normalize_base(text):
    text = unicodedata.normalize("NFKC", str(text))
    text = text.translate(str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789"))
    text = re.sub(r"https?://\S+|www\.\S+", " ", text, flags=re.I)
    text = re.sub(r"[\U0001F1E6-\U0001F1FF\U0001F300-\U0001FAFF\u2600-\u27BF\ufe0f\u20e3]", " ", text)
    text = re.sub(r"[\u200b-\u200f\u202a-\u202e\u2066-\u2069\ufeff]", "", text)
    return re.sub(r"\s+", " ", text).strip()


def pii(text):
    for pattern, marker in PII_PATTERNS:
        text = re.sub(pattern, marker, text)
    return text


def normalize_arabic(text):
    text = re.sub(r"[أإآٱ]", "ا", text)
    text = re.sub(r"ى", "ي", text)
    return re.sub(r"[\u064b-\u065f\u0670ـ]", "", text)


def preprocess(text):
    return normalize_arabic(pii(normalize_base(text)))


def clean_feedback():
    df = pd.read_csv(DATA_DIR / "bayan_feedback.csv")
    df = df.dropna(subset=["feedback_id", "citizen_id", "text", "topic", "sentiment"]).copy()
    df["text"] = df["text"].map(preprocess)
    df = df[df["text"].str.strip().ne("")]
    df["key"] = df["text"].str.casefold()
    df = df.drop_duplicates("key", keep=False).drop(columns="key").reset_index(drop=True)
    assert df["feedback_id"].is_unique
    df.to_csv(DATA_DIR / "bayan_feedback_clean.csv", index=False, encoding="utf-8-sig")
    return df


def create_split(df):
    # Keep the same random seed and citizen groups for both classifiers.
    train_ids, rest_ids = next(GroupShuffleSplit(
        n_splits=1, test_size=0.30, random_state=SEED
    ).split(df, groups=df["citizen_id"]))
    rest = df.iloc[rest_ids]
    val_ids, test_ids = next(GroupShuffleSplit(
        n_splits=1, test_size=0.50, random_state=SEED
    ).split(rest, groups=rest["citizen_id"]))

    data = pd.concat([
        df.iloc[train_ids].assign(split="train"),
        rest.iloc[val_ids].assign(split="validation"),
        rest.iloc[test_ids].assign(split="test")
    ]).sort_index()
    assert data.groupby("citizen_id")["split"].nunique().max() == 1
    return data

def load_splits():
    data = pd.read_csv(DATA_DIR / "bayan_feedback_clean.csv")
    data = create_split(data)
    return tuple(data[data.split == name].copy() for name in ["train", "validation", "test"])


def pii_test():
    """Evaluate the provided gold PII fixture, one annotated span per row."""
    cases = pd.read_csv(DATA_DIR / "pii_test_set.csv", dtype=str)
    cases["masked"] = cases["text"].map(preprocess)
    cases["passed"] = [
        f"<{kind}>" in masked and preprocess(value) == f"<{kind}>"
        and normalize_arabic(normalize_base(value)).casefold() not in masked.casefold()
        for kind, value, masked in zip(cases.pii_type, cases.expected_value, cases.masked)
    ]
    return cases
