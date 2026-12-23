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


def load_splits():
    df = pd.read_csv(DATA_DIR / "bayan_feedback_clean.csv")

    train_ids, rest_ids = next(
        GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=SEED)
        .split(df, groups=df["citizen_id"])
    )
    train = df.iloc[train_ids]
    rest = df.iloc[rest_ids]

    val_ids, test_ids = next(
        GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=SEED)
        .split(rest, groups=rest["citizen_id"])
    )
    return train, rest.iloc[val_ids], rest.iloc[test_ids]
