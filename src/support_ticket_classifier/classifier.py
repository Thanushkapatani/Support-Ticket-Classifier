"""Ticket data validation, training, and evaluation."""

import html
import re
from pathlib import Path

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.pipeline import Pipeline

_TAG = re.compile(r"<[^<>]+>")
_URL = re.compile(r"https?://\S+|\bwww\.\S+", re.IGNORECASE)
_SPACE = re.compile(r"\s+")
_TOKEN = re.compile(r"(?u)\b\w+\b")


def clean_text(text: str) -> str:
    """Normalize ticket text and remove HTML tags and URLs."""
    return strip_markup_and_urls(text).lower()


def strip_markup_and_urls(text: str) -> str:
    """Remove markup and URLs while preserving capitalization and punctuation."""
    text = _TAG.sub(" ", html.unescape(text))
    text = _URL.sub(" ", text)
    return _SPACE.sub(" ", text).strip()


def load_tickets(path: Path) -> pd.DataFrame:
    """Read a CSV with nonempty text and category fields."""
    tickets = pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    if not tickets.empty and not isinstance(tickets.index, pd.RangeIndex):
        raise ValueError("CSV records must match the header. Quote text containing commas.")
    missing = {"text", "category"} - set(tickets.columns)
    if missing:
        raise ValueError(f"Missing CSV columns: {', '.join(sorted(missing))}")
    if tickets.empty:
        raise ValueError("The CSV must contain at least one ticket.")

    tickets = tickets[["text", "category"]].copy()
    tickets["category"] = tickets["category"].str.strip()
    valid_text = tickets["text"].map(lambda text: bool(_TOKEN.search(clean_text(text))))
    invalid_rows = (~valid_text | tickets["category"].eq("")).to_numpy().nonzero()[0]
    if len(invalid_rows):
        records = ", ".join(str(index + 1) for index in invalid_rows[:5])
        raise ValueError(f"Ticket records require text with words and a category: {records}")
    return tickets


def explore(tickets: pd.DataFrame) -> dict:
    """Count examples by category and summarize cleaned ticket lengths."""
    lengths = tickets["text"].map(lambda text: len(_TOKEN.findall(clean_text(text))))
    return {
        "tickets": len(tickets),
        "categories": tickets["category"].value_counts().sort_index().to_dict(),
        "words_per_ticket": {
            "min": int(lengths.min()),
            "median": float(lengths.median()),
            "max": int(lengths.max()),
        },
    }


def text_pipeline(estimator, preprocessor=clean_text) -> Pipeline:
    """Fit the text vocabulary together with the estimator to keep splits isolated."""
    return Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                preprocessor=preprocessor, token_pattern=_TOKEN.pattern, ngram_range=(1, 2)
            ),
        ),
        ("classifier", estimator),
    ])


def train_and_evaluate(tickets: pd.DataFrame, seed: int = 42) -> tuple[Pipeline, dict]:
    """Evaluate on a stratified holdout, then refit using all labeled tickets."""
    # Local imports keep the shared cleaning functions usable by the workbook pipeline.
    from .optimization import grouped_folds
    from .quality import compare_templates
    from .workbook import normalize_template

    templates = tickets[["text", "category"]].assign(text=tickets["text"].map(normalize_template))
    templates = templates.loc[templates["text"].ne("")].drop_duplicates()
    if templates["text"].duplicated().any():
        raise ValueError("A normalized CSV ticket has conflicting category labels.")
    templates = templates.sort_values("text").reset_index(drop=True)
    roots, _ = compare_templates(templates["text"].tolist())
    groups = templates["text"].map(roots).to_numpy()
    labels = templates["category"].to_numpy()
    train_indices, test_indices = grouped_folds(labels, groups, maximum_folds=4, seed=seed)[0]
    training = templates.iloc[train_indices]
    holdout = templates.iloc[test_indices]
    model = text_pipeline(
        LogisticRegression(class_weight="balanced", max_iter=1000),
        preprocessor=normalize_template,
    )
    model.fit(training["text"], training["category"])
    predicted = model.predict(holdout["text"])
    labels = sorted(templates['category'].unique())
    precision, recall, f1, support = precision_recall_fscore_support(
        holdout["category"], predicted, labels=labels, zero_division=0
    )
    baseline = DummyClassifier(strategy="most_frequent").fit(
        training["text"], training["category"]
    )
    report = {
        "protocol": "Grouped holdout on distinct normalized CSV templates",
        "source_rows": len(tickets),
        "training_tickets": len(training),
        "holdout_tickets": len(holdout),
        "accuracy": accuracy_score(holdout["category"], predicted),
        "macro_f1": float(f1.mean()),
        "baseline_accuracy": accuracy_score(
            holdout["category"], baseline.predict(holdout["text"])
        ),
        "per_category": {
            label: {
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1": float(f1[index]),
                "support": int(support[index]),
            }
            for index, label in enumerate(labels)
        },
    }
    model.fit(templates["text"], templates["category"])
    return model, report


def predict(model: Pipeline, text: str) -> str:
    """Predict a category for a ticket that contains at least one word."""
    if not _TOKEN.search(clean_text(text)):
        raise ValueError("Enter ticket text containing at least one word.")
    return str(model.predict([text])[0])
