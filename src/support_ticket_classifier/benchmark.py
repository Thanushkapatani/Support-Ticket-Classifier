"""Compare category classifiers on cross-validated predictions for unique templates."""

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from .classifier import text_pipeline
from .workbook import CATEGORY, category_templates, normalize_template


def classification_scores(labels, predicted, classes) -> dict:
    precision, recall, f1, support = precision_recall_fscore_support(
        labels, predicted, labels=classes, zero_division=0
    )
    return {
        "accuracy": accuracy_score(labels, predicted),
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "macro_f1": float(f1.mean()),
        "per_category": {
            name: {"precision": float(p), "recall": float(r), "f1": float(f), "support": int(n)}
            for name, p, r, f, n in zip(classes, precision, recall, f1, support)
        },
        "confusion_matrix": confusion_matrix(labels, predicted, labels=classes).tolist(),
    }


def benchmark_categories(tickets: pd.DataFrame, seed: int = 42) -> tuple[Pipeline, dict]:
    """Score on shared stratified folds, then refit the best learned model."""
    templates = category_templates(tickets)
    labels = templates[CATEGORY]
    counts = labels.value_counts().sort_index()
    if len(counts) < 2 or counts.min() < 2:
        raise ValueError("Need at least two categories and two distinct templates per category.")
    folds = min(5, int(counts.min()))
    text = templates["template"]
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    splits = list(splitter.split(text, labels))
    estimators = {
        "Logistic Regression": LogisticRegression(class_weight="balanced", max_iter=1000),
        "Complement Naive Bayes": ComplementNB(),
        "Linear SVM": LinearSVC(class_weight="balanced", random_state=seed),
    }
    candidates = {
        name: text_pipeline(estimator, preprocessor=normalize_template)
        for name, estimator in estimators.items()
    }
    models = {"Most Frequent": DummyClassifier(strategy="most_frequent"), **candidates}
    classes = counts.index.tolist()
    results = {}
    for name, model in models.items():
        predictions = cross_val_predict(model, text, labels, cv=splits)
        results[name] = classification_scores(labels, predictions, classes)

    # Prefer higher macro F1, then accuracy. Ties preserve the candidate order above.
    best = max(candidates, key=lambda name: (results[name]["macro_f1"], results[name]["accuracy"]))
    fitted = candidates[best].fit(text, labels)
    return fitted, {
        "protocol": "Stratified cross-validation on distinct normalized ticket body templates",
        "raw_workbook_rows": len(tickets),
        "evaluated_templates": len(templates),
        "folds": folds,
        "fold_sizes": [len(test) for _, test in splits],
        "seed": seed,
        "categories": classes,
        "templates_per_category": counts.to_dict(),
        "selected_model": best,
        "models": results,
    }
