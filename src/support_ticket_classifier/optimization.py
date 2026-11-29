"""Tune text models using nested validation with disjoint template groups."""

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from .benchmark import classification_scores
from .classifier import text_pipeline
from .workbook import CATEGORY, normalize_template

PREVIOUS = "Previous Linear SVM"
DUMMY = "Most Frequent"
FAMILY_SELECTION = "Inner-selected family"
_FEATURE_GRIDS = [
    {"tfidf__analyzer": ["word"], "tfidf__ngram_range": [(1, 1), (1, 2)]},
    {"tfidf__analyzer": ["char_wb"], "tfidf__ngram_range": [(2, 4), (3, 5)],
     "tfidf__token_pattern": [None]},
]


def grouped_folds(labels, groups, maximum_folds: int, seed: int) -> list:
    """Choose the largest usable split up to the cap, using label balance alone."""
    classes = set(labels)
    if len(classes) < 2:
        raise ValueError("Grouped validation requires at least two categories.")
    count_per_class = min(len(set(groups[labels == label])) for label in classes)
    for folds in range(min(maximum_folds, count_per_class), 1, -1):
        for offset in range(64):
            splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed + offset)
            splits = list(splitter.split(labels, labels, groups))
            if all(set(labels[train]) == classes == set(labels[test]) for train, test in splits):
                return splits
    raise ValueError("Too few distinct groups per category for stratified grouped validation.")


def _candidates(seed: int) -> dict:
    linear_grid = {
        "classifier__C": [0.1, 1.0, 10.0],
        "classifier__class_weight": [None, "balanced"],
    }
    estimators = {
        "Logistic Regression": (LogisticRegression(max_iter=1000), linear_grid),
        "Multinomial Naive Bayes": (
            MultinomialNB(), {"classifier__alpha": [0.1, 0.5, 1.0],
                              "classifier__fit_prior": [True, False]},
        ),
        "Linear SVM": (LinearSVC(random_state=seed), linear_grid),
    }
    return {
        name: (text_pipeline(estimator, preprocessor=normalize_template),
               [{**features, **parameters} for features in _FEATURE_GRIDS])
        for name, (estimator, parameters) in estimators.items()
    }


def _search(candidates, text, labels, splits) -> dict:
    return {
        name: GridSearchCV(
            pipeline, grid, cv=splits, scoring="f1_macro", error_score="raise"
        ).fit(text, labels)
        for name, (pipeline, grid) in candidates.items()
    }


def _search_summary(search) -> dict:
    return {"parameters": search.best_params_, "mean_inner_macro_f1": search.best_score_}


def optimize_categories(cleaned: pd.DataFrame, seed: int = 42) -> tuple[Pipeline, dict]:
    """Estimate tuning and family selection on untouched outer validation groups."""
    eligible = cleaned.loc[cleaned["category_training_eligible"]].drop_duplicates("template_id")
    eligible = eligible.sort_values("cleaned_body")
    text = eligible["cleaned_body"].to_numpy()
    labels = eligible[CATEGORY].to_numpy()
    groups = eligible["validation_group"].to_numpy()
    template_ids = eligible["template_id"].to_numpy()
    classes = sorted(set(labels))
    outer = grouped_folds(labels, groups, maximum_folds=4, seed=seed)
    candidates = _candidates(seed)
    baseline = {
        DUMMY: DummyClassifier(strategy="most_frequent"),
        PREVIOUS: text_pipeline(
            LinearSVC(class_weight="balanced", random_state=seed),
            preprocessor=normalize_template,
        ),
    }
    model_names = [*baseline, *candidates, FAMILY_SELECTION]
    predictions = {name: np.empty(len(labels), dtype=object) for name in model_names}
    feature_predictions = {
        name: {kind: np.empty(len(labels), dtype=object) for kind in ("word", "char_wb")}
        for name in candidates
    }
    fold_reports = []
    for fold, (train, test) in enumerate(outer, start=1):
        training_text, training_labels = text[train], labels[train]
        training_groups = groups[train]
        inner = grouped_folds(training_labels, training_groups, maximum_folds=3, seed=seed + fold)
        searches = _search(candidates, training_text, training_labels, inner)
        winner = max(searches, key=lambda name: searches[name].best_score_)
        for name, model in baseline.items():
            predictions[name][test] = clone(model).fit(training_text, training_labels).predict(text[test])
        for name, search in searches.items():
            predictions[name][test] = search.predict(text[test])
            trials = search.cv_results_
            for kind, output in feature_predictions[name].items():
                indices = [index for index, settings in enumerate(trials["params"])
                           if settings["tfidf__analyzer"] == kind]
                best = max(indices, key=lambda index: trials["mean_test_score"][index])
                model = clone(search.estimator).set_params(**trials["params"][best])
                output[test] = model.fit(training_text, training_labels).predict(text[test])
        predictions[FAMILY_SELECTION][test] = predictions[winner][test]
        fold_reports.append({
            "fold": fold,
            "test_template_ids": template_ids[test].tolist(),
            "test_group_ids": sorted(set(groups[test])),
            "inner_validation_group_ids": [sorted(set(training_groups[valid])) for _, valid in inner],
            "selected_family": winner,
            "tuning": {name: _search_summary(search) for name, search in searches.items()},
        })

    final_inner = grouped_folds(labels, groups, maximum_folds=3, seed=seed)
    final_searches = _search(candidates, text, labels, final_inner)
    selected = max(final_searches, key=lambda name: final_searches[name].best_score_)
    return final_searches[selected].best_estimator_, {
        "protocol": "Nested stratified group cross-validation on distinct normalized templates",
        "seed": seed,
        "categories": classes,
        "evaluated_templates": len(labels),
        "evaluated_groups": len(set(groups)),
        "outer_folds": fold_reports,
        "models": {name: classification_scores(labels, values, classes)
                   for name, values in predictions.items()},
        "feature_comparison": {
            name: {kind: classification_scores(labels, values, classes)
                   for kind, values in feature_values.items()}
            for name, feature_values in feature_predictions.items()
        },
        "candidate_grid": {name: grid for name, (_, grid) in candidates.items()},
        "selected_model": selected,
        "final_grouped_tuning": {name: _search_summary(search)
                                 for name, search in final_searches.items()},
        "independent_test": {
            "performed": False,
            "reason": "The small, previously inspected workbook has too few independent groups "
                      "per category for a useful separate test. Use a newly collected dataset.",
        },
    }
