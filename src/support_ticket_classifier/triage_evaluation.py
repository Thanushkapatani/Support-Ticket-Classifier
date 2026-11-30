"""Audit historical labels and evaluate urgency rules on reviewed input."""

from collections import Counter
from pathlib import Path

import pandas as pd

from .benchmark import classification_scores
from .classifier import strip_markup_and_urls
from .triage import PRIORITIES, AnalysisThresholds, PriorityContext, assess_offline_sentiment, assess_priority
from .workbook import BODY, audit_workbook, normalize_template


def _agreement_ceiling(tickets: pd.DataFrame, grouping: pd.Series) -> dict:
    counts = tickets.groupby([grouping, "Priority"]).size()
    rows = int(counts.sum())
    maximum = int(counts.groupby(level=0).max().sum())
    return {
        "rows": rows,
        "maximum_agreeing_rows": maximum,
        "maximum_agreement_fraction": maximum / rows if rows else None,
    }


def audit_triage(tickets: pd.DataFrame, thresholds: AnalysisThresholds) -> dict:
    """Measure label consistency and rule output coverage without scoring accuracy."""
    audit = audit_workbook(tickets)
    label_details = {name: audit["labels"][name] for name in ("Priority", "Sentiment")}
    valid_text = tickets[BODY].fillna("").astype(str)
    valid_text = valid_text.loc[valid_text.map(normalize_template).ne("")]
    priority_counts = Counter()
    sentiment_counts = Counter()
    review_counts = Counter()
    for text, frequency in valid_text.value_counts().items():
        priority = assess_priority(text, thresholds=thresholds)
        sentiment = assess_offline_sentiment(text, thresholds=thresholds)
        priority_counts[priority["level"]] += int(frequency)
        sentiment_counts[sentiment["label"]] += int(frequency)
        review_counts["priority"] += int(frequency) if priority["review_reasons"] else 0
        review_counts["sentiment"] += int(frequency) if sentiment["review_reasons"] else 0
    exact_groups = tickets.loc[valid_text.index].groupby(BODY)["Priority"].agg(["nunique", "size"])
    return {
        "workbook_rows": len(tickets),
        "usable_text_rows": len(valid_text),
        "historical_labels": label_details,
        "priority_label_agreement_upper_bound": {
            "note": "Optimistic corpus agreement using the majority label for each input. "
                    "This describes label consistency on the observed rows.",
            "identical_raw_body": _agreement_ceiling(tickets, valid_text),
            "identical_normalized_body": _agreement_ceiling(tickets, valid_text.map(normalize_template)),
        },
        "priority_exact_body_label_consistency": {
            "single_record_bodies": int(exact_groups["size"].eq(1).sum()),
            "repeated_bodies_with_one_nonmissing_label": int(
                (exact_groups["nunique"].eq(1) & exact_groups["size"].gt(1)).sum()
            ),
        },
        "independent_evaluation": {
            "performed": False,
            "reason": "The workbook has no identifiable independently reviewed reference labels.",
        },
        "workbook_output_distribution_without_accuracy_scoring": {
            "priority": {label: priority_counts[label] for label in PRIORITIES},
            "sentiment": {label: sentiment_counts[label] for label in ("negative", "neutral", "positive")},
            "human_review_rows_by_component": dict(review_counts),
        },
    }


def _optional_bool(value: str, field: str) -> bool | None:
    if not value:
        return None
    normalized = value.casefold()
    if normalized not in ("true", "false"):
        raise ValueError(f"{field} must be true or false.")
    return normalized == "true"


def evaluate_reviewed_priority(path: Path, thresholds: AnalysisThresholds) -> dict:
    """Compare fixed rules against a separate, explicitly reviewed CSV."""
    rows = pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    missing = {"text", "priority", "reviewed"} - set(rows.columns)
    if missing:
        raise ValueError(f"Missing reviewed CSV columns: {', '.join(sorted(missing))}")
    if not rows.empty and not isinstance(rows.index, pd.RangeIndex):
        raise ValueError("CSV fields must match the header. Quote text containing commas.")
    actual = []
    predictions = []
    review_count = 0
    for row, values in enumerate(rows.to_dict(orient="records"), start=2):
        data = {key: value.strip() for key, value in values.items()}
        try:
            reviewed = _optional_bool(data["reviewed"], "reviewed")
            if reviewed is None:
                raise ValueError("reviewed must be true or false.")
            if not reviewed:
                continue
            label = data["priority"].casefold()
            if label not in PRIORITIES:
                raise ValueError(f"Priority must be one of {', '.join(PRIORITIES)}.")
            if not any(character.isalnum() for character in strip_markup_and_urls(data["text"])):
                raise ValueError("Reviewed ticket text must contain words.")
            deadline = data.get("deadline_hours", "")
            context = PriorityContext(
                impact=data.get("impact", "").casefold() or "unknown",
                business_blocked=_optional_bool(data.get("business_blocked", ""), "business_blocked"),
                deadline_hours=float(deadline) if deadline else None,
                confirmed_security_incident=_optional_bool(
                    data.get("confirmed_security_incident", ""), "confirmed_security_incident"
                ),
            )
        except ValueError as error:
            raise ValueError(f"Reviewed CSV row {row}: {error}") from error
        result = assess_priority(data["text"], context, thresholds)
        actual.append(label)
        predictions.append(result["level"])
        review_count += bool(result["review_reasons"])

    if not actual:
        raise ValueError("The priority evaluation needs at least one explicitly reviewed row.")
    classes = list(PRIORITIES)
    scores = classification_scores(actual, predictions, classes)
    scores["per_priority"] = scores.pop("per_category")
    return {
        "source": path.name,
        "method": "urgency_rules_v2",
        "reviewed_records": len(actual),
        "excluded_unreviewed_records": len(rows) - len(actual),
        "rule_review_recommendations": review_count,
        "label_order": classes,
        **scores,
    }
