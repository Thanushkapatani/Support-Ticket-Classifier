"""Inspect labeled ticket data and identify repeated ticket wording."""

import re
from pathlib import Path

import pandas as pd

from .classifier import clean_text

SHEET = "Support Tickets Dataset"
BODY = "Ticket Body"
CATEGORY = "Category (Label)"
LABELS = (CATEGORY, "Priority", "Sentiment")

_WORD = re.compile(r"\b\w+\b")
_DATE = re.compile(
    r"\b(?:\d{1,2}[- /](?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*"
    r"[- /]\d{4}|\d{4}-\d{2}-\d{2})\b"
)
_EMAIL = re.compile(r"\b[\w.+-]+@[\w.-]+\.\w+\b")
_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
_PLAN = r"(?:starter|basic|pro|business|enterprise)"
_PLAN_BEFORE_NOUN = re.compile(rf"\b{_PLAN} (?=plan\b)")
_PLAN_AFTER_DOWNGRADE = re.compile(rf"\b(downgrade from) {_PLAN}(?= to\b)")
_DASHBOARD_PLAN = re.compile(rf"\b(our) {_PLAN}(?= dashboard\b)")
_TRANSFER_NAME = re.compile(r"\b(please remove) [\w .'-]+? (and transfer ownership)\b")


def normalize_template(text: str) -> str:
    """Mask variable parts of recurring wording while retaining the issue description."""
    text = clean_text(text)
    text = _DATE.sub(" date ", text)
    text = _EMAIL.sub(" emailaddress ", text)
    text = _NUMBER.sub(" number ", text)
    text = _PLAN_BEFORE_NOUN.sub("planname ", text)
    text = _PLAN_AFTER_DOWNGRADE.sub(r"\1 planname", text)
    text = _DASHBOARD_PLAN.sub(r"\1 planname", text)
    text = _TRANSFER_NAME.sub(r"\1 personname \2", text)
    return " ".join(_WORD.findall(text))


def read_workbook(path: Path) -> pd.DataFrame:
    """Read the ticket sheet, retaining blank cells for the data audit."""
    tickets = pd.read_excel(path, sheet_name=SHEET, engine="openpyxl")
    missing = {BODY, *LABELS} - set(tickets.columns)
    if missing:
        raise ValueError(f"Missing workbook columns: {', '.join(sorted(missing))}")
    if tickets.empty:
        raise ValueError("The ticket sheet must contain at least one ticket.")
    return tickets.replace(r"^\s*$", pd.NA, regex=True)


def _labeled_text(tickets: pd.DataFrame, label: str) -> pd.DataFrame:
    labeled = tickets[[BODY, label]].dropna().astype(str)
    labeled[label] = labeled[label].str.strip()
    labeled["template"] = labeled[BODY].map(normalize_template)
    return labeled.loc[labeled["template"].ne("")]


def category_templates(tickets: pd.DataFrame) -> pd.DataFrame:
    """Produce one labeled example per template for training and evaluation."""
    labeled = _labeled_text(tickets, CATEGORY)
    labels_per_template = labeled.groupby("template")[CATEGORY].nunique()
    conflicting = int(labels_per_template.gt(1).sum())
    if conflicting:
        raise ValueError(f"{conflicting} text templates have conflicting category labels.")
    return labeled[["template", CATEGORY]].drop_duplicates().sort_values("template")


def _label_conflicts(labeled: pd.DataFrame, group_column: str, label: str) -> dict:
    groups = labeled.groupby(group_column)[label].agg(["nunique", "size"])
    conflicts = groups.loc[groups["nunique"].gt(1)]
    return {"groups": len(conflicts), "rows": int(conflicts["size"].sum())}


def audit_workbook(tickets: pd.DataFrame) -> dict:
    """Compute aggregate quality, balance, and leakage diagnostics."""
    raw_bodies = tickets[BODY].dropna().astype(str)
    templates = raw_bodies.map(normalize_template)
    templates = templates.loc[templates.ne("")]
    labels = {}
    for column in LABELS:
        labeled = _labeled_text(tickets, column)
        labels[column] = {
            "row_counts": tickets[column].dropna().astype(str).str.strip()
            .value_counts().sort_index().to_dict(),
            "usable_labeled_rows": len(labeled),
            "distinct_templates_per_label": labeled.groupby(column)["template"]
            .nunique().to_dict(),
            "exact_body_label_conflicts": _label_conflicts(labeled, BODY, column),
            "template_label_conflicts": _label_conflicts(labeled, "template", column),
        }

    leakage = {}
    if "Ticket ID" in tickets:
        leakage["duplicate_nonmissing_ticket_ids"] = int(
            tickets["Ticket ID"].dropna().duplicated().sum()
        )
    if {"Subject", "Subcategory"}.issubset(tickets):
        prefix = tickets["Subject"].astype("string").str.extract(r"^\[([^\]]+)\]", expand=False)
        leakage["subject_prefix_matches_subcategory_rows"] = int(
            prefix.eq(tickets["Subcategory"]).sum()
        )
    for proxy in ("Subcategory", "AI Predicted Category"):
        if proxy in tickets:
            pairs = tickets[[proxy, CATEGORY]].dropna()
            mapping = pairs.groupby(proxy)[CATEGORY].nunique()
            leakage[proxy] = {
                "labeled_rows": len(pairs),
                "values": len(mapping),
                "values_mapping_to_one_category": int(mapping.eq(1).sum()),
                "max_distinct_values_per_category": (
                    int(pairs.groupby(CATEGORY)[proxy].nunique().max()) if len(pairs) else 0
                ),
            }

    lengths = templates.str.split().str.len()
    return {
        "sheet": SHEET,
        "rows": len(tickets),
        "columns": {
            name: {"dtype": str(values.dtype), "missing": int(values.isna().sum()),
                   "distinct_nonmissing": int(values.nunique())}
            for name, values in tickets.items()
        },
        "duplicate_rows_after_blank_normalization": int(tickets.duplicated().sum()),
        "duplicate_exact_ticket_bodies": int(raw_bodies.duplicated().sum()),
        "distinct_exact_ticket_bodies": int(raw_bodies.nunique()),
        "rows_with_usable_text": len(templates),
        "distinct_text_templates": int(templates.nunique()),
        "normalized_words_per_ticket": {
            "min": int(lengths.min()), "median": float(lengths.median()), "max": int(lengths.max())
        } if len(lengths) else {},
        "normalized_word_counts": {int(length): int(count) for length, count in
                                   lengths.value_counts().sort_index().items()},
        "labels": labels,
        "leakage_checks": leakage,
    }
