"""Trace workbook rows to normalized templates and conservative validation groups."""

from collections import Counter
from difflib import SequenceMatcher
from hashlib import sha256
from itertools import combinations

import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .workbook import BODY, CATEGORY, LABELS, normalize_template

SEQUENCE_THRESHOLD = 0.80
SHARED_PHRASE_COSINE = 0.42
SHARED_PHRASE_WORDS = 6
LABEL_KEYS = dict(zip(LABELS, ("category", "priority", "sentiment")))


def compare_templates(texts: list[str]) -> tuple[dict, list[dict]]:
    """Join similar wording into connected components without consulting labels."""
    parents = {template: template for template in texts}

    def root(template: str) -> str:
        while parents[template] != template:
            template = parents[template]
        return template

    if len(texts) < 2:
        return parents, []

    # Binary character counts describe spelling overlap. The model learns its own
    # separate vocabulary inside each fold.
    grams = CountVectorizer(analyzer="char_wb", ngram_range=(2, 5), binary=True)
    cosine = cosine_similarity(grams.fit_transform(texts))
    pairs = []
    words = [text.split() for text in texts]
    for i, j in combinations(range(len(texts)), 2):
        first, second = texts[i], texts[j]
        sequence = SequenceMatcher(None, first, second, autojunk=False).ratio()
        shared = SequenceMatcher(None, words[i], words[j], autojunk=False).find_longest_match().size
        similarity = float(cosine[i, j])
        reason = ""
        if sequence >= SEQUENCE_THRESHOLD:
            reason = "similar full text"
        elif similarity >= SHARED_PHRASE_COSINE and shared >= SHARED_PHRASE_WORDS:
            reason = "shared long phrase and character overlap"
        if reason:
            first_root, second_root = sorted((root(first), root(second)))
            parents[second_root] = first_root
        pairs.append({
            "first": first,
            "second": second,
            "sequence_similarity": sequence,
            "character_cosine": similarity,
            "shared_phrase_words": shared,
            "grouping_reason": reason,
        })
    return {text: root(text) for text in texts}, pairs


def _identifier(prefix: str, text: str) -> str:
    return f"{prefix}-{sha256(text.encode('utf-8')).hexdigest()[:16]}"


def prepare_quality(tickets: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, list[dict], dict]:
    """Return a traceable cleaned export, template inventory, pair audit, and summary."""
    cleaned = tickets[list(LABELS)].copy()
    cleaned.insert(0, "source_row", range(2, len(cleaned) + 2))
    if "Ticket ID" in tickets:
        cleaned.insert(1, "Ticket ID", tickets["Ticket ID"])
    bodies = tickets[BODY].fillna("").astype(str)
    cleaned["cleaned_body"] = bodies.map(normalize_template)
    texts = sorted(set(cleaned["cleaned_body"]) - {""})
    roots, pairs = compare_templates(texts)
    ids = {text: _identifier("T", text) for text in texts}
    groups = {text: _identifier("G", root) for text, root in roots.items()}
    cleaned["template_id"] = cleaned["cleaned_body"].map(ids)
    cleaned["validation_group"] = cleaned["cleaned_body"].map(groups)

    usable = cleaned["template_id"].notna()
    exact_counts = bodies.where(usable).map(bodies[usable].value_counts())
    cleaned["exact_body_records"] = exact_counts.fillna(0).astype(int)
    normalized = cleaned.loc[usable].groupby("template_id", sort=False)
    by_group = cleaned.loc[usable].groupby("validation_group", sort=False)
    cleaned["template_records"] = cleaned["template_id"].map(normalized.size()).fillna(0).astype(int)
    cleaned["group_templates"] = (
        cleaned["validation_group"].map(by_group["template_id"].nunique()).fillna(0).astype(int)
    )

    conflicts = {}
    for label, key in LABEL_KEYS.items():
        exactly = tickets.loc[usable, label].groupby(bodies[usable]).nunique().gt(1)
        per_template = normalized[label].nunique().gt(1)
        per_group = by_group[label].nunique().gt(1)
        exact_review = bodies.map(exactly).eq(True) & usable
        template_review = cleaned["template_id"].map(per_template).eq(True)
        group_review = cleaned["validation_group"].map(per_group).eq(True)
        cleaned[f"{key}_exact_body_review"] = exact_review
        cleaned[f"{key}_template_review"] = template_review
        cleaned[f"{key}_group_review"] = group_review
        conflicts[key] = {
            "exact_bodies": int(exactly.sum()),
            "exact_body_rows": int(exact_review.sum()),
            "templates": int(per_template.sum()),
            "template_rows": int(template_review.sum()),
            "validation_groups": int(per_group.sum()),
            "validation_group_rows": int(group_review.sum()),
        }

    cleaned["category_training_eligible"] = (
        usable & cleaned[CATEGORY].notna() & ~cleaned["category_template_review"]
    )
    inventory = []
    for template, group in cleaned.loc[usable].groupby("cleaned_body", sort=True):
        entry = {
            "template_id": ids[template],
            "validation_group": groups[template],
            "cleaned_body": template,
            "records": len(group),
            "distinct_raw_bodies": int(bodies.loc[group.index].nunique()),
        }
        for label, key in LABEL_KEYS.items():
            entry[f"{key}_counts"] = dict(sorted(Counter(group[label].dropna()).items()))
            entry[f"{key}_template_review"] = bool(group[f"{key}_template_review"].any())
            entry[f"{key}_group_review"] = bool(group[f"{key}_group_review"].any())
        inventory.append(entry)

    for pair in pairs:
        pair["first"] = ids[pair["first"]]
        pair["second"] = ids[pair["second"]]
    flagged = [pair for pair in pairs if pair["grouping_reason"]]
    summary = {
        "source_records": len(tickets),
        "rows_without_usable_text": int((~usable).sum()),
        "duplicate_full_rows": int(tickets.duplicated().sum()),
        "distinct_raw_bodies": int(bodies[usable].nunique()),
        "exact_body_repeat_rows": int(bodies[usable].duplicated().sum()),
        "distinct_templates": len(texts),
        "templates_with_multiple_raw_bodies": sum(row["distinct_raw_bodies"] > 1 for row in inventory),
        "extra_distinct_bodies_absorbed_by_normalization": int(bodies[usable].nunique()) - len(texts),
        "template_pairs_screened": len(pairs),
        "thresholds": {
            "full_text_sequence_similarity": SEQUENCE_THRESHOLD,
            "shared_phrase_character_cosine": SHARED_PHRASE_COSINE,
            "shared_phrase_minimum_words": SHARED_PHRASE_WORDS,
        },
        "near_duplicate_candidates": flagged,
        "validation_groups": len(set(groups.values())),
        "multi_template_validation_groups": sum(
            count > 1 for count in Counter(groups.values()).values()
        ),
        "category_training_eligible_rows": int(cleaned["category_training_eligible"].sum()),
        "rows_marked_for_label_review": int(
            cleaned[[f"{key}_group_review" for key in LABEL_KEYS.values()]].any(axis=1).sum()
        ),
        "label_conflicts": conflicts,
    }
    return cleaned, pd.DataFrame(inventory), pairs, summary
