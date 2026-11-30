"""Render aggregate dataset and model performance artifacts."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from sklearn.metrics import ConfusionMatrixDisplay

_BLUE = "#166699"


def write_json(folder: Path, filename: str, report: dict) -> None:
    (folder / filename).write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def _horizontal_counts(axis, counts: dict, title: str) -> None:
    ranked = sorted(counts.items(), key=lambda item: item[1])
    labels, values = zip(*ranked)
    bars = axis.barh(labels, values, color=_BLUE)
    axis.bar_label(bars, padding=4)
    axis.set_xlim(0, max(1, max(values) * 1.18))
    axis.set_title(title, loc="left")
    axis.set_xlabel("Workbook rows")


def write_audit(folder: Path, report: dict) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    write_json(folder, "dataset-audit.json", report)

    figure = Figure(figsize=(13, 7), layout="constrained")
    grid = figure.add_gridspec(2, 2)
    placements = (grid[:, 0], grid[0, 1], grid[1, 1])
    for position, (label, details) in zip(placements, report["labels"].items()):
        axis = figure.add_subplot(position)
        _horizontal_counts(axis, details["row_counts"] or {"No labels": 0}, label)
    figure.suptitle("Label distribution across workbook rows", fontsize=16)
    figure.savefig(folder / "label-distributions.png", dpi=140)

    figure = Figure(figsize=(12, 5), layout="constrained")
    missing_axis, length_axis = figure.subplots(1, 2)
    missing = {name: data["missing"] for name, data in report["columns"].items()
               if data["missing"]}
    _horizontal_counts(missing_axis, missing or {"No missing values": 0}, "Missing values")
    word_counts = report["normalized_word_counts"]
    length_axis.bar(list(word_counts), list(word_counts.values()), color=_BLUE)
    length_axis.set_title("Ticket body lengths after normalization", loc="left")
    length_axis.set_xlabel("Words per ticket")
    length_axis.set_ylabel("Workbook rows")
    figure.savefig(folder / "data-quality.png", dpi=140)


def write_benchmark(folder: Path, report: dict) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    write_json(folder, "model-comparison.json", report)
    models = report["models"]

    figure = Figure(figsize=(12, 5), layout="constrained")
    axis = figure.subplots()
    score_names = {
        "accuracy": "Accuracy",
        "macro_precision": "Macro precision",
        "macro_recall": "Macro recall",
        "macro_f1": "Macro F1",
    }
    colors = ("#166699", "#14866d", "#9c5019", "#6748a9")
    for offset, (key, name) in enumerate(score_names.items()):
        positions = [index + (offset - 1.5) * 0.19 for index in range(len(models))]
        axis.bar(positions, [scores[key] for scores in models.values()], width=0.18,
                 label=name, color=colors[offset])
    axis.set_xticks(range(len(models)), list(models), rotation=15 if len(models) > 4 else 0)
    axis.set_ylim(0, 1)
    axis.set_ylabel("Score")
    axis.set_title("Category model comparison on out-of-fold template predictions", loc="left")
    axis.legend(ncols=4, loc="upper center")
    figure.savefig(folder / "model-comparison.png", dpi=140)

    selected = report["selected_model"]
    figure = Figure(figsize=(10, 8), layout="constrained")
    axis = figure.subplots()
    matrix = np.array(models[selected]["confusion_matrix"])
    categories = report["categories"]
    display = ConfusionMatrixDisplay(matrix, display_labels=categories)
    display.plot(ax=axis, cmap="Blues", xticks_rotation=35, colorbar=False)
    axis.set_title(f"{selected} · out-of-fold template counts")
    figure.savefig(folder / "confusion-matrix.png", dpi=140)


def write_quality(folder: Path, cleaned_path: Path, cleaned, inventory, pairs: list, report: dict) -> None:
    """Export row provenance, template and pair inventories, and audit figures."""
    folder.mkdir(parents=True, exist_ok=True)
    cleaned_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(cleaned_path, index=False)
    inventory = inventory.copy()
    for column in inventory.filter(like="_counts"):
        inventory[column] = inventory[column].map(lambda counts: json.dumps(counts, ensure_ascii=False))
    inventory.to_csv(folder / "template-inventory.csv", index=False)
    pd.DataFrame(pairs).to_csv(folder / "template-pairs.csv", index=False)
    write_json(folder, "quality-audit.json", report)

    figure = Figure(figsize=(12, 5), layout="constrained")
    counts_axis, conflict_axis = figure.subplots(1, 2)
    stages = {
        "Workbook records": report["source_records"],
        "Distinct exact bodies": report["distinct_raw_bodies"],
        "Normalized templates": report["distinct_templates"],
        "Validation groups": report["validation_groups"],
    }
    _horizontal_counts(counts_axis, stages, "Repeated text reduces evaluation size")
    counts_axis.set_xlabel("Count")
    levels = (("exact_body_rows", "Exact bodies"), ("template_rows", "Templates"),
              ("validation_group_rows", "Validation groups"))
    labels = report["label_conflicts"]
    for offset, (key, name) in enumerate(levels):
        positions = [index + (offset - 1) * 0.24 for index in range(len(labels))]
        bars = conflict_axis.bar(positions, [item[key] for item in labels.values()],
                                 width=0.22, label=name)
        conflict_axis.bar_label(bars, padding=2, fontsize=8)
    conflict_axis.set_title("Rows flagged for inconsistent labels", loc="left")
    conflict_axis.set_xticks(range(len(labels)), [label.title() for label in labels])
    conflict_axis.set_ylim(0, max(report["source_records"], 1) * 1.2)
    conflict_axis.set_ylabel("Workbook rows")
    conflict_axis.legend(loc="upper left")
    figure.savefig(folder / "quality-counts.png", dpi=140)

    figure = Figure(figsize=(12, 4.5), layout="constrained")
    full_axis, phrase_axis = figure.subplots(1, 2)
    full_axis.hist([pair["sequence_similarity"] for pair in pairs], bins=np.linspace(0, 1, 21),
                   color=_BLUE)
    thresholds = report["thresholds"]
    full_axis.axvline(thresholds["full_text_sequence_similarity"], color="#9c5019",
                      linestyle="--", label="Grouping threshold")
    full_axis.set(xlabel="Full-text similarity", ylabel="Template pairs",
                  title="Full-text screening")
    full_axis.legend()
    for flagged, color, name in [(False, _BLUE, "Separate groups"), (True, "#9c5019", "Grouped pair")]:
        points = [point for point in pairs if bool(point["grouping_reason"]) == flagged]
        phrase_axis.scatter([point["shared_phrase_words"] for point in points],
                            [point["character_cosine"] for point in points],
                            color=color, label=name, alpha=0.8 if flagged else 0.25)
    phrase_axis.axhline(thresholds["shared_phrase_character_cosine"], color="#777", linestyle="--")
    phrase_axis.axvline(thresholds["shared_phrase_minimum_words"], color="#777", linestyle="--")
    phrase_axis.set(xlabel="Longest shared phrase (words)", ylabel="Character n-gram cosine",
                    title="Long-phrase screening")
    phrase_axis.legend()
    figure.savefig(folder / "similarity-screen.png", dpi=140)
