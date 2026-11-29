"""Render aggregate dataset and model performance artifacts."""

import json
from pathlib import Path

import numpy as np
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
    axis.set_xticks(range(len(models)), list(models))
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
