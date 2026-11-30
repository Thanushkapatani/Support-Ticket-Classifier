"""Compare tone models on a separate, hand-labeled set of support examples."""

import csv
import json
from hashlib import sha256
from pathlib import Path

from .benchmark import classification_scores
from .sentiment_model import MODEL_FILE, MODEL_METADATA, MODEL_REPOSITORY, load_transformer
from .triage import assess_offline_sentiment, assess_vader

_LABELS = ["negative", "neutral", "positive"]


def evaluate_sentiment(dataset: Path, model_directory: Path | None = None) -> dict:
    with dataset.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if not {"id", "text", "sentiment", "review_note"} <= set(reader.fieldnames or ()):
            raise ValueError("Sentiment evaluation requires id, text, sentiment, and review_note columns.")
        rows = list(reader)
    ids = [row.get("id") for row in rows]
    if len(set(ids)) != len(ids) or not all(ids) or any(
        not row.get("text") or not row["text"].strip()
        or not row.get("review_note") or not row["review_note"].strip() for row in rows
    ):
        raise ValueError("Evaluation cases require unique IDs, text, and annotation notes.")
    actual = [row.get("sentiment") for row in rows]
    if set(actual) != set(_LABELS):
        raise ValueError("Evaluation cases must cover negative, neutral, and positive.")

    methods = {"vader": assess_vader, "support_offline": assess_offline_sentiment}
    model = None
    if model_directory is not None:
        methods["roberta_onnx"] = load_transformer(model_directory).predict
        fingerprint = sha256()
        with (model_directory / MODEL_FILE).open("rb") as weights:
            for chunk in iter(lambda: weights.read(1024 * 1024), b""):
                fingerprint.update(chunk)
        model = {"repository": MODEL_REPOSITORY, "onnx_sha256": fingerprint.hexdigest()}
        receipt = model_directory / MODEL_METADATA
        if receipt.is_file():
            metadata = json.loads(receipt.read_text(encoding="utf-8"))
            if metadata.get("repository") == MODEL_REPOSITORY and isinstance(metadata.get("revision"), str):
                model["revision"] = metadata["revision"]

    predictions = {
        name: [predict(row["text"])["label"] for row in rows]
        for name, predict in methods.items()
    }
    return {
        "dataset": {"name": dataset.name, "sha256": sha256(dataset.read_bytes()).hexdigest(), "cases": len(rows)},
        "label_order": _LABELS,
        "transformer": model,
        "metrics": {
            name: classification_scores(actual, predicted, _LABELS)
            for name, predicted in predictions.items()
        },
        "cases": [
            {"id": case_id, "label": label,
             "predictions": {name: labels[index] for name, labels in predictions.items()}}
            for index, (case_id, label) in enumerate(zip(ids, actual))
        ],
    }
