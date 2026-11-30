"""Optional local ONNX inference for a pretrained, three-class RoBERTa model."""

import json
import logging
import os
from functools import lru_cache
from pathlib import Path

import numpy as np

from .classifier import strip_markup_and_urls

MODEL_REPOSITORY = "Xenova/twitter-roberta-base-sentiment-latest"
MODEL_FILE = "onnx/model_quantized.onnx"
MODEL_REVISION = "f3ec4d0925f90c3ca7ee7814f52d6ee7cf180445"
MODEL_METADATA = "sentiment-model.json"
_LABELS = {"negative", "neutral", "positive"}
logger = logging.getLogger(__name__)


def download_sentiment_model(directory: Path, revision: str = MODEL_REVISION) -> dict:
    """Explicit setup action. Serving tickets does not download model files."""
    try:
        from huggingface_hub import snapshot_download
    except ImportError as error:
        raise ValueError("Install the optional sentiment dependencies first.") from error
    try:
        snapshot_download(
            repo_id=MODEL_REPOSITORY, revision=revision, local_dir=directory,
            allow_patterns=["config.json", "tokenizer.json", MODEL_FILE],
        )
    except Exception as error:
        raise ValueError(f"Could not download the sentiment model ({type(error).__name__}).") from error
    load_transformer(directory.resolve())
    metadata = {"repository": MODEL_REPOSITORY, "revision": revision}
    (directory / MODEL_METADATA).write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return {**metadata, "model_directory": str(directory)}


class TransformerSentiment:
    def __init__(self, directory: Path):
        try:
            from onnxruntime import InferenceSession, SessionOptions
            from tokenizers import Tokenizer
        except ImportError as error:
            raise ValueError("Install the optional sentiment dependencies first.") from error
        config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        labels = config.get("id2label", {})
        if not isinstance(labels, dict) or set(labels) != {"0", "1", "2"}:
            raise ValueError("Expected three sentiment labels in the local model configuration.")
        self.labels = [str(labels[str(index)]).lower() for index in range(3)]
        if set(self.labels) != _LABELS:
            raise ValueError("The local model must provide negative, neutral, and positive labels.")
        self.tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=256)
        options = SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self.session = InferenceSession(
            str(directory / MODEL_FILE), sess_options=options, providers=["CPUExecutionProvider"],
        )
        self.inputs = {item.name for item in self.session.get_inputs()}
        if not {"input_ids", "attention_mask"} <= self.inputs <= {
            "input_ids", "attention_mask", "token_type_ids",
        }:
            raise ValueError("Unexpected input names in the local sentiment model.")

    def predict(self, text: str) -> dict:
        clean = strip_markup_and_urls(text)
        # RoBERTa's model card recommends normalizing social handles before tokenization.
        clean = " ".join("@user" if token.startswith("@") and len(token) > 1 else token
                         for token in clean.split())
        encoded = self.tokenizer.encode(clean)
        values = {"input_ids": encoded.ids, "attention_mask": encoded.attention_mask,
                  "token_type_ids": encoded.type_ids}
        logits = np.asarray(self.session.run(None, {
            key: np.asarray([values[key]], dtype=np.int64) for key in self.inputs
        })[0], dtype=float)
        if logits.shape != (1, 3) or not np.isfinite(logits).all():
            raise ValueError("The local model returned invalid sentiment logits.")
        weights = np.exp(logits[0] - logits.max())
        scores = dict(zip(self.labels, (weights / weights.sum()).tolist()))
        label = max(scores, key=scores.get)
        ranked = sorted(scores.values(), reverse=True)
        review = []
        if ranked[0] - ranked[1] < 0.15:
            review.append("The transformer gave two sentiment labels similar scores.")
        if encoded.overflowing:
            review.append("The transformer assessed only the first 256 tokens.")
        return {
            "label": label, "method": "roberta_onnx",
            "scores": {"compound": scores["positive"] - scores["negative"], **scores},
            "explanation": "A local pretrained RoBERTa model assessed the wording in context. "
                           "The tone score is the positive class score minus the negative class score.",
            "review_reasons": review,
        }


def load_transformer(directory: Path) -> TransformerSentiment:
    try:
        return TransformerSentiment(directory)
    except Exception as error:
        raise ValueError(f"Could not load the local sentiment model ({type(error).__name__}).") from error


@lru_cache(maxsize=1)
def _configured_transformer(directory: str) -> TransformerSentiment | None:
    try:
        return load_transformer(Path(directory))
    except ValueError as error:
        logger.warning("%s Using the offline sentiment fallback.", error)
        return None


def configured_sentiment(text: str) -> tuple[dict | None, bool]:
    """Return the optional local prediction and whether configured inference failed."""
    directory = os.environ.get("TICKET_SENTIMENT_MODEL_DIR", "").strip()
    if not directory:
        return None, False
    model = _configured_transformer(directory)
    if model is not None:
        try:
            return model.predict(text), False
        except Exception as error:
            logger.warning("Sentiment inference failed (%s). Using the offline fallback.", type(error).__name__)
    return None, True
