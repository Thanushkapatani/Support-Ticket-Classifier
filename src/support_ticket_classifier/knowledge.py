"""Load curated support articles and retrieve candidates for a ticket body."""

import json
import math
import re
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer

from .classifier import clean_text
from .support_signals import reported_duplicate_payment


def load_resource(name: str, path: Path | None) -> object:
    source = path if path is not None else files("support_ticket_classifier").joinpath("resources", name)
    return json.loads(source.read_text(encoding="utf-8"))


def _required_text(data: dict, key: str) -> str:
    value = data.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Knowledge article requires a nonempty {key}.")
    return value.strip()


@dataclass(frozen=True)
class Article:
    id: str
    title: str
    category: str
    status: str
    keywords: tuple[str, ...]
    customer_intro: str
    agent_note: str
    steps: dict[str, str]
    strong_keywords: tuple[str, ...] = ()

    def reference(self, relevance: float) -> dict:
        return {
            "article_id": self.id, "title": self.title, "status": self.status,
            "relevance": round(relevance, 4),
        }


class KnowledgeBase:
    """Rank articles by ticket evidence, with a small bonus for category agreement."""

    def __init__(self, articles: list[Article]):
        if not articles or len({article.id for article in articles}) != len(articles):
            raise ValueError("Knowledge base requires articles with unique IDs.")
        self.articles = articles
        self._vectorizer = TfidfVectorizer(preprocessor=clean_text, ngram_range=(1, 2), stop_words="english")
        documents = [
            " ".join((article.title, *article.keywords, *article.strong_keywords, article.customer_intro, *article.steps.values()))
            for article in articles
        ]
        self._vectors = self._vectorizer.fit_transform(documents)
        self._cues = [
            re.compile(r"\b(?:" + "|".join(re.escape(cue) for cue in article.keywords) + r")\b")
            for article in articles
        ]

    @classmethod
    def load(cls, path: Path | None = None):
        data = load_resource("knowledge.json", path)
        if not isinstance(data, list):
            raise ValueError("Knowledge base must be a JSON array of article objects.")
        articles = []
        for item in data:
            if not isinstance(item, dict):
                raise ValueError("Each knowledge article must be a JSON object.")
            keywords = item.get("keywords")
            steps = item.get("steps")
            strong_keywords = item.get("strong_keywords", [])
            if not isinstance(keywords, list) or not keywords or any(
                not isinstance(cue, str) or not clean_text(cue) for cue in keywords
            ):
                raise ValueError("Each article requires nonempty keyword phrases.")
            if not isinstance(strong_keywords, list) or any(
                not isinstance(cue, str) or len(clean_text(cue).split()) < 2 for cue in strong_keywords
            ):
                raise ValueError("Strong knowledge cues must be specific phrases of at least two words.")
            if not isinstance(steps, dict) or not steps or any(
                not key.strip() or not isinstance(value, str) or not value.strip()
                for key, value in steps.items()
            ):
                raise ValueError("Each article requires step IDs with nonempty text.")
            status = _required_text(item, "status")
            if status not in {"demonstration", "reviewed"}:
                raise ValueError("Article status must be demonstration or reviewed.")
            articles.append(Article(
                id=_required_text(item, "id"), title=_required_text(item, "title"),
                category=_required_text(item, "category"), status=status,
                keywords=tuple(clean_text(cue) for cue in keywords),
                customer_intro=_required_text(item, "customer_intro"),
                agent_note=_required_text(item, "agent_note"), steps=steps,
                strong_keywords=tuple(clean_text(cue) for cue in strong_keywords),
            ))
        return cls(articles)

    def retrieve(self, text: str, category: str, minimum_score: float = 0.15) -> list[tuple[Article, float]]:
        if not math.isfinite(minimum_score) or not 0 < minimum_score <= 1:
            raise ValueError("Minimum knowledge score must be greater than zero and at most one.")
        query = self._vectorizer.transform([text])
        scores = (self._vectors @ query.T).toarray().ravel()
        normalized = clean_text(text)
        candidates = []
        for article, cue, score in zip(self.articles, self._cues, scores):
            strong = self.has_strong_evidence(text, article)
            if score >= minimum_score and (
                strong or (article.category == category and cue.search(normalized))
            ):
                candidates.append((article, float(score), strong))
        ranked = sorted(
            candidates,
            key=lambda hit: (not hit[2], -(hit[1] + 0.04 * (hit[0].category == category)), hit[0].id),
        )
        return [(article, score) for article, score, _ in ranked[:3]]

    @staticmethod
    def has_strong_evidence(text: str, article: Article) -> bool:
        if "duplicate payment" in article.strong_keywords:
            # Reuse the reported-incident check to ignore hypothetical or resolved charges.
            return reported_duplicate_payment(text)
        normalized = clean_text(text)
        return any(re.search(r"\b" + re.escape(phrase) + r"\b", normalized)
                   for phrase in article.strong_keywords)
