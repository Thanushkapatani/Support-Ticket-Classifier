"""Explainable single-ticket category, urgency, and sentiment assessment."""

import math
import re
from dataclasses import dataclass
from functools import lru_cache

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from .classifier import predict, strip_markup_and_urls
from .sentiment_model import configured_sentiment
from .support_signals import reported_duplicate_payment, response_delay_hours

PRIORITIES = ("low", "medium", "high", "critical")
IMPACTS = ("unknown", "single_user", "team", "widespread")


@dataclass(frozen=True)
class AnalysisThresholds:
    priority_medium: int = 2
    priority_high: int = 4
    priority_critical: int = 7
    urgent_deadline_hours: float = 4.0
    prolonged_delay_hours: float = 48.0
    category_review_below: float = 0.55
    sentiment_negative: float = -0.05
    sentiment_positive: float = 0.05
    sentiment_review_margin: float = 0.025
    mixed_sentiment_min: float = 0.15

    def __post_init__(self):
        levels = (self.priority_medium, self.priority_high, self.priority_critical)
        if not all(type(level) is int for level in levels) or not 0 < levels[0] < levels[1] < levels[2]:
            raise ValueError("Priority thresholds must be positive, strictly increasing integers.")
        for name, value in vars(self).items():
            if type(value) not in (float, int) or not math.isfinite(value):
                raise ValueError(f"{name} must be a finite number.")
        if self.urgent_deadline_hours <= 0 or self.prolonged_delay_hours <= 0:
            raise ValueError("Urgent deadline and prolonged delay thresholds must be positive.")
        if not -1 <= self.sentiment_negative < 0 < self.sentiment_positive <= 1:
            raise ValueError("Sentiment thresholds must straddle zero within [-1, 1].")
        for name in ("category_review_below", "sentiment_review_margin", "mixed_sentiment_min"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} must be within [0, 1].")


@dataclass(frozen=True)
class PriorityContext:
    impact: str = "unknown"
    business_blocked: bool | None = None
    deadline_hours: float | None = None
    confirmed_security_incident: bool | None = None

    def __post_init__(self):
        if self.impact not in IMPACTS:
            raise ValueError(f"Impact must be one of {', '.join(IMPACTS)}.")
        for key in ("business_blocked", "confirmed_security_incident"):
            value = getattr(self, key)
            if value is not None and type(value) is not bool:
                raise ValueError(f"{key} must be true, false, or unknown.")
        hours = self.deadline_hours
        if hours is not None and (type(hours) not in (int, float) or not math.isfinite(hours) or hours < 0):
            raise ValueError("deadline_hours must be a finite nonnegative number.")


_CLAUSE = re.compile(r"[.!?;\n]+|\b(?:but|however)\b")
_QUALIFIER = re.compile(r"\b(?:no|not|never|without|planned|simulated|resolved|false alarm)\b")
_FOLLOWING_QUALIFIER = re.compile(
    r"^\s*(?:(?:(?:was|is|has been) )?(?:resolved|scheduled|planned)"
    r"|for (?:planned |scheduled )?maintenance)\b"
)
_PATTERNS = {
    "outage": (
        r"\b(?:production outage|service-wide outage|"
        r"(?:platform|system|service|app|site|website|api|pipeline) (?:is |are |went |seems )?"
        r"(?:(?:completely|currently|still) )?(?:down|offline|unavailable))\b"
    ),
    "broad": (
        r"\b(?:(?:for|affects?|affecting) all (?:of )?(?:our |the )?(?:users|customers|agents)"
        r"|all (?:of )?(?:our |the )?(?:users|customers|agents)"
        r" (?:(?:are |were )?affected|cannot (?:access|log in|work))"
        r"|(?:affects?|affecting) (?:the )?entire (?:company|organization)"
        r"|(?:widespread|company-wide) (?:outage|impact|disruption)"
        r"|(?:no one|none of (?:our |the )?(?:users|customers|agents))"
        r" can (?:access|log in|work))\b"
    ),
    "blocked": (
        r"\b(?:can(?:not|'t) (?:access|log in|work|complete|process|deploy)"
        r"|(?:unable|not able) to (?:access|log in|work|complete|process|deploy)"
        r"|(?:work(?:flow)?|checkout|payments?|production) (?:is |are )?(?:blocked|stopped))\b"
    ),
    "security": (
        r"\b(?:confirmed (?:data breach|security incident)|"
        r"(?:customer|sensitive) data (?:(?:is|was|has been) )?(?:exposed|leaked))\b"
    ),
    "potential_security": r"\b(?:suspected (?:data breach|security incident)|possible data exposure|data loss)\b",
    "urgency": r"\b(?:urgent(?:ly)?|asap|immediately|critical|time-sensitive|deadline today|as soon as possible|right away)\b",
    "routine": (
        r"\b(?:feature request|nice to have|how (?:do|can) (?:i|we)"
        r"|documentation request|cosmetic issue|general question|no rush)\b"
    ),
}
_PATTERNS = {name: re.compile(pattern) for name, pattern in _PATTERNS.items()}
_DEFAULT_THRESHOLDS = AnalysisThresholds()
_EMPTY_CONTEXT = PriorityContext()


def _mentions(clauses: list[str], pattern: re.Pattern) -> bool:
    for clause in clauses:
        for match in pattern.finditer(clause):
            preceding = " ".join(clause[:match.start()].split()[-4:])
            if not (_QUALIFIER.search(preceding) or _FOLLOWING_QUALIFIER.match(clause[match.end():])):
                return True
    return False


def assess_priority(
    text: str,
    context: PriorityContext = _EMPTY_CONTEXT,
    thresholds: AnalysisThresholds = _DEFAULT_THRESHOLDS,
) -> dict:
    """Return a four-level urgency recommendation and the evidence used."""
    cleaned = strip_markup_and_urls(text.replace("\n", ". ")).lower().replace("’", "'")
    clauses = _CLAUSE.split(cleaned)
    mentions = {name: _mentions(clauses, pattern) for name, pattern in _PATTERNS.items()}
    evidence = []
    review = []

    def add(code, points, source, reason):
        evidence.append({"indicator": code, "points": points, "source": source, "reason": reason})

    if context.impact != "unknown":
        points = {"single_user": 0, "team": 1, "widespread": 2}[context.impact]
        add("impact_scope", points, "context", f"Intake context reports {context.impact.replace('_', ' ')} impact.")
        if points < 2 and mentions["broad"]:
            review.append("The ticket suggests broad impact but intake context reports a narrower scope.")
    elif mentions["broad"]:
        add("impact_scope", 2, "text", "The ticket reports impact across many users.")

    if mentions["outage"]:
        add("outage", 5, "text", "The ticket reports an unavailable service or production outage.")

    if context.business_blocked is True:
        add("business_blocked", 3, "context", "Intake context reports blocked business work.")
    elif mentions["blocked"]:
        if context.business_blocked is False:
            review.append("The ticket describes a blockage but intake context says business work can continue.")
        else:
            add("business_blocked", 3, "text", "The ticket describes an inability to complete work or access a service.")

    if context.confirmed_security_incident is True:
        add("confirmed_security", 7, "context", "Intake context reports a confirmed security incident.")
    elif mentions["security"] or mentions["potential_security"]:
        add("reported_security", 4, "text", "The ticket reports possible data exposure or data loss.")
        review.append("Verify the reported security or data-loss incident and follow the incident policy.")

    if context.deadline_hours is not None and context.deadline_hours <= thresholds.urgent_deadline_hours:
        add("deadline", 2, "context", f"Intake context reports a deadline within {thresholds.urgent_deadline_hours:g} hours.")
    if reported_duplicate_payment(text):
        add("duplicate_payment", 2, "text", "The ticket reports a duplicate charge or payment.")
    delay = response_delay_hours(text)
    if delay >= thresholds.prolonged_delay_hours:
        add("prolonged_response_delay", 2, "text", f"The ticket reports about {delay:g} hours without a response.")
    if mentions["urgency"]:
        add("urgency_language", 1, "text", "The ticket uses urgency language. This is a weak indicator on its own.")
    if mentions["routine"]:
        add("routine_request", 0, "text", "The ticket includes routine request language.")

    score = sum(item["points"] for item in evidence)
    wide_outage = mentions["outage"] and (
        context.impact == "widespread" or (context.impact == "unknown" and mentions["broad"])
    )
    critical_basis = wide_outage or context.confirmed_security_incident is True
    if score >= thresholds.priority_critical and critical_basis:
        level = "critical"
        explanation = "The score meets the critical cutoff with a widespread outage or confirmed security incident."
        review.append("Confirm the critical recommendation promptly with a human triager.")
    elif score >= thresholds.priority_high:
        level = "high"
        explanation = "The reported impact or context meets the high-priority cutoff."
        if score >= thresholds.priority_critical:
            explanation += " Critical priority requires evidence of a widespread outage or a confirmed security incident."
        if context.impact == "unknown" and not mentions["broad"]:
            review.append("Confirm how many users or business workflows are affected.")
    elif score >= thresholds.priority_medium:
        level = "medium"
        explanation = "The indicators meet the medium-priority cutoff."
    elif score == 0 and mentions["routine"] and not review:
        level = "low"
        explanation = "Routine request language was found with no escalation indicators."
    else:
        level = "medium"
        explanation = "Medium is the default when evidence is too limited for a stronger recommendation."
        review.append("Ask for business impact, affected users, or a deadline before final triage.")
    return {
        "level": level,
        "score": score,
        "method": "urgency_rules_v2",
        "explanation": explanation,
        "indicators": evidence,
        "review_reasons": review,
    }


@lru_cache(maxsize=1)
def _sentiment_analyzer() -> SentimentIntensityAnalyzer:
    return SentimentIntensityAnalyzer()


def assess_vader(text: str, thresholds: AnalysisThresholds = _DEFAULT_THRESHOLDS) -> dict:
    """Score English tone using VADER's published lexicon and rules."""
    raw = _sentiment_analyzer().polarity_scores(strip_markup_and_urls(text))
    score = raw["compound"]
    positive_cutoff = thresholds.sentiment_positive
    negative_cutoff = thresholds.sentiment_negative
    if score >= positive_cutoff:
        label, relation = "positive", f"meets the positive cutoff {positive_cutoff:g}"
    elif score <= negative_cutoff:
        label, relation = "negative", f"meets the negative cutoff {negative_cutoff:g}"
    else:
        label, relation = "neutral", f"falls between {negative_cutoff:g} and {positive_cutoff:g}"

    review = []
    if min(abs(score - negative_cutoff), abs(score - positive_cutoff)) <= thresholds.sentiment_review_margin:
        review.append("The sentiment score is close to a decision cutoff.")
    if min(raw["pos"], raw["neg"]) > 0 and min(raw["pos"], raw["neg"]) >= thresholds.mixed_sentiment_min:
        review.append("The message contains both positive and negative language.")
    return {
        "label": label,
        "method": "vader",
        "scores": {"compound": score, "positive": raw["pos"], "neutral": raw["neu"], "negative": raw["neg"]},
        "explanation": f"VADER's compound score {score:g} {relation}.",
        "review_reasons": review,
    }


def _complaint_tone(result: dict, text: str, thresholds: AnalysisThresholds, score_source: str) -> dict:
    """Guard explicit unresolved billing impact without rewriting the model score."""
    if result["label"] != "negative" and (
        reported_duplicate_payment(text) or response_delay_hours(text) >= thresholds.prolonged_delay_hours
    ):
        result["label"] = "negative"
        result["explanation"] = (
            "The wording reports an unresolved duplicate payment or prolonged wait. "
            f"The tone label reflects that complaint. The numeric score is raw {score_source} tone."
        )
        result["review_reasons"].append(f"Complaint context and {score_source}'s numeric tone score differed.")
    return result


def assess_offline_sentiment(text: str, thresholds: AnalysisThresholds = _DEFAULT_THRESHOLDS) -> dict:
    result = assess_vader(text, thresholds)
    result["method"] = "vader_support"
    return _complaint_tone(result, text, thresholds, "VADER")


def assess_sentiment(text: str, thresholds: AnalysisThresholds = _DEFAULT_THRESHOLDS) -> dict:
    result, unavailable = configured_sentiment(text)
    if result is None:
        result = assess_offline_sentiment(text, thresholds)
        if unavailable:
            result["review_reasons"].append("The configured transformer was unavailable. Offline tone was used.")
    else:
        result = _complaint_tone(result, text, thresholds, "RoBERTa")
    return result


def analyze_ticket(
    model,
    text: str,
    context: PriorityContext = _EMPTY_CONTEXT,
    thresholds: AnalysisThresholds = _DEFAULT_THRESHOLDS,
) -> dict:
    """Combine category, urgency, and sentiment without sharing target signals."""
    category_label = predict(model, text)
    vectorizer = model.named_steps.get("tfidf")
    has_features = bool(vectorizer.transform([text]).nnz) if vectorizer is not None else None
    category_review = []
    probability = None
    if has_features is False:
        category_review.append("The ticket has no features in the category model vocabulary.")
    elif callable(getattr(model, "predict_proba", None)):
        index = list(model.classes_).index(category_label)
        probability = float(model.predict_proba([text])[0, index])
        if probability < thresholds.category_review_below:
            category_review.append("The uncalibrated category score is below the review cutoff.")
    else:
        category_review.append("This category model does not provide a probability score.")

    category = {
        "label": category_label,
        "confidence": None,
        "uncalibrated_model_probability": probability,
        "explanation": (
            "The trained ticket text classifier assigned this category. "
            "The available evaluation does not support a calibrated confidence estimate."
        ),
    }
    priority = assess_priority(text, context, thresholds)
    sentiment = assess_sentiment(text, thresholds)
    reasons = {
        "category": category_review,
        "priority": priority.pop("review_reasons"),
        "sentiment": sentiment.pop("review_reasons"),
    }
    return {
        "category": category,
        "priority": priority,
        "sentiment": sentiment,
        "human_review": {"recommended": any(reasons.values()), "reasons": reasons},
    }
