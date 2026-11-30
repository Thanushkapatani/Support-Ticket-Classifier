"""Text evidence shared by urgency assessment, tone fallback, and retrieval."""

import re

from .classifier import clean_text

_DUPLICATE = re.compile(
    r"\b(?:duplicate (?:card )?(?:charges?|payments?|transactions?|debits?)"
    r"|(?:charged|charges|debited|billed|paid)(?: me| us| my card| our card)? (?:twice|two times)"
    r"|double[- ](?:charged|billed|debited)"
    r"|(?:payment|amount) (?:was |has been )?(?:taken|processed|deducted) twice"
    r"|(?:two|2) (?:identical |pending )?(?:charges|payments|transactions|debits) "
    r"(?:for (?:the )?same|on (?:the )?same))\b"
)
_REQUESTING_RESOLUTION = re.compile(
    r"\b(?:please|need|want|must|should|might|if|hope|thought|said|no|not|never|will|without)\b"
)
_RESOLVED = re.compile(
    r"\b(?:resolved|fixed|sorted|working again|(?:charge|payment|debit) (?:was |has been )?reversed"
    r"|(?:was |has been )(?:refunded|credited)|(?:you|they) (?:refunded|credited)"
    r"|(?:you|they) reversed (?:the |my |our )?(?:duplicate )?(?:charge|payment|debit)"
    r"|(?:heard|got a reply|received a response) back)\b"
)
_STILL_BROKEN = re.compile(
    r"\b(?:still (?:waiting|unresolved|broken|down|unable|no reply|no response|can't|cannot|haven't|doesn't)"
    r"|keeps crashing)\b"
)
_NO_REPLY = (
    r"(?:no (?:reply|response|update|answer)|without (?:a |any )?(?:reply|response|update|answer)"
    r"|(?:haven't|have not|hasn't|has not|never) (?:heard back|received (?:a |any )?(?:reply|response|update|answer))"
    r"|(?:nobody|no one) (?:has )?(?:replied|responded|answered)"
    r"|(?:still )?waiting (?:for|on) (?:a |an |any |your |the )?(?:reply|response|update|answer))"
)
_NUMBER_WORDS = dict(zip(
    ("one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"),
    range(1, 11),
))
_DURATION = (
    r"(?P<count>\d{1,5}(?:\.\d{1,3})?|" + "|".join(_NUMBER_WORDS) +
    r")[- ]+(?P<unit>(?:hours?|days?|weeks?)(?:\s*)\b)"
)
_NEAR = r"[^.!?;]{0,55}?"
_BEFORE_DELAY = re.compile(r"\b" + _NO_REPLY + _NEAR + r"\b" + _DURATION)
_AFTER_DELAY = re.compile(r"\b" + _DURATION + r"\b" + _NEAR + r"\b" + _NO_REPLY)
_PENDING_DELAY = re.compile(
    r"\b(?:been waiting|still waiting|waiting|waited)(?: for| over| about| more than)? "
    r"(?:for )?(?:the past )?" + _DURATION
)
_CLAUSE = re.compile(r"[.!?;]|\b(?:but|however)\b")


def _normalized(text: str) -> str:
    return clean_text(text).replace("’", "'")


def has_resolution(text: str) -> bool:
    normalized = _normalized(text)
    # A negated resolution or an explicit ongoing symptom keeps the case open.
    completed = any(
        not _REQUESTING_RESOLUTION.search(" ".join(normalized[:match.start()].split()[-5:]))
        for match in _RESOLVED.finditer(normalized)
    )
    return completed and not _STILL_BROKEN.search(normalized)


def reported_duplicate_payment(text: str) -> bool:
    """Recognize a reported duplicate charge instead of a conditional example."""
    if has_resolution(text):
        return False
    for clause in _CLAUSE.split(_normalized(text)):
        for match in _DUPLICATE.finditer(clause):
            preceding = " ".join(clause[:match.start()].split()[-6:])
            if not re.search(r"\b(?:if|in case|what happens when|how to prevent|avoid)\b", preceding) and not re.search(
                r"\b(?:no|not|never|without)(?: (?:being|been|a|any))?$", preceding
            ):
                return True
    return False


def response_delay_hours(text: str) -> float:
    """Return a stated elapsed delay linked to waiting or a missing response."""
    if has_resolution(text):
        return 0.0
    normalized = _normalized(text)
    hours = []
    for expression in (_BEFORE_DELAY, _AFTER_DELAY, _PENDING_DELAY):
        for match in expression.finditer(normalized):
            prefix = " ".join(normalized[:match.start()].split()[-5:])
            if re.search(r"\b(?:if|will|expect|within)\b", prefix):
                continue
            amount = match["count"]
            value = float(_NUMBER_WORDS[amount]) if amount in _NUMBER_WORDS else float(amount)
            unit = match["unit"].strip()
            hours.append(value * (168 if unit.startswith("week") else 24 if unit.startswith("day") else 1))
    return max(hours, default=0.0)
