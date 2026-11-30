"""Recommend a department or review queue from deterministic routing rules."""

from dataclasses import dataclass
from pathlib import Path

from .knowledge import load_resource
from .triage import PRIORITIES


@dataclass(frozen=True)
class RoutingRules:
    departments: dict[str, str]
    review_queue: str
    critical_queue: str
    review_priorities: frozenset[str]

    @classmethod
    def load(cls, path: Path | None = None):
        data = load_resource("routing.json", path)
        keys = {"departments", "review_queue", "critical_queue", "review_priorities"}
        if not isinstance(data, dict) or set(data) != keys:
            raise ValueError("Routing config requires departments, review_queue, critical_queue, and review_priorities.")
        departments = data["departments"]
        queues = (data["review_queue"], data["critical_queue"])
        priorities = data["review_priorities"]
        if not isinstance(departments, dict) or not departments or any(
            not key.strip() or not isinstance(value, str) or not value.strip()
            for key, value in departments.items()
        ):
            raise ValueError("Routing departments must map categories to nonempty department names.")
        if any(not isinstance(queue, str) or not queue.strip() for queue in queues):
            raise ValueError("Routing review queues must be nonempty names.")
        if not isinstance(priorities, list) or any(priority not in PRIORITIES for priority in priorities):
            raise ValueError("Routing review_priorities must be a list of supported priority levels.")
        return cls(departments, *queues, frozenset(priorities) | {"critical"})


def recommend_route(
    analysis: dict,
    has_knowledge: bool,
    rules: RoutingRules,
    *,
    knowledge_category: str | None = None,
    conflicting_knowledge: bool = False,
) -> dict:
    category = analysis["category"]["label"]
    priority = analysis["priority"]["level"]
    department = rules.departments.get(knowledge_category or category)
    reasons = []
    category_uncertain = bool(analysis["human_review"]["reasons"]["category"])
    disagreement = knowledge_category is not None and knowledge_category != category
    if knowledge_category and (disagreement or category_uncertain):
        reasons.append(f"The ticket text directly supports {knowledge_category} knowledge.")
    if department:
        reasons.append(f"The topic {knowledge_category or category} maps to {department}.")
    else:
        reasons.append("The topic has no configured department.")
    if category_uncertain:
        reasons.append("The category prediction is ambiguous and needs confirmation.")
    if disagreement:
        reasons.append("Direct knowledge evidence differs from the predicted category.")
    if not has_knowledge:
        reasons.append("The ticket body has no qualifying knowledge article.")
    if conflicting_knowledge:
        reasons.append("The ticket text strongly matches more than one knowledge topic.")
    review = bool(not department or not has_knowledge or conflicting_knowledge or category_uncertain or disagreement)
    draft_eligible = bool(
        department and has_knowledge and not conflicting_knowledge and priority != "critical"
        and (not category_uncertain or knowledge_category is not None)
    )
    if draft_eligible and (category_uncertain or disagreement):
        reasons.append("Direct ticket evidence supports an offline draft for human approval.")
    if analysis["human_review"]["reasons"]["priority"]:
        reasons.append("The urgency assessment needs human confirmation.")
        review = True
    if priority == "critical":
        reasons.append("Critical priority takes precedence and requires incident review.")
        queue = rules.critical_queue
        review = True
    elif review or priority in rules.review_priorities:
        if priority in rules.review_priorities:
            reasons.append(f"The routing configuration requires review for {priority} priority.")
        queue = rules.review_queue
        review = True
    else:
        queue = department

    return {
        "suggested_department": department,
        "recommended_queue": queue,
        "priority": priority,
        "expedited": priority in {"high", "critical"},
        "draft_eligible": draft_eligible,
        "escalation_recommended": review,
        "reasons": reasons,
    }
