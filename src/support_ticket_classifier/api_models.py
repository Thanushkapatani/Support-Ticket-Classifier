"""Public API schemas. Model heuristics and operating credentials stay server-side."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool, field_validator, model_validator

from .classifier import clean_text

MAX_TICKET_CHARS = 8_000
Priority = Literal["low", "medium", "high", "critical"]
Tone = Literal["positive", "neutral", "negative"]


class IntakeContext(BaseModel):
    model_config = ConfigDict(extra="forbid")

    impact: Literal["unknown", "single_user", "team", "widespread"] = "unknown"
    business_blocked: StrictBool | None = None
    deadline_hours: float | None = Field(default=None, ge=0, allow_inf_nan=False, strict=True)
    confirmed_security_incident: StrictBool | None = None


class TicketRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1, max_length=MAX_TICKET_CHARS)
    context: IntakeContext = Field(default_factory=IntakeContext)

    @field_validator("text")
    @classmethod
    def validate_body(cls, text: str) -> str:
        if not any(character.isalnum() for character in clean_text(text)):
            raise ValueError("Enter a ticket body containing words.")
        return text.strip()


class ResolveRequest(TicketRequest):
    use_llm: StrictBool = False


class CategoryResult(BaseModel):
    label: str
    explanation: str


class PriorityIndicator(BaseModel):
    indicator: str
    points: int
    source: Literal["text", "context"]
    reason: str


class PriorityResult(BaseModel):
    level: Priority
    score: int
    method: str
    explanation: str
    indicators: list[PriorityIndicator]


class ToneScores(BaseModel):
    compound: float
    positive: float
    neutral: float
    negative: float


class SentimentResult(BaseModel):
    label: Tone
    method: str
    scores: ToneScores
    explanation: str


class ReviewReasons(BaseModel):
    category: list[str]
    priority: list[str]
    sentiment: list[str]


class ReviewResult(BaseModel):
    recommended: bool
    reasons: ReviewReasons


class AnalysisResult(BaseModel):
    category: CategoryResult
    priority: PriorityResult
    sentiment: SentimentResult
    human_review: ReviewResult


class RoutingResult(BaseModel):
    suggested_department: str | None
    recommended_queue: str
    priority: Priority
    expedited: bool
    draft_eligible: bool
    escalation_recommended: bool
    reasons: list[str]


class AnalysisResponse(BaseModel):
    analysis: AnalysisResult
    routing: RoutingResult


class KnowledgeReference(BaseModel):
    article_id: str
    title: str
    status: Literal["demonstration", "reviewed"]
    relevance: float


class Escalation(BaseModel):
    recommended: bool
    queue: str
    reasons: list[str]


class ResolutionResult(BaseModel):
    status: Literal[
        "offline_draft", "generated_draft", "manual_review",
        "provider_unavailable", "invalid_model_output",
    ]
    customer_response: str | None
    troubleshooting_steps: list[str]
    internal_agent_notes: list[str]
    supporting_knowledge_references: list[KnowledgeReference]
    retrieved_knowledge_references: list[KnowledgeReference]
    human_review_required: bool
    escalation_recommendation: Escalation
    error: str | None = None


class ResolveResponse(AnalysisResponse):
    resolution: ResolutionResult


class BatchRow(BaseModel):
    row_number: int
    ticket_id: str | None = None
    result: AnalysisResponse | None = None
    error: str | None = None


class BatchResponse(BaseModel):
    total: int
    succeeded: int
    failed: int
    rows: list[BatchRow]


class HealthResponse(BaseModel):
    status: Literal["ready", "unavailable"]
    model_loaded: bool
    metrics_available: bool
    llm_enabled: bool


class CategoryOption(BaseModel):
    label: str
    department: str | None


class CategoriesResponse(BaseModel):
    categories: list[CategoryOption]


class ClassMetrics(BaseModel):
    precision: float
    recall: float
    f1: float
    support: int


class ModelScores(BaseModel):
    accuracy: float
    macro_precision: float
    macro_recall: float
    macro_f1: float
    per_category: dict[str, ClassMetrics]
    confusion_matrix: list[list[int]]


class IndependentTest(BaseModel):
    performed: bool
    reason: str


class LabelConflict(BaseModel):
    exact_body_rows: int
    template_rows: int
    validation_group_rows: int


class DatasetQuality(BaseModel):
    source_records: int
    distinct_raw_bodies: int
    exact_body_repeat_rows: int
    distinct_templates: int
    validation_groups: int
    rows_marked_for_label_review: int
    label_conflicts: dict[str, LabelConflict]


class MetricsResponse(BaseModel):
    protocol: str
    evaluated_templates: int
    evaluated_groups: int
    outer_fold_count: int
    categories: list[str]
    selected_model: str
    models: dict[str, ModelScores]
    independent_test: IndependentTest
    source_workbook: str
    dataset_quality: DatasetQuality


    @model_validator(mode="after")
    def validate_benchmark_dimensions(self):
        labels = set(self.categories)
        size = len(self.categories)
        if not size or size != len(labels) or self.selected_model not in self.models:
            raise ValueError("The benchmark categories or selected model are inconsistent.")
        for scores in self.models.values():
            if set(scores.per_category) != labels or len(scores.confusion_matrix) != size:
                raise ValueError("Benchmark scores do not match the category list.")
            if any(len(row) != size or any(value < 0 for value in row) for row in scores.confusion_matrix):
                raise ValueError("The benchmark confusion matrix is invalid.")
        return self
