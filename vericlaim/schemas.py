from datetime import date, datetime, timezone
from enum import StrEnum
from typing import Annotated, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, JsonValue, StringConstraints, model_validator

ShortText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=160)]
Narrative = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=5000)]
EvidenceId = Annotated[str, StringConstraints(pattern=r"^ev-[a-z0-9-]+$")]
Confidence = Annotated[float, Field(ge=0, le=1)]
Money = Annotated[float, Field(ge=0, le=100_000_000, allow_inf_nan=False)]


class DecisionCode(StrEnum):
    COVERED = "covered"
    NOT_COVERED = "not_covered"
    HUMAN_REVIEW = "human_review"


class Role(StrEnum):
    CONTRACT = "contract"
    ESTIMATE = "estimate"
    REPORT = "accident_report"
    PHOTO = "photo"
    FORM = "form"
    OTHER = "other"


class ClaimForm(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    policy_id: ShortText | None = None
    insured_name: ShortText | None = None
    plate: ShortText | None = None
    make: ShortText | None = None
    model: ShortText | None = None
    incident_date: date | None = None
    declaration_date: date | None = None
    incident_type: ShortText | None = None
    location: ShortText | None = None
    description: Narrative | None = None
    declared_damage: list[ShortText] = Field(default_factory=list, max_length=30)
    estimated_amount_eur: Money | None = None


class Policy(BaseModel):
    model_config = ConfigDict(extra="forbid")

    policy_id: ShortText
    product: ShortText | None = None
    effective_from: date | None = None
    effective_to: date | None = None
    coverage: list[ShortText] = Field(default_factory=list, max_length=30)
    deductible_eur: Money | None = None
    limit_eur: Money | None = None
    declaration_days: int | None = Field(None, ge=0, le=3650)
    exclusions: list[ShortText] = Field(default_factory=list, max_length=30)
    special_conditions: list[ShortText] = Field(default_factory=list, max_length=30)


class Estimate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    amount_eur: Money | None = None
    quote_date: date | None = None
    plate: ShortText | None = None
    make: ShortText | None = None
    model: ShortText | None = None
    declared_damage: list[ShortText] = Field(default_factory=list, max_length=30)


class Evidence(BaseModel):
    evidence_id: EvidenceId = Field(default_factory=lambda: f"ev-{uuid4().hex}")
    claim_id: str
    source_type: Literal["form", "image", "pdf", "audio", "contract"]
    source_ref: str
    claim: str
    confidence: Confidence
    kind: str
    agent: str
    source_file: str
    location: str
    value: JsonValue
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    attributes: dict = Field(default_factory=dict)
    status: Literal["validated"] = "validated"


class Signal(BaseModel):
    rule_id: str
    description: str
    severity: Literal["moderate", "high", "critical"]
    weight: int = Field(ge=0, le=100)
    evidence_ids: list[EvidenceId] = Field(min_length=1)
    justification: str


class Fraud(BaseModel):
    score: Confidence = 0
    score_100: int = Field(0, ge=0, le=100)
    risk: Literal["low", "moderate", "high", "unknown"] = "low"
    signals: list[str] = Field(default_factory=list)
    indicators: list[Signal] = Field(default_factory=list)


class Consistency(BaseModel):
    status: Literal["consistent", "ambiguous", "inconsistent"] = "consistent"
    issues: list[str] = Field(default_factory=list)
    findings: list[Signal] = Field(default_factory=list)


class EvidenceStore(BaseModel):
    claim_id: str
    domain: Literal["auto"] = "auto"
    evidences: list[Evidence] = Field(default_factory=list)
    fraud: Fraud = Field(default_factory=Fraud)
    consistency: Consistency = Field(default_factory=Consistency)

    @model_validator(mode="after")
    def check_scope(self) -> "EvidenceStore":
        ids = {item.evidence_id for item in self.evidences}
        if len(ids) != len(self.evidences) or any(item.claim_id != self.claim_id for item in self.evidences):
            raise ValueError("EvidenceStore invalide")
        if any(item.attributes.get("origin_id") not in ids for item in self.evidences if "origin_id" in item.attributes):
            raise ValueError("citation_invalid")
        for item in (*self.fraud.indicators, *self.consistency.findings):
            self.validate_refs(item.evidence_ids)
        return self

    def add(self, *items: Evidence) -> None:
        ids = {item.evidence_id for item in self.evidences}
        for item in items:
            if item.claim_id != self.claim_id or item.evidence_id in ids:
                raise ValueError("EvidenceStore invalide")
            ids.add(item.evidence_id)
        self.evidences.extend(items)

    def find(self, kind: str) -> list[Evidence]:
        return [item for item in self.evidences if item.kind == kind]

    def get(self, evidence_id: str) -> Evidence:
        return next(item for item in self.evidences if item.evidence_id == evidence_id)

    def validate_refs(self, ids: list[str]) -> None:
        if set(ids) - {item.evidence_id for item in self.evidences}:
            raise ValueError("citation_invalid")


class Reason(BaseModel):
    code: str
    text: str
    evidence_ids: list[EvidenceId] = Field(min_length=1)


class Decision(BaseModel):
    claim_id: str
    decision: DecisionCode
    route: Literal["automatic", "human_review", "fraud_review"]
    fraud_score: Confidence
    eligible_amount_eur: Money | None = None
    citations: list[EvidenceId] = Field(min_length=1)
    clause_ids: list[str] = Field(default_factory=list)
    confidence: Confidence
    needs_human_review: bool
    reasons: list[Reason]
    actions: list[str] = Field(default_factory=list)
    explanation: str = ""


class Review(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reviewer: ShortText
    decision: DecisionCode
    comment: Narrative
    evidence_ids: list[EvidenceId] = Field(min_length=1, max_length=100)
