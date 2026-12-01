"""Typed contracts for every stage of the pipeline.

Every payload that crosses an agent boundary is a Pydantic model, and every
model that an LLM must emit has a `json_schema()` companion used both as the
prompt contract and as the validator. A stage that returns something the schema
rejects is retried, never coerced.
"""

from __future__ import annotations

import hashlib
from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

# --------------------------------------------------------------------------- #
# Checklist / retrieval
# --------------------------------------------------------------------------- #


class CheckKind(str, Enum):
    """How a rule is adjudicated.

    RULE   - a deterministic function can decide it (no LLM, no tokens, no cost)
    SEMANTIC - the rule needs reading comprehension -> analyzer LLM
    """

    RULE = "rule"
    SEMANTIC = "semantic"


class ChecklistRule(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str = Field(pattern=r"^[A-Z]{2,6}-\d{1,3}$")
    title: str
    requirement: str
    kind: CheckKind = CheckKind.SEMANTIC
    # Deterministic predicate id, resolved in app.rules.REGISTRY
    rule: str | None = None
    # Keywords used by the retriever to pull candidate passages
    keywords: tuple[str, ...] = ()
    severity: Literal["critical", "major", "minor"] = "major"
    source_ref: str = "checklist"


class Checklist(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    title: str
    version: str = "1.0"
    rules: tuple[ChecklistRule, ...]

    def by_id(self, rule_id: str) -> ChecklistRule:
        for rule in self.rules:
            if rule.id == rule_id:
                return rule
        raise KeyError(rule_id)


class Passage(BaseModel):
    """A retrievable unit of the analysed document."""

    model_config = ConfigDict(frozen=True)

    id: str
    text: str
    start: int
    end: int
    heading: str | None = None
    score: float = 0.0

    @property
    def snippet(self) -> str:
        return self.text if len(self.text) <= 300 else self.text[:297] + "..."


# --------------------------------------------------------------------------- #
# Planner
# --------------------------------------------------------------------------- #


class PlanStep(BaseModel):
    model_config = ConfigDict(frozen=True)

    rule_id: str
    title: str
    kind: CheckKind
    severity: str
    # Passage ids the analyzer will be shown; empty for RULE steps.
    evidence_ids: tuple[str, ...] = ()
    # Cheap model for first pass, strong model for ambiguous rules.
    tier: Literal["draft", "deep"] = "draft"


class Plan(BaseModel):
    """Planner output: which rules run, in what order, on which evidence."""

    model_config = ConfigDict(frozen=True)

    checklist_id: str
    document_id: str
    steps: tuple[PlanStep, ...]
    skipped: tuple[str, ...] = ()

    @property
    def rule_steps(self) -> tuple[PlanStep, ...]:
        return tuple(s for s in self.steps if s.kind is CheckKind.RULE)

    @property
    def semantic_steps(self) -> tuple[PlanStep, ...]:
        return tuple(s for s in self.steps if s.kind is CheckKind.SEMANTIC)


# --------------------------------------------------------------------------- #
# Analyzer
# --------------------------------------------------------------------------- #


class Citation(BaseModel):
    """A claim must point at a passage id AND quote it. Both are verified."""

    model_config = ConfigDict(frozen=True)

    passage_id: str = Field(min_length=1)
    quote: str = Field(min_length=3, max_length=400)

    @field_validator("quote")
    @classmethod
    def _no_whitespace_noise(cls, v: str) -> str:
        return " ".join(v.split())


class Finding(BaseModel):
    """A single structured violation. This is the LLM's only output contract."""

    model_config = ConfigDict(frozen=True)

    rule_id: str = Field(pattern=r"^[A-Z]{2,6}-\d{1,3}$")
    verdict: Literal["pass", "violation", "unclear"]
    severity: Literal["critical", "major", "minor"] = "major"
    summary: str = Field(min_length=3, max_length=240)
    detail: str = Field(default="", max_length=1200)
    citations: tuple[Citation, ...] = ()
    suggestion: str = Field(default="", max_length=600)
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    # "rule" findings come from the deterministic engine and are grounded by
    # construction: they need no citation gate and no model re-read.
    origin: Literal["rule", "llm"] = "llm"

    @property
    def is_violation(self) -> bool:
        return self.verdict == "violation"


# --------------------------------------------------------------------------- #
# Verifier
# --------------------------------------------------------------------------- #


class Verification(BaseModel):
    """Verifier verdict for one finding. Rejects are learned from, silently."""

    model_config = ConfigDict(frozen=True)

    rule_id: str = Field(pattern=r"^[A-Z]{2,6}-\d{1,3}$")
    decision: Literal["confirm", "reject", "downgrade", "upgrade"]
    reason: str = Field(default="", max_length=400)
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)


class VerifiedFinding(BaseModel):
    """Finding + how it survived verification."""

    model_config = ConfigDict(frozen=True)

    finding: Finding
    verification: Verification | None = None
    evidence_ok: bool = True
    evidence_note: str = ""

    @property
    def final_verdict(self) -> str:
        if not self.evidence_ok:
            return "pass"
        if self.verification is None:
            return self.finding.verdict
        if self.verification.decision == "reject":
            return "pass"
        if self.finding.verdict == "violation":
            return "violation"
        return self.finding.verdict

    @property
    def verified_by(self) -> str:
        """Which mechanism produced the final verdict — shown in the report."""
        if self.finding.origin == "rule":
            return "rule-engine"
        if self.verification is None:
            return "analyzer only"
        return f"analyzer + verifier ({self.verification.decision})"


# --------------------------------------------------------------------------- #
# Trace / run result
# --------------------------------------------------------------------------- #


class StepTrace(BaseModel):
    """One observable step. The UI streams these; the video shows them."""

    step: str
    stage: Literal["plan", "retrieve", "analyze", "verify", "report"]
    status: Literal["ok", "retried", "failed", "skipped"] = "ok"
    model: str | None = None
    duration_ms: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    cache_hit: bool = False
    detail: str = ""


class RunStats(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    llm_calls: int = 0
    retries: int = 0
    cache_hits: int = 0
    duration_ms: int = 0


class RunResult(BaseModel):
    run_id: str
    document_id: str
    checklist_id: str
    plan: Plan
    findings: tuple[VerifiedFinding, ...]
    traces: tuple[StepTrace, ...]
    stats: RunStats
    report_markdown: str = ""
    report_docx: str | None = None

    @property
    def violations(self) -> tuple[VerifiedFinding, ...]:
        return tuple(f for f in self.findings if f.final_verdict == "violation")

    @property
    def compliance_rate(self) -> float:
        checked = [f for f in self.findings if f.final_verdict in ("pass", "violation")]
        if not checked:
            return 1.0
        passed = sum(1 for f in checked if f.final_verdict == "pass")
        return passed / len(checked)


def content_hash(*parts: str) -> str:
    h = hashlib.sha256()
    for part in parts:
        h.update(part.encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()[:24]
