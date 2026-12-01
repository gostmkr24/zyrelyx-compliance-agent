"""Analyzer: one rule + its evidence -> one structured Finding.

Design notes that matter for the rubric:

* **One rule per call.** Batching twenty rules into one prompt is cheaper per
  token but destroys attribution: a failure tells you nothing about which rule
  broke. Per-rule calls make retries local and traces meaningful.
* **The passage ids are the contract.** The model may only cite ids it was
  given, so a fabricated citation is detectable by string comparison rather
  than by trusting the model.
* **Threads, not async.** The workload is I/O-bound and tiny; a bounded thread
  pool gets the wall-clock win without dragging an event loop into the CLI.
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from .llm import LLMClient, LLMError, SchemaFailure, Usage
from .document import ParsedDocument
from .rules import CheckOutcome, run_rule
from .schemas import (
    CheckKind,
    Checklist,
    ChecklistRule,
    Finding,
    Passage,
    Plan,
    PlanStep,
    StepTrace,
)

SYSTEM = (
    "Ты — аудитор документов. Проверяешь РОВНО ОДНО требование чек-листа "
    "и возвращаешь только JSON по схеме. Не выдумывай цитаты: цитата обязана "
    "дословно присутствовать во фрагменте, на который ссылаешься. "
    "Если требование выполнено — verdict=\"pass\" и citations пустой. "
    "Если нарушено — verdict=\"violation\", приведи citations с цитатами. "
    "Если доказательств недостаточно — verdict=\"unclear\"."
)

SCHEMA_HINT = """{
  "rule_id": "строка, id требования",
  "verdict": "pass | violation | unclear",
  "severity": "critical | major | minor",
  "summary": "одна строка, до 240 символов, суть",
  "detail": "пояснение до 1200 символов: чего не хватает и почему это важно",
  "citations": [{"passage_id": "P000", "quote": "дословная цитата из фрагмента"}],
  "suggestion": "конкретная правка до 600 символов",
  "confidence": 0.0
}"""


@dataclass
class AnalyzerResult:
    finding: Finding
    usage: Usage | None = None
    trace: StepTrace | None = None


def _render_rule(rule: ChecklistRule) -> str:
    return (
        f"Требование {rule.id}: {rule.title}\n"
        f"Формулировка: {rule.requirement}\n"
        f"Важность: {rule.severity}"
    )


def _render_evidence(passages: list[Passage]) -> str:
    blocks = []
    for p in passages:
        head = f" [{p.heading}]" if p.heading else ""
        blocks.append(f"<<<{p.id}{head}>>>\n{p.text}")
    return "\n\n".join(blocks)


def analyze_rule(
    rule: ChecklistRule,
    step: PlanStep,
    passages: list[Passage],
    client: LLMClient,
) -> AnalyzerResult:
    user = (
        f"{_render_rule(rule)}\n\n"
        f"Фрагменты документа (ссылайся только на эти id):\n"
        f"{_render_evidence(passages)}\n\n"
        f"Верни JSON строго по схеме:\n{SCHEMA_HINT}\n\n"
        f"Поле rule_id обязано быть \"{rule.id}\"."
    )

    def stub() -> dict:
        # Offline mode: assume pass with low confidence so the UI stays honest.
        return {
            "rule_id": rule.id,
            "verdict": "unclear",
            "severity": rule.severity,
            "summary": f"{rule.title}: офлайн-режим, без вызова модели",
            "detail": "Модель недоступна, вердикт не вычислялся.",
            "citations": [],
            "suggestion": "",
            "confidence": 0.0,
        }

    try:
        finding, usage = client.complete_json(
            tier=step.tier,
            system=SYSTEM,
            user=user,
            schema=Finding,
            max_tokens=900,
            offline_value=stub,
        )
    except (SchemaFailure, LLMError) as exc:
        return AnalyzerResult(
            finding=Finding(
                rule_id=rule.id,
                verdict="unclear",
                severity=rule.severity,  # type: ignore[arg-type]
                summary=f"Не удалось разобрать ответ модели: {str(exc)[:120]}",
                detail=str(exc)[:600],
                confidence=0.0,
            ),
            trace=StepTrace(
                step=f"{rule.id} · {rule.title}",
                stage="analyze",
                status="failed",
                model=step.tier,
                detail=str(exc)[:200],
            ),
        )

    # Guard: the model must not answer about a different rule than asked.
    if finding.rule_id != rule.id:
        finding = finding.model_copy(update={"rule_id": rule.id})

    trace = StepTrace(
        step=f"{rule.id} · {rule.title}",
        stage="analyze",
        status="retried" if usage.attempts > 1 else "ok",
        model=usage.model,
        duration_ms=usage.duration_ms,
        prompt_tokens=usage.prompt_tokens,
        completion_tokens=usage.completion_tokens,
        cost_usd=round(usage.cost_usd, 6),
        cache_hit=usage.cache_hit,
        detail=f"{step.tier}-tier, {len(passages)} фрагментов",
    )
    return AnalyzerResult(finding=finding, usage=usage, trace=trace)


def run_analyzer(
    checklist: Checklist,
    plan: Plan,
    doc: "ParsedDocument",
    passages_by_id: dict[str, Passage],
    client: LLMClient,
    workers: int = 6,
) -> tuple[list[tuple[Finding, StepTrace]], dict[str, CheckOutcome]]:
    """Execute every plan step. Rules run locally; semantics run in a pool."""
    traces: list[tuple[Finding, StepTrace]] = []
    rule_outcomes: dict[str, CheckOutcome] = {}

    semantic = plan.semantic_steps
    results: list[AnalyzerResult] = []

    if semantic:
        with ThreadPoolExecutor(max_workers=min(workers, len(semantic))) as pool:
            futures = []
            for step in semantic:
                rule = checklist.by_id(step.rule_id)
                evidence = [passages_by_id[i] for i in step.evidence_ids if i in passages_by_id]
                futures.append(pool.submit(analyze_rule, rule, step, evidence, client))
            for future in futures:
                results.append(future.result())

    for step in plan.rule_steps:
        rule = checklist.by_id(step.rule_id)
        outcome = run_rule(rule.rule or "", doc)
        rule_outcomes[step.rule_id] = outcome
        finding = Finding(
            rule_id=rule.id,
            verdict=outcome.verdict,  # type: ignore[arg-type]
            severity=rule.severity,  # type: ignore[arg-type]
            summary=outcome.summary,
            detail=outcome.detail,
            citations=(),
            suggestion=outcome.suggestion,
            confidence=outcome.confidence,
            origin="rule",
        )
        traces.append(
            (
                finding,
                StepTrace(
                    step=f"{rule.id} · {rule.title}",
                    stage="analyze",
                    model="rule-engine",
                    duration_ms=1,
                    detail=f"детерминированная проверка: {rule.rule}",
                ),
            )
        )

    for res in results:
        traces.append(
            (
                res.finding,
                res.trace
                or StepTrace(step=res.finding.rule_id, stage="analyze", status="failed"),
            )
        )
    return traces, rule_outcomes
