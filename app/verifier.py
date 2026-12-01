"""Verifier: the stage that makes the agent trustworthy.

Two independent checks, and the cheap one runs first:

1. **Evidence check (no model).** Every citation must reference a passage id
   that was actually in the prompt, and the quote must appear in that passage
   after normalisation. This catches the dominant LLM failure mode — a
   plausible-sounding quote that is not in the document — for zero tokens.
2. **Adversarial re-read (model, strong tier).** A second call, with a different
   prompt and the strong model, is asked to *refute* the finding: does the quote
   actually entail the verdict? Confirm / reject / downgrade / upgrade.

The verifier never sees the analyzer's reasoning text, only its claim and the
source passage, so it cannot be anchored by the first model's argument.
"""

from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor

from .llm import LLMClient, LLMError, SchemaFailure, Usage
from .schemas import (
    Citation,
    Finding,
    Passage,
    StepTrace,
    Verification,
    VerifiedFinding,
)

_NORM = re.compile(r"\s+")


def _norm(text: str) -> str:
    return _NORM.sub(" ", text.replace("ё", "е").replace("Ё", "Е")).strip().lower()


def check_evidence(finding: Finding, passages: dict[str, Passage]) -> tuple[bool, str]:
    """Quote-in-passage check. Returns (ok, note)."""
    if finding.origin == "rule":
        # Deterministic findings are grounded by the function that produced
        # them; there is no model to second-guess.
        return True, "детерминированное правило"
    if not finding.citations:
        # A `pass` with no citation needs no evidence; a violation without one
        # is unverified by definition.
        if finding.verdict == "violation":
            return False, "нарушение заявлено без цитат"
        return True, "цитаты не требуются"

    for cit in finding.citations:
        passage = passages.get(cit.passage_id)
        if passage is None:
            return False, f"ссылка на несуществующий фрагмент {cit.passage_id}"
        if _norm(cit.quote) not in _norm(passage.text):
            return False, f"цитата не найдена во фрагменте {cit.passage_id}"
    return True, f"проверено цитат: {len(finding.citations)}"


VERIFIER_SYSTEM = (
    "Ты — строгий рецензент. Тебе дают утверждение аудитора и исходный фрагмент "
    "документа. Твоя задача — попытаться ОПРОВЕРГНУТЬ утверждение. "
    "Если цитата действительно подтверждает вердикт — decision=\"confirm\". "
    "Если цитата не подтверждает или утверждение преувеличено — "
    "decision=\"reject\" (вердикт неверен) или \"downgrade\" (верен, но "
    "преувеличен). Если нарушение очевиднее, чем заявлено — \"upgrade\". "
    "Отвечай только JSON."
)

VERIFIER_SCHEMA = """{
  "rule_id": "id требования",
  "decision": "confirm | reject | downgrade | upgrade",
  "reason": "обоснование до 400 символов",
  "confidence": 0.0
}"""


def _verify_one(
    finding: Finding,
    passages: dict[str, Passage],
    client: LLMClient,
) -> tuple[Verification | None, Usage | None, StepTrace]:
    evidence = "\n\n".join(
        f"<<<{cid}>>>\n{passages[cid].text}"
        for cid in {c.passage_id for c in finding.citations}
        if cid in passages
    )
    quotes = "\n".join(f"- [{c.passage_id}] «{c.quote}»" for c in finding.citations)
    user = (
        f"Требование: {finding.rule_id}\n"
        f"Вердикт аудитора: {finding.verdict}\n"
        f"Утверждение: {finding.summary}\n"
        f"Пояснение: {finding.detail}\n"
        f"Цитаты, на которые ссылается аудитор:\n{quotes or '(нет)'}\n\n"
        f"Исходные фрагменты:\n{evidence or '(нет)'}\n\n"
        f"Верни JSON:\n{VERIFIER_SCHEMA}"
    )

    stub = {
        "rule_id": finding.rule_id,
        "decision": "confirm",
        "reason": "офлайн-режим: без перепроверки моделью",
        "confidence": 0.0,
    }
    try:
        verdict, usage = client.complete_json(
            tier="deep",
            system=VERIFIER_SYSTEM,
            user=user,
            schema=Verification,
            max_tokens=500,
            offline_value=stub,
        )
    except (SchemaFailure, LLMError) as exc:
        return (
            None,
            None,
            StepTrace(
                step=f"verify {finding.rule_id}",
                stage="verify",
                status="failed",
                detail=str(exc)[:200],
            ),
        )
    trace = StepTrace(
        step=f"verify {finding.rule_id}",
        stage="verify",
        status="retried" if usage.attempts > 1 else "ok",
        model=usage.model,
        duration_ms=usage.duration_ms,
        prompt_tokens=usage.prompt_tokens,
        completion_tokens=usage.completion_tokens,
        cost_usd=round(usage.cost_usd, 6),
        cache_hit=usage.cache_hit,
        detail=verdict.decision,
    )
    return verdict, usage, trace


def run_verifier(
    findings: list[Finding],
    passages: dict[str, Passage],
    client: LLMClient,
    workers: int = 4,
) -> tuple[list[VerifiedFinding], list[StepTrace]]:
    traces: list[StepTrace] = []
    verified: list[VerifiedFinding] = []

    # Stage 1: free, deterministic evidence gate.
    gated: list[tuple[Finding, bool, str]] = []
    for finding in findings:
        ok, note = check_evidence(finding, passages)
        gated.append((finding, ok, note))

    # Stage 2: adversarial re-read, only for claims that survived the gate.
    targets = [f for f, ok, _ in gated if ok and f.citations]
    verdicts: dict[str, Verification] = {}
    if targets:
        with ThreadPoolExecutor(max_workers=min(workers, len(targets))) as pool:
            futures = {pool.submit(_verify_one, f, passages, client): f.rule_id for f in targets}
            for future, rule_id in futures.items():
                verdict, _usage, trace = future.result()
                traces.append(trace)
                if verdict is not None:
                    verdicts[rule_id] = verdict

    for finding, ok, note in gated:
        verified.append(
            VerifiedFinding(
                finding=finding,
                verification=verdicts.get(finding.rule_id),
                evidence_ok=ok,
                evidence_note=note,
            )
        )
    return verified, traces
