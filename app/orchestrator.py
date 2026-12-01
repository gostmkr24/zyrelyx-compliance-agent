"""Orchestrator: one function that runs the whole pipeline and returns a RunResult.

This is the only module that knows the order of stages. Each stage is pure with
respect to its inputs, which is what makes the trace trustworthy: a step's
duration is measured around the call, not estimated afterwards.
"""

from __future__ import annotations

import time
import uuid

from .analyzer import run_analyzer
from .document import ParsedDocument
from .llm import Budget, DiskCache, LLMClient
from .planner import make_plan
from .reporter import render_markdown, write_docx
from .retriever import build_retriever
from .schemas import Checklist, RunResult, RunStats, StepTrace
from .verifier import run_verifier


def run(
    doc: ParsedDocument,
    checklist: Checklist,
    client: LLMClient | None = None,
    report_path: str | None = None,
    docx_path: str | None = None,
    workers: int = 6,
    on_step=None,
) -> RunResult:
    """Run plan -> retrieve -> analyze -> verify -> report.

    `on_step(StepTrace)` is called as each stage completes so a web UI can
    stream progress instead of waiting for the whole run.
    """
    started = time.perf_counter()
    client = client or LLMClient(budget=Budget(), cache=DiskCache(".cache"))
    traces: list[StepTrace] = []

    def emit(trace: StepTrace) -> None:
        traces.append(trace)
        if on_step is not None:
            try:
                on_step(trace)
            except Exception:  # noqa: BLE001 - a UI callback must not break a run
                pass

    # 1. Retrieve ---------------------------------------------------------- #
    t0 = time.perf_counter()
    retriever = build_retriever(doc)
    passages = retriever.passages
    passages_by_id = {p.id: p for p in passages}
    emit(
        StepTrace(
            step=f"Нарезка документа: {len(passages)} фрагментов",
            stage="retrieve",
            duration_ms=int((time.perf_counter() - t0) * 1000),
            detail=f"{doc.word_count} слов, {len(doc.headings)} заголовков",
        )
    )

    # 2. Plan -------------------------------------------------------------- #
    t0 = time.perf_counter()
    plan = make_plan(checklist, doc, retriever)
    emit(
        StepTrace(
            step=f"План: {len(plan.steps)} проверок "
            f"({len(plan.rule_steps)} правила, {len(plan.semantic_steps)} смысловых)",
            stage="plan",
            duration_ms=int((time.perf_counter() - t0) * 1000),
            detail=", ".join(f"{s.rule_id}:{s.tier}" for s in plan.semantic_steps[:8]),
        )
    )

    # 3. Analyze ----------------------------------------------------------- #
    findings, _rule_outcomes = run_analyzer(
        checklist, plan, doc, passages_by_id, client, workers=workers
    )
    for finding, trace in findings:
        emit(trace)

    # 4. Verify ------------------------------------------------------------ #
    verified, verify_traces = run_verifier(
        [f for f, _ in findings], passages_by_id, client, workers=max(2, workers // 2)
    )
    for trace in verify_traces:
        emit(trace)

    # 5. Report ------------------------------------------------------------ #
    stats = RunStats(
        llm_calls=client.budget.calls,
        cost_usd=round(client.budget.spent_usd, 6),
        prompt_tokens=sum(t.prompt_tokens for t in traces),
        completion_tokens=sum(t.completion_tokens for t in traces),
        retries=sum(1 for t in traces if t.status == "retried"),
        cache_hits=sum(1 for t in traces if t.cache_hit),
    )

    result = RunResult(
        run_id=uuid.uuid4().hex[:10],
        document_id=doc.document_id,
        checklist_id=checklist.id,
        plan=plan,
        findings=tuple(verified),
        traces=tuple(traces),
        stats=stats,
    )

    result = result.model_copy(update={"report_markdown": render_markdown(result)})

    t0 = time.perf_counter()
    if docx_path:
        write_docx(result, docx_path)
        result = result.model_copy(update={"report_docx": docx_path})
    emit(
        StepTrace(
            step="Отчёт собирается",
            stage="report",
            duration_ms=int((time.perf_counter() - t0) * 1000),
            detail=docx_path or report_path or "в памяти",
        )
    )

    stats.duration_ms = int((time.perf_counter() - started) * 1000)
    result = result.model_copy(update={"traces": tuple(traces), "stats": stats})

    # Re-render now that the totals (including this stage's duration) exist.
    result = result.model_copy(update={"report_markdown": render_markdown(result)})
    if report_path:
        with open(report_path, "w", encoding="utf-8") as fh:
            fh.write(result.report_markdown)
        result = result.model_copy(update={"report_docx": docx_path})

    emit(
        StepTrace(
            step="Отчёт собран",
            stage="report",
            duration_ms=0,
            detail=docx_path or report_path or "в памяти",
        )
    )
    stats.duration_ms = int((time.perf_counter() - started) * 1000)
    return result.model_copy(update={"traces": tuple(traces), "stats": stats})
