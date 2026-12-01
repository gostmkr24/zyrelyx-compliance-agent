"""Verifier tests — the trust boundary of the whole product.

The verifier must reject a violation whose quote is not in the document, accept
one whose quote is, and never re-check deterministic rule findings.
"""

from __future__ import annotations

import pytest

from app.llm import DiskCache, LLMClient
from app.schemas import Citation, Finding, Passage
from app.verifier import check_evidence, run_verifier

PASSAGES = {
    "P001": Passage(id="P001", text="Каждый рисунок должен иметь подпись. Рисунок 1 — схема.", start=0, end=50),
    "P002": Passage(id="P002", text="Таблица приведена без номера и наименования.", start=50, end=90),
}


def finding(quote: str, pid: str = "P001", verdict: str = "violation", origin: str = "llm") -> Finding:
    return Finding(
        rule_id="ABC-01",
        verdict=verdict,  # type: ignore[arg-type]
        severity="major",
        summary="Проблема найдена",
        detail="",
        citations=(Citation(passage_id=pid, quote=quote),),
        suggestion="",
        confidence=0.8,
        origin=origin,  # type: ignore[arg-type]
    )


def test_quote_present_in_passage_passes():
    ok, note = check_evidence(finding("Каждый рисунок должен иметь подпись."), PASSAGES)
    assert ok is True
    assert "проверено" in note


def test_quote_whitespace_and_case_insensitive():
    ok, _ = check_evidence(finding("каждый   рисунок ДОЛЖЕН иметь подпись."), PASSAGES)
    assert ok is True


def test_yo_is_normalised():
    passages = {"P009": Passage(id="P009", text="Все её выводы верны.", start=0, end=20)}
    ok, _ = check_evidence(finding("Все ее выводы верны.", pid="P009"), passages)
    assert ok is True


def test_hallucinated_quote_is_rejected():
    ok, note = check_evidence(finding("Рисунок 7 оформлен по ГОСТ 2.114."), PASSAGES)
    assert ok is False
    assert "не найдена" in note


def test_unknown_passage_id_is_rejected():
    ok, note = check_evidence(finding("Каждый рисунок", pid="P999"), PASSAGES)
    assert ok is False
    assert "несуществующий" in note


def test_violation_without_citation_is_unverified():
    f = Finding(rule_id="ABC-01", verdict="violation", severity="major",
                summary="Нарушение без цитаты", confidence=0.5)
    ok, note = check_evidence(f, PASSAGES)
    assert ok is False
    assert "без цитат" in note


def test_rule_finding_needs_no_citation():
    f = Finding(rule_id="ABC-01", verdict="violation", severity="major",
                summary="Правило сработало", confidence=0.9, origin="rule")
    ok, note = check_evidence(f, PASSAGES)
    assert ok is True
    assert "детерминированное" in note


def test_evidence_failure_forces_pass_verdict():
    bad = finding("Этой цитаты в документе нет вовсе.")
    verified, _ = run_verifier([bad], PASSAGES, LLMClient(offline=True))
    assert verified[0].evidence_ok is False
    assert verified[0].final_verdict == "pass"


def test_offline_verifier_confirms_and_keeps_violation(tmp_path):
    good = finding("Таблица приведена без номера и наименования.", pid="P002")
    verified, traces = run_verifier([good], PASSAGES, LLMClient(offline=True, cache=DiskCache(str(tmp_path))))
    assert verified[0].final_verdict == "violation"
    assert verified[0].verification is not None
    assert traces and traces[0].stage == "verify"


def test_rule_findings_are_not_sent_to_the_model(tmp_path):
    rule_finding = finding("xyz", origin="rule")
    rule_finding = rule_finding.model_copy(update={"citations": ()})
    verified, traces = run_verifier([rule_finding], PASSAGES, LLMClient(offline=True, cache=DiskCache(str(tmp_path))))
    assert verified[0].final_verdict == "violation"
    assert traces == []
