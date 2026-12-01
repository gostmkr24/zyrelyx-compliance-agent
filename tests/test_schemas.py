"""Schema tests: the contracts must reject what a sloppy model emits."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.schemas import Citation, Finding, Passage, content_hash


def test_valid_finding_round_trips():
    f = Finding(
        rule_id="ABC-01",
        verdict="violation",
        severity="major",
        summary="Нарушение",
        detail="",
        citations=(Citation(passage_id="P001", quote="цитата из текста"),),
        suggestion="исправить",
        confidence=0.7,
    )
    assert f.is_violation
    assert f.origin == "llm"


def test_rule_id_pattern_enforced():
    with pytest.raises(ValidationError):
        Finding(rule_id="nope-1", verdict="pass", summary="aaa")


def test_verdict_must_be_known():
    with pytest.raises(ValidationError):
        Finding(rule_id="AB-1", verdict="maybe", summary="aaa")  # type: ignore[arg-type]


def test_confidence_bounds():
    with pytest.raises(ValidationError):
        Finding(rule_id="AB-1", verdict="pass", summary="aaa", confidence=1.5)


def test_summary_max_length():
    with pytest.raises(ValidationError):
        Finding(rule_id="AB-1", verdict="pass", summary="x" * 241)


def test_quote_whitespace_collapsed():
    cit = Citation(passage_id="P1", quote="  много \n пробелов  ")
    assert cit.quote == "много пробелов"


def test_quote_too_short_rejected():
    with pytest.raises(ValidationError):
        Citation(passage_id="P1", quote="ab")


def test_empty_passage_id_rejected():
    with pytest.raises(ValidationError):
        Citation(passage_id="", quote="нормальная цитата")


def test_finding_can_be_parsed_from_json():
    raw = (
        '{"rule_id":"AB-2","verdict":"pass","severity":"minor","summary":"ок!",'
        '"detail":"","citations":[],"suggestion":"","confidence":0.4}'
    )
    f = Finding.model_validate_json(raw)
    assert f.verdict == "pass"


def test_extra_keys_ignored():
    f = Finding.model_validate({"rule_id": "AB-2", "verdict": "pass", "summary": "aaa", "junk": 1})
    assert f.rule_id == "AB-2"


def test_content_hash_is_stable_and_order_sensitive():
    assert content_hash("a", "b") == content_hash("a", "b")
    assert content_hash("a", "b") != content_hash("b", "a")


def test_passage_snippet_truncates():
    p = Passage(id="P1", text="я" * 400, start=0, end=400)
    assert len(p.snippet) == 300
    assert p.snippet.endswith("...")
