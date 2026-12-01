"""Checklist parser tests: valid formats, and every way a checklist can be wrong."""

from __future__ import annotations

import pytest

from app.checklist import parse_checklist
from app.schemas import CheckKind

VALID_YAML = """
id: test-list
title: Test checklist
version: "2.0"
rules:
  - id: ABC-01
    title: Rule one
    requirement: Something must hold.
    kind: rule
    rule: has_introduction
    severity: critical
    keywords: [alpha, beta]
  - id: ABC-02
    title: Rule two
    requirement: Something else.
    kind: semantic
    severity: minor
"""


def test_parses_yaml_with_both_kinds():
    checklist = parse_checklist(VALID_YAML)
    assert checklist.id == "test-list"
    assert checklist.version == "2.0"
    assert len(checklist.rules) == 2
    assert checklist.rules[0].kind is CheckKind.RULE
    assert checklist.rules[0].rule == "has_introduction"
    assert checklist.rules[0].severity == "critical"
    assert checklist.rules[1].kind is CheckKind.SEMANTIC
    assert checklist.by_id("ABC-02").title == "Rule two"


def test_keywords_string_is_split_into_tuple():
    checklist = parse_checklist(
        "id: x\nrules:\n  - id: AA-1\n    requirement: r\n    keywords: one, two\n    kind: semantic\n"
    )
    assert checklist.rules[0].keywords == ("one", "two")


def test_parses_markdown_checklist():
    md = """
# MD checklist
## ABC-01 First rule
- Requirement body here.

## ABC-02 Second rule
- Another body.
"""
    checklist = parse_checklist(md)
    assert [r.id for r in checklist.rules] == ["ABC-01", "ABC-02"]
    assert checklist.rules[0].requirement == "Requirement body here."


def test_missing_rules_raises():
    with pytest.raises(ValueError, match="no rules"):
        parse_checklist("id: empty\ntitle: Nothing\n")


def test_duplicate_ids_raise():
    text = (
        "id: d\nrules:\n"
        "  - id: DUP-1\n    requirement: a\n    kind: semantic\n"
        "  - id: DUP-1\n    requirement: b\n    kind: semantic\n"
    )
    with pytest.raises(ValueError, match="duplicate rule ids"):
        parse_checklist(text)


def test_bad_id_pattern_is_rejected():
    with pytest.raises(Exception):
        parse_checklist("id: b\nrules:\n  - id: lowercase-1\n    requirement: a\n")


def test_defaults_applied():
    checklist = parse_checklist("id: d\nrules:\n  - requirement: only body\n")
    rule = checklist.rules[0]
    assert rule.id == "GEN-1"
    assert rule.kind is CheckKind.SEMANTIC
    assert rule.severity == "major"
    assert rule.source_ref == "checklist"
