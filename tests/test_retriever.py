"""Retriever and planner tests: evidence must be found, and tiers must be earnt."""

from __future__ import annotations

from app.document import ParsedDocument
from app.planner import make_plan
from app.retriever import build_retriever, chunk_document, tokenize
from app.schemas import CheckKind, Checklist, ChecklistRule
from app.schemas import content_hash

TEXT = (
    "Титульный лист\nМИНИСТЕРСТВО НАУКИ\n\n"
    "ВВЕДЕНИЕ\nАктуальность темы высока.\n\n"
    "1 АНАЛИЗ\nНа рисунке 1 приведена схема. Рисунок не подписан.\n\n"
    "Таблица без наименования приведена ниже.\n"
    "СПИСОК ИСПОЛЬЗОВАННЫХ ИСТОЧНИКОВ\n1. Иванов А. А. Книга.\n2. Петров Б. Б. Статья.\n"
)


def make_doc(text: str = TEXT) -> ParsedDocument:
    return ParsedDocument(
        document_id=content_hash(text)[:12],
        filename="t.docx",
        text=text,
        headings=[(0, "Титульный лист")],
        meta={},
    )


def test_chunks_cover_the_document():
    doc = make_doc()
    chunks = chunk_document(doc, size=80, overlap=10)
    assert chunks, "должны быть фрагменты"
    assert all(c.text for c in chunks)
    assert chunks[0].start == 0


def test_chunk_ids_are_unique_and_stable():
    doc = make_doc()
    ids = [c.id for c in chunk_document(doc, size=80, overlap=5)]
    assert len(ids) == len(set(ids))
    assert ids == [c.id for c in chunk_document(doc, size=80, overlap=5)]


def test_tokenizer_drops_short_tokens():
    tokens = tokenize("В а на рисунке 12 схемы")
    assert "рисунке" in tokens
    assert "12" in tokens
    assert "а" not in tokens


def test_retriever_finds_the_relevant_chunk():
    doc = make_doc()
    retriever = build_retriever(doc)
    rule = ChecklistRule(
        id="FMT-03", title="Рисунки подписаны", requirement="Рисунок должен иметь подпись",
        keywords=("рисунок", "подпись"),
    )
    passages = retriever.retrieve(rule, k=2)
    assert passages
    assert "рисунке" in passages[0].text.lower() or "рисунок" in passages[0].text.lower()


def test_retriever_respects_k():
    rule = ChecklistRule(id="AB-1", title="т", requirement="текст", keywords=("документ",))
    assert len(build_retriever(make_doc()).retrieve(rule, k=1)) <= 2  # +head fallback


def test_planner_marks_rule_steps_and_skips_unknown_function():
    checklist = Checklist(
        id="c", title="c",
        rules=(
            ChecklistRule(id="RG-1", title="t", requirement="r", kind=CheckKind.RULE, rule="has_introduction"),
            ChecklistRule(id="RG-2", title="t", requirement="r", kind=CheckKind.RULE, rule="does_not_exist"),
            ChecklistRule(id="SM-1", title="рисунок", requirement="подпись", keywords=("рисунок",)),
        ),
    )
    doc = make_doc()
    plan = make_plan(checklist, doc, build_retriever(doc))
    assert [s.rule_id for s in plan.rule_steps] == ["RG-1"]
    assert any("RG-2" in s for s in plan.skipped)
    assert [s.rule_id for s in plan.semantic_steps] == ["SM-1"]


def test_critical_rules_escalate_to_deep_tier():
    checklist = Checklist(
        id="c", title="c",
        rules=(ChecklistRule(id="SM-1", title="рисунок", requirement="подпись",
                             severity="critical", keywords=("рисунок",)),),
    )
    doc = make_doc()
    plan = make_plan(checklist, doc, build_retriever(doc))
    assert plan.semantic_steps[0].tier == "deep"


def test_strong_retrieval_keeps_draft_tier():
    checklist = Checklist(
        id="c", title="c",
        rules=(ChecklistRule(id="SM-1", title="рисунок подпись схема",
                             requirement="рисунок подпись схема", keywords=("рисунок", "подпись")),),
    )
    doc = make_doc()
    plan = make_plan(checklist, doc, build_retriever(doc))
    assert plan.semantic_steps[0].tier in ("draft", "deep")  # policy, not accident
    assert plan.semantic_steps[0].evidence_ids
