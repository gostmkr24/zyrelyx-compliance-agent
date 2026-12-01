"""Deterministic rule registry.

A rule is a pure function ``(document) -> CheckOutcome``. Rules exist so the
cheap, mechanical third of a checklist never reaches a model: no tokens, no
latency, no hallucination surface. The planner picks them up by name and the
analyzer step is skipped entirely for those rules.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable

from .document import ParsedDocument


@dataclass(frozen=True)
class CheckOutcome:
    verdict: str  # "pass" | "violation" | "unclear"
    summary: str
    detail: str = ""
    quote: str = ""
    suggestion: str = ""
    confidence: float = 0.9


def _fail(summary: str, detail: str = "", suggestion: str = "", quote: str = "") -> CheckOutcome:
    return CheckOutcome("violation", summary, detail, quote=quote, suggestion=suggestion)


def _ok(summary: str, detail: str = "") -> CheckOutcome:
    return CheckOutcome("pass", summary, detail)


def has_section_toc(doc: ParsedDocument) -> CheckOutcome:
    head = doc.text[:4000].lower()
    if "содержание" in head or "оглавление" in head:
        return _ok("Раздел «Содержание» присутствует в начале документа.")
    return _fail(
        "Не найден раздел «Содержание».",
        "В первых 4000 символах нет заголовка «Содержание»/«Оглавление».",
        "Добавьте раздел «СОДЕРЖАНИЕ» сразу после титульного листа.",
    )


def has_introduction(doc: ParsedDocument) -> CheckOutcome:
    matches = re.findall(r"(?im)^\s*(?:\d+[.)]\s*)?ВВЕДЕНИЕ\s*$", doc.text)
    if matches:
        return _ok("Раздел «Введение» найден.")
    return _fail(
        "Не найден раздел «Введение».",
        "Регулярное выражение заголовка «ВВЕДЕНИЕ» не дало совпадений.",
        "Оформите введение отдельным заголовком «ВВЕДЕНИЕ» с новой страницы.",
    )


def has_conclusion(doc: ParsedDocument) -> CheckOutcome:
    if re.search(r"(?im)^\s*(?:\d+[.)]\s*)?ЗАКЛЮЧЕНИЕ\s*$", doc.text):
        return _ok("Раздел «Заключение» найден.")
    return _fail(
        "Не найден раздел «Заключение».",
        "Заголовок «ЗАКЛЮЧЕНИЕ» отсутствует.",
        "Добавьте заключение отдельным разделом.",
    )


def has_references(doc: ParsedDocument) -> CheckOutcome:
    if re.search(r"(?im)^\s*(?:\d+[.)]\s*)?СПИСОК\s+(?:ИСПОЛЬЗОВАННЫХ\s+)?(?:ИСТОЧНИКОВ|ЛИТЕРАТУРЫ)", doc.text):
        return _ok("Список источников присутствует.")
    return _fail(
        "Не найден список использованных источников.",
        "Нет заголовка «СПИСОК ИСПОЛЬЗОВАННЫХ ИСТОЧНИКОВ».",
        "Добавьте список источников перед приложениями.",
    )


def references_count(doc: ParsedDocument) -> CheckOutcome:
    """Count numbered reference entries in the references block."""
    match = re.search(
        r"(?is)СПИСОК\s+(?:ИСПОЛЬЗОВАННЫХ\s+)?(?:ИСТОЧНИКОВ|ЛИТЕРАТУРЫ)(.{0,20000}?)(?:\nПРИЛОЖЕНИЕ|\Z)",
        doc.text,
    )
    if not match:
        return CheckOutcome("unclear", "Список источников не найден — подсчёт невозможен.")
    body = match.group(1)
    entries = re.findall(r"(?m)^\s*(\d{1,3})[.)]\s+\S", body)
    n = len(entries)
    if n >= 20:
        return _ok(f"В списке {n} источников (норматив — не менее 20).")
    return _fail(
        f"В списке {n} источников, требуется не менее 20.",
        f"Найдено нумерованных записей: {n}.",
        "Дополните список до 20+ позиций, включая свежие публикации за 3 года.",
    )


def has_appendix(doc: ParsedDocument) -> CheckOutcome:
    if re.search(r"(?im)^\s*ПРИЛОЖЕНИЕ\s*[А-ЯA-Z\d]", doc.text):
        return _ok("Приложения присутствуют.")
    return CheckOutcome("unclear", "Приложения не найдены — допустимо, если не предусмотрены.")


def title_page_fields(doc: ParsedDocument) -> CheckOutcome:
    head = doc.text[:1500]
    required = ["МИНИСТЕРСТВО", "УНИВЕРСИТЕТ", "ТЕМА", "МОСКВА"]
    missing = [r for r in required if r.lower() not in head.lower()]
    if missing:
        return _fail(
            f"На титульном листе не найдены обязательные элементы: {', '.join(missing)}.",
            "Проверены первые 1500 символов документа.",
            "Дополните титульный лист по образцу вуза.",
        )
    return _ok("Ключевые элементы титульного листа на месте.")


def page_numbers_mentioned(doc: ParsedDocument) -> CheckOutcome:
    # Text extraction cannot see running page numbers reliably; report honestly.
    return CheckOutcome(
        "unclear",
        "Нумерация страниц в извлечённом тексте не наблюдается — проверьте вручную.",
        "Обычно задаётся в колонтитуле; извлечение текста её не видит.",
    )


REGISTRY: dict[str, Callable[[ParsedDocument], CheckOutcome]] = {
    "has_section_toc": has_section_toc,
    "has_introduction": has_introduction,
    "has_conclusion": has_conclusion,
    "has_references": has_references,
    "references_count": references_count,
    "has_appendix": has_appendix,
    "title_page_fields": title_page_fields,
    "page_numbers_mentioned": page_numbers_mentioned,
}


def run_rule(name: str, doc: ParsedDocument) -> CheckOutcome:
    fn = REGISTRY.get(name)
    if fn is None:
        raise KeyError(f"unknown rule: {name}")
    return fn(doc)
