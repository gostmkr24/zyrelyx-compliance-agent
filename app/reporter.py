"""Reporter: markdown + docx output, driven entirely by VerifiedFinding.

The report is a rendering of data that already exists; it makes no judgements.
That separation is why the report can never disagree with the UI.
"""

from __future__ import annotations

import os
from datetime import datetime, timezone

from .schemas import RunResult, VerifiedFinding

SEVERITY_ORDER = {"critical": 0, "major": 1, "minor": 2}
SEVERITY_LABEL = {"critical": "Критично", "major": "Существенно", "minor": "Незначительно"}
DECISION_LABEL = {
    "confirm": "подтверждено",
    "reject": "отклонено перепроверкой",
    "downgrade": "понижено",
    "upgrade": "повышено",
}


def _sorted_violations(result: RunResult) -> list[VerifiedFinding]:
    return sorted(
        result.violations,
        key=lambda v: (SEVERITY_ORDER.get(v.finding.severity, 9), v.finding.rule_id),
    )


def _fmt_money(value: float) -> str:
    return f"${value:.4f}"


def render_markdown(result: RunResult) -> str:
    violations = _sorted_violations(result)
    total = len([f for f in result.findings if f.final_verdict in ("pass", "violation")])
    passed = sum(1 for f in result.findings if f.final_verdict == "pass")
    rejected = sum(
        1
        for f in result.findings
        if f.verification is not None and f.verification.decision == "reject"
    )
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    lines: list[str] = [
        "# Отчёт о соответствии документа",
        "",
        f"- **Документ:** `{result.document_id}`",
        f"- **Чек-лист:** `{result.checklist_id}`",
        f"- **Прогон:** `{result.run_id}` · {ts}",
        f"- **Соответствие:** {result.compliance_rate * 100:.0f}% ({passed} из {total} проверок)",
        f"- **Нарушений:** {len(violations)} · отклонено перепроверкой: {rejected}",
        "",
        "## Сводка",
        "",
        "| Показатель | Значение |",
        "|---|---|",
        f"| Проверено правил | {total} |",
        f"| Нарушений | {len(violations)} |",
        f"| Шагов агента | {len(result.traces)} |",
        f"| LLM-вызовов | {result.stats.llm_calls} |",
        f"| Токенов (вход/выход) | {result.stats.prompt_tokens} / {result.stats.completion_tokens} |",
        f"| Стоимость прогона | {_fmt_money(result.stats.cost_usd)} |",
        f"| Длительность | {result.stats.duration_ms} мс |",
        "",
        "## Нарушения",
        "",
    ]

    if not violations:
        lines.append("Нарушений не обнаружено.")
    for i, vf in enumerate(violations, 1):
        f = vf.finding
        lines += [
            f"### {i}. {f.rule_id} — {f.summary}",
            "",
            f"*{SEVERITY_LABEL.get(f.severity, f.severity)} · уверенность {f.confidence:.0%}*",
            "",
        ]
        if f.detail:
            lines += [f.detail, ""]
        for cit in f.citations:
            lines += [f"> «{cit.quote}»", "", f"<sub>фрагмент `{cit.passage_id}`</sub>", ""]
        if vf.verification:
            lines += [
                f"**Перепроверка:** {DECISION_LABEL.get(vf.verification.decision, vf.verification.decision)} "
                f"— {vf.verification.reason}",
                "",
            ]
        if f.suggestion:
            lines += [f"**Что сделать:** {f.suggestion}", ""]

    lines += ["## Все проверки", "", "| Правило | Вердикт | Перепроверка |", "|---|---|---|"]
    for vf in result.findings:
        decision = DECISION_LABEL.get(
            vf.verification.decision if vf.verification else "", "—"
        )
        mark = {"pass": "✅", "violation": "❌", "unclear": "⚠️"}.get(vf.final_verdict, "•")
        lines.append(f"| {vf.finding.rule_id} | {mark} {vf.final_verdict} | {decision} |")

    lines += [
        "",
        "## Трассировка шагов",
        "",
        "| # | Шаг | Стадия | Модель | мс | Токены | $ |",
        "|---|---|---|---|---|---|---|",
    ]
    for i, t in enumerate(result.traces, 1):
        tokens = f"{t.prompt_tokens}/{t.completion_tokens}" if t.prompt_tokens else "—"
        cost = _fmt_money(t.cost_usd) if t.cost_usd else "—"
        lines.append(
            f"| {i} | {t.step} | {t.stage} | {t.model or '—'} | {t.duration_ms} | {tokens} | {cost} |"
        )

    if result.plan.skipped:
        lines += ["", "## Пропущено планировщиком", ""]
        lines += [f"- {s}" for s in result.plan.skipped]

    lines += [
        "",
        "---",
        "",
        "_Отчёт сформирован агентом Zyrelyx Compliance Agent. Каждое нарушение "
        "сопровождено цитатой, проверенной на вхождение в исходный текст._",
    ]
    return "\n".join(lines)


def write_docx(result: RunResult, path: str) -> str:
    from docx import Document
    from docx.shared import Pt

    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(11)

    doc.add_heading("Отчёт о соответствии документа", level=0)
    meta = doc.add_paragraph()
    meta.add_run(f"Документ: {result.document_id}\n").bold = True
    meta.add_run(f"Чек-лист: {result.checklist_id}\n")
    meta.add_run(f"Соответствие: {result.compliance_rate * 100:.0f}%\n")
    meta.add_run(f"Стоимость прогона: {_fmt_money(result.stats.cost_usd)}")

    violations = _sorted_violations(result)
    doc.add_heading(f"Нарушения ({len(violations)})", level=1)
    if not violations:
        doc.add_paragraph("Нарушений не обнаружено.")
    for i, vf in enumerate(violations, 1):
        f = vf.finding
        doc.add_heading(f"{i}. {f.rule_id} — {f.summary}", level=2)
        p = doc.add_paragraph()
        p.add_run(f"{SEVERITY_LABEL.get(f.severity, f.severity)} · уверенность {f.confidence:.0%}").italic = True
        if f.detail:
            doc.add_paragraph(f.detail)
        for cit in f.citations:
            q = doc.add_paragraph(f"«{cit.quote}»")
            q.paragraph_format.left_indent = Pt(24)
            q.runs[0].italic = True
            doc.add_paragraph(f"фрагмент {cit.passage_id}").runs[0].font.size = Pt(8)
        if vf.verification:
            doc.add_paragraph(
                f"Перепроверка: {DECISION_LABEL.get(vf.verification.decision, vf.verification.decision)}"
                f" — {vf.verification.reason}"
            )
        if f.suggestion:
            doc.add_paragraph(f"Что сделать: {f.suggestion}")

    doc.add_heading("Все проверки", level=1)
    table = doc.add_table(rows=1, cols=3)
    table.style = "Light Grid Accent 1"
    hdr = table.rows[0].cells
    hdr[0].text, hdr[1].text, hdr[2].text = "Правило", "Вердикт", "Перепроверка"
    for vf in result.findings:
        row = table.add_row().cells
        row[0].text = vf.finding.rule_id
        row[1].text = {"pass": "OK", "violation": "НАРУШЕНИЕ", "unclear": "неясно"}.get(
            vf.final_verdict, vf.final_verdict
        )
        row[2].text = DECISION_LABEL.get(
            vf.verification.decision if vf.verification else "", "—"
        )

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    doc.save(path)
    return path
