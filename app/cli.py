"""CLI entry point. ``python -m app.cli check doc.docx -c checklists/...``"""

from __future__ import annotations

import argparse
import json
import os
import sys

from .checklist import parse_checklist_file
from .document import parse_bytes
from .llm import Budget, DiskCache, LLMClient
from .orchestrator import run

DEFAULT_CHECKLIST = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "checklists", "gost-7.32-2017.yaml"
)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="zyrelyx-compliance-agent",
        description="Проверка документа на соответствие чек-листу с цитатами и перепроверкой.",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    check = sub.add_parser("check", help="проверить документ")
    check.add_argument("document", help="путь к .docx / .pdf / .txt / .md")
    check.add_argument("-c", "--checklist", default=DEFAULT_CHECKLIST, help="файл чек-листа (yaml/md)")
    check.add_argument("-o", "--out", default="out", help="каталог для отчётов")
    check.add_argument("--json", action="store_true", help="напечатать результат в JSON")
    check.add_argument("--budget", type=float, default=0.50, help="лимит расходов, USD")
    check.add_argument("--max-calls", type=int, default=80, help="лимит LLM-вызовов")
    check.add_argument("--workers", type=int, default=6, help="параллельных вызовов")
    check.add_argument("--offline", action="store_true", help="без сети: все шаги на заглушках")
    check.add_argument("--no-cache", action="store_true", help="игнорировать кэш")

    rules = sub.add_parser("rules", help="показать правила чек-листа")
    rules.add_argument("-c", "--checklist", default=DEFAULT_CHECKLIST)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.cmd == "rules":
        checklist = parse_checklist_file(args.checklist)
        print(f"{checklist.title} ({checklist.id}) — правил: {len(checklist.rules)}\n")
        for rule in checklist.rules:
            print(f"  {rule.id:8s} {rule.kind.value:9s} {rule.severity:8s} {rule.title}")
        return 0

    path = args.document
    if not os.path.exists(path):
        print(f"файл не найден: {path}", file=sys.stderr)
        return 2
    with open(path, "rb") as fh:
        data = fh.read()

    try:
        doc = parse_bytes(os.path.basename(path), data)
        checklist = parse_checklist_file(args.checklist)
    except ValueError as exc:
        print(f"ошибка разбора: {exc}", file=sys.stderr)
        return 2

    client = LLMClient(
        budget=Budget(max_usd=args.budget, max_calls=args.max_calls),
        cache=DiskCache(".cache") if not args.no_cache else None,
        offline=args.offline,
    )

    print(f"документ : {doc.filename} ({doc.char_count} символов, {doc.word_count} слов)")
    print(f"чек-лист : {checklist.title} — {len(checklist.rules)} правил")
    print(f"модели   : draft={client.base_url} deep" )
    print("")

    def progress(trace) -> None:
        mark = {"ok": "·", "retried": "↻", "failed": "✗", "skipped": "–"}[trace.status]
        print(f"  {mark} [{trace.stage:8s}] {trace.step[:64]:64s} {trace.duration_ms:5d} ms")

    report_md = os.path.join(args.out, f"report-{doc.document_id}.md")
    report_docx = os.path.join(args.out, f"report-{doc.document_id}.docx")

    result = run(
        doc,
        checklist,
        client=client,
        report_path=report_md,
        docx_path=report_docx,
        workers=args.workers,
        on_step=progress,
    )
    client.close()

    if args.json:
        print()
        print(
            json.dumps(
                {
                    "run_id": result.run_id,
                    "document": doc.filename,
                    "document_id": doc.document_id,
                    "compliance_rate": round(result.compliance_rate, 3),
                    "violations": [
                        {
                            "rule_id": v.finding.rule_id,
                            "severity": v.finding.severity,
                            "summary": v.finding.summary,
                            "citations": [
                                {"passage_id": c.passage_id, "quote": c.quote}
                                for c in v.finding.citations
                            ],
                            "verified": v.verification.decision if v.verification else None,
                        }
                        for v in result.violations
                    ],
                    "stats": result.stats.model_dump(),
                },
                ensure_ascii=False,
                indent=2,
            )
        )

    print("")
    print(f"соответствие : {result.compliance_rate * 100:.0f}%")
    print(f"нарушений    : {len(result.violations)}")
    print(f"стоимость    : ${result.stats.cost_usd:.4f} за {result.stats.llm_calls} вызовов")
    print(f"длительность : {result.stats.duration_ms} мс")
    print(f"отчёт        : {report_md}")
    print(f"отчёт (docx) : {report_docx}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
