"""Checklist parsing: YAML is the canonical format, Markdown a convenience.

A checklist is data, not code — the whole point of the product is that a user
drops in their own regulations file and gets a new agent behaviour without a
deploy. YAML is parsed with the stdlib subset we need so the app has no extra
dependency, but `pyyaml` is used when available.
"""

from __future__ import annotations

import re

from .schemas import Checklist, ChecklistRule, CheckKind

_ID_IN_TEXT = re.compile(r"^([A-Z]{2,6}-\d{1,3})")


def _coerce_rule(raw: dict, index: int) -> ChecklistRule:
    rid = str(raw.get("id") or "").strip().upper()
    if not rid:
        rid = f"GEN-{index + 1}"
    kind = str(raw.get("kind") or "semantic").strip().lower()
    keywords = raw.get("keywords") or []
    if isinstance(keywords, str):
        keywords = [k.strip() for k in keywords.split(",") if k.strip()]
    return ChecklistRule(
        id=rid,
        title=str(raw.get("title") or rid).strip(),
        requirement=str(raw.get("requirement") or raw.get("text") or "").strip(),
        kind=CheckKind.RULE if kind == "rule" else CheckKind.SEMANTIC,
        rule=(str(raw["rule"]).strip() if raw.get("rule") else None),
        keywords=tuple(str(k) for k in keywords),
        severity=str(raw.get("severity") or "major").strip().lower(),
        source_ref=str(raw.get("source_ref") or raw.get("source") or "checklist"),
    )


def _parse_yaml(text: str) -> dict:
    try:
        import yaml  # type: ignore

        return yaml.safe_load(text)
    except ImportError:
        return _parse_yaml_lite(text)


def _parse_yaml_lite(text: str) -> dict:
    """Minimal block-YAML reader: enough for id/title/rule lists."""
    root: dict = {}
    rules: list[dict] = []
    current: dict | None = None
    in_rules = False

    for raw_line in text.splitlines():
        if not raw_line.strip() or raw_line.lstrip().startswith("#"):
            continue
        indent = len(raw_line) - len(raw_line.lstrip())
        line = raw_line.strip()

        if indent == 0:
            key, _, value = line.partition(":")
            key, value = key.strip(), value.strip().strip("'\"")
            if key == "rules":
                in_rules, current = True, None
            else:
                root[key] = value
                in_rules = False
            continue

        if not in_rules:
            continue
        if line.startswith("- "):
            current = {}
            rules.append(current)
            line = line[2:].strip()
            if not line:
                continue
        if current is None:
            continue
        key, _, value = line.partition(":")
        value = value.strip()
        if value.startswith("[") and value.endswith("]"):
            value = [v.strip().strip("'\"") for v in value[1:-1].split(",") if v.strip()]
        elif "," in value and key.strip() == "keywords":
            value = [v.strip().strip("'\"") for v in value.split(",") if v.strip()]
        else:
            value = value.strip("'\"")
        current[key.strip()] = value

    root["rules"] = rules
    return root


def _parse_markdown(text: str) -> dict:
    """Headings plus `- [ ]` bullets become rules; identifiers come from H2s."""
    root: dict = {}
    for line in text.splitlines():
        if line.startswith("# ") and "title" not in root:
            root["title"] = line[2:].strip()
        if line.startswith(("- id:", "checklist_id:")):
            root["id"] = line.split(":", 1)[1].strip()

    rules: list[dict] = []
    current_id: str | None = None
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("## "):
            head = stripped[3:].strip()
            match = _ID_IN_TEXT.match(head)
            if match:
                current_id = match.group(1)
                rules.append(
                    {
                        "id": current_id,
                        "title": head[match.end() :].lstrip(" .—-") or current_id,
                        "requirement": "",
                        "kind": "semantic",
                    }
                )
        elif current_id and stripped.startswith(("- ", "* ", "Требование:")):
            body = stripped.lstrip("-* ").strip()
            if not rules[-1]["requirement"]:
                rules[-1]["requirement"] = body
            else:
                rules[-1]["requirement"] += " " + body
    root["rules"] = rules
    return root


def parse_checklist(text: str, fallback_id: str = "custom") -> Checklist:
    stripped = text.lstrip()
    raw = _parse_markdown(text) if stripped.startswith("#") else _parse_yaml(text)
    if not isinstance(raw, dict):
        raise ValueError("checklist root must be a mapping")

    rules_raw = raw.get("rules") or []
    if not rules_raw:
        raise ValueError("checklist has no rules")
    rules = tuple(
        _coerce_rule(r, i) for i, r in enumerate(rules_raw) if isinstance(r, dict)
    )
    if not rules:
        raise ValueError("checklist rules are malformed")

    ids = [r.id for r in rules]
    dupes = {i for i in ids if ids.count(i) > 1}
    if dupes:
        raise ValueError(f"duplicate rule ids: {sorted(dupes)}")

    return Checklist(
        id=str(raw.get("id") or fallback_id),
        title=str(raw.get("title") or "Untitled checklist"),
        version=str(raw.get("version") or "1.0"),
        rules=rules,
    )


def parse_checklist_file(path: str, fallback_id: str = "custom") -> Checklist:
    with open(path, encoding="utf-8") as fh:
        return parse_checklist(fh.read(), fallback_id=fallback_id)
