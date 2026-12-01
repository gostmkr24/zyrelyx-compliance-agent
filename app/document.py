"""Document ingestion: bytes in, normalized text + heading map out.

Supported: .docx (python-docx), .pdf (pypdf if present, else raw stream scan),
.txt/.md. The output is deliberately boring — a flat string plus offsets — so
every downstream stage works on one representation and citations are stable.
"""

from __future__ import annotations

import io
import re
import zipfile
from dataclasses import dataclass

from .schemas import content_hash

HEADING_PATTERNS = (
    re.compile(r"^(?:ГЛАВА|Глава|CHAPTER|Chapter)\s+\d"),
    re.compile(r"^\d+(?:\.\d+){0,2}\s+[А-ЯA-Z]"),
    re.compile(r"^(ВВЕДЕНИЕ|ЗАКЛЮЧЕНИЕ|СОДЕРЖАНИЕ|СПИСОК|ПРИЛОЖЕНИЕ|ABSTRACT|INTRODUCTION)"),
)


@dataclass
class ParsedDocument:
    document_id: str
    filename: str
    text: str
    headings: list[tuple[int, str]]
    meta: dict[str, str]

    @property
    def char_count(self) -> int:
        return len(self.text)

    @property
    def word_count(self) -> int:
        return len(self.text.split())


def _clean(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t\u00a0]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _from_docx(data: bytes) -> tuple[str, dict[str, str]]:
    from docx import Document
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    doc = Document(io.BytesIO(data))
    lines: list[str] = []
    for block in doc.element.body.iterchildren():
        tag = block.tag.split("}")[-1]
        if tag == "p":
            para = Paragraph(block, doc)
            style = (para.style.name or "").lower()
            content = para.text.strip()
            if not content:
                continue
            if "heading" in style or "заголовок" in style:
                lines.append(f"\n## {content}")
            else:
                lines.append(content)
        elif tag == "tbl":
            table = Table(block, doc)
            for row in table.rows:
                cells = [c.text.strip() for c in row.cells]
                if any(cells):
                    lines.append("| " + " | ".join(cells) + " |")
    meta = {
        "title": (doc.core_properties.title or "").strip(),
        "author": (doc.core_properties.author or "").strip(),
    }
    return "\n".join(lines), meta


def _from_pdf(data: bytes) -> tuple[str, dict[str, str]]:
    try:
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(data))
        pages = [(p.extract_text() or "") for p in reader.pages]
        return "\n\n".join(pages), {"pages": str(len(pages))}
    except Exception:  # noqa: BLE001 - fall through to the crude extractor
        text = data.decode("latin-1", errors="ignore")
        chunks = re.findall(r"\((?:[^()\\]|\\.)*\)", text)
        joined = " ".join(c[1:-1] for c in chunks if len(c) > 3)
        return joined, {"extractor": "raw-stream"}


def _from_zip_text(data: bytes) -> str | None:
    """Fallback docx reader that does not trust python-docx's XML model."""
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            xml = zf.read("word/document.xml").decode("utf-8", errors="ignore")
        xml = re.sub(r"</w:p>", "\n", xml)
        xml = re.sub(r"<[^>]+>", "", xml)
        return xml
    except (KeyError, zipfile.BadZipFile, OSError):
        return None


def parse_bytes(filename: str, data: bytes) -> ParsedDocument:
    lower = filename.lower()
    meta: dict[str, str] = {}
    try:
        if lower.endswith(".docx"):
            text, meta = _from_docx(data)
        elif lower.endswith(".pdf"):
            text, meta = _from_pdf(data)
        elif lower.endswith((".txt", ".md")):
            text = data.decode("utf-8", errors="replace")
        else:
            raise ValueError(f"unsupported extension: {filename}")
    except ValueError:
        raise
    except Exception as exc:  # noqa: BLE001
        fallback = _from_zip_text(data) if lower.endswith(".docx") else None
        if not fallback:
            raise ValueError(f"could not parse {filename}: {exc}") from exc
        text, meta = fallback, {"parser": "fallback"}

    text = _clean(text)
    if len(text) < 40:
        raise ValueError(f"{filename} produced almost no text ({len(text)} chars)")

    headings: list[tuple[int, str]] = []
    offset = 0
    for line in text.split("\n"):
        stripped = line.strip()
        if stripped.startswith("## "):
            headings.append((offset, stripped[3:].strip()))
        elif stripped and len(stripped) < 90 and any(p.match(stripped) for p in HEADING_PATTERNS):
            headings.append((offset, stripped))
        offset += len(line) + 1

    document_id = content_hash(text)[:12]
    return ParsedDocument(
        document_id=document_id,
        filename=filename,
        text=text,
        headings=headings,
        meta=meta,
    )
