"""Retrieval: chunk the document, score chunks against a rule, hand back passages.

Deliberately lexical (BM25-style IDF over tokens) rather than embeddings: it is
free, it is instant, and every retrieved passage already carries stable ids and
offsets, which is what makes verifiable citations possible. An embedding
retriever plugs in behind the same `retrieve()` signature.
"""

from __future__ import annotations

import math
import re
from collections import Counter

from .document import ParsedDocument
from .schemas import ChecklistRule, Passage

_WORD = re.compile(r"[А-Яа-яЁёA-Za-z]{3,}|\d+(?:\.\d+)*")
_STOP = {
    "для", "или", "при", "как", "что", "это", "все", "его", "the", "and", "for",
    "with", "that", "this", "должен", "должна", "должно", "быть", "документ",
}


def tokenize(text: str) -> list[str]:
    return [w.lower() for w in _WORD.findall(text)]


def chunk_document(doc: ParsedDocument, size: int = 900, overlap: int = 120) -> list[Passage]:
    """Split on paragraph boundaries where possible, char windows otherwise."""
    passages: list[Passage] = []
    text = doc.text
    pos = 0
    idx = 0
    while pos < len(text):
        end = min(pos + size, len(text))
        if end < len(text):
            window = text[pos:end]
            brk = max(window.rfind("\n\n"), window.rfind(". "))
            if brk > size * 0.4:
                end = pos + brk + 1
        body = text[pos:end].strip()
        if body:
            heading = None
            for offset, name in doc.headings:
                if offset <= pos:
                    heading = name
                else:
                    break
            passages.append(
                Passage(id=f"P{idx:03d}", text=body, start=pos, end=end, heading=heading)
            )
            idx += 1
        pos = max(end - overlap, pos + 1) if end < len(text) else len(text)
    return passages


class Retriever:
    def __init__(self, passages: list[Passage]) -> None:
        self.passages = passages
        docs = [Counter(tokenize(p.text)) for p in passages]
        df: Counter[str] = Counter()
        for counts in docs:
            df.update(counts.keys())
        n = max(1, len(passages))
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}
        self.lengths = [sum(c.values()) for c in docs]
        self.avg_len = (sum(self.lengths) / n) or 1.0
        self.counts = docs

    def _score(self, idx: int, query: list[str]) -> float:
        counts = self.counts[idx]
        if not counts:
            return 0.0
        k1, b = 1.5, 0.75
        norm = k1 * (1 - b + b * self.lengths[idx] / self.avg_len)
        score = 0.0
        for term in query:
            tf = counts.get(term, 0)
            if not tf:
                continue
            score += self.idf.get(term, 0.0) * (tf * (k1 + 1)) / (tf + norm)
        return score

    def retrieve(
        self, rule: ChecklistRule, k: int = 4, min_score: float = 0.4
    ) -> list[Passage]:
        query = [w for w in tokenize(f"{rule.title} {rule.requirement} {' '.join(rule.keywords)}") if w not in _STOP]
        if not query:
            return self.passages[:k]
        scored = [(self._score(i, query), i) for i in range(len(self.passages))]
        scored.sort(reverse=True)
        picked = [(s, i) for s, i in scored[:k] if s >= min_score] or scored[:2]

        out: list[Passage] = []
        for score, i in picked:
            base = self.passages[i]
            out.append(base.model_copy(update={"score": round(score, 4)}))
        # Always keep the document head available: many rules are about structure.
        if self.passages and not any(p.id == self.passages[0].id for p in out):
            head = self.passages[0]
            out.append(head.model_copy(update={"score": 0.0}))
        return out


def build_retriever(doc: ParsedDocument) -> Retriever:
    return Retriever(chunk_document(doc))
