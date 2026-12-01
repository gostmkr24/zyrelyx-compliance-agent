# Zyrelyx Compliance Agent

An agent that checks a document against a written standard and returns a
**citation-backed** violation report — where every single finding carries a quote
that a second, independent stage has confirmed actually exists in the source text.

Built for the **Zyrelyx Global AI Hackathon**, 1–7 December 2026.

```
upload .docx  →  plan  →  retrieve  →  analyze  →  verify  →  report .md/.docx
```

---

## The problem

Compliance review of a document against a standard (ГОСТ 7.32-2017, a corporate
regulation, an editorial style guide, an RFP checklist) is slow, boring, and
currently done by a human with a highlighter. LLMs look like an obvious answer
and fail in a specific, predictable way: **they confidently quote text that is
not in the document.** A reviewer who has to re-verify every quote has saved
nothing.

This agent is built around that failure mode rather than around the happy path.

## The approach

The pipeline is five stages, and only two of them involve a model:

| Stage | Who does it | Why |
|---|---|---|
| **Planner** | deterministic policy | decides *which* rules can be decided by code, how much evidence each semantic rule gets, and which model tier it goes to |
| **Retriever** | BM25 over the document | produces passages with stable ids and offsets, so a citation can be checked by string comparison |
| **Analyzer** | cheap model, one rule per call | returns a `Finding` validated against a JSON schema; invalid output is retried with the validation error, never coerced |
| **Verifier** | **no model**, then strong model | 1) quote must literally appear in the cited passage; 2) an adversarial re-read tries to *refute* the claim |
| **Reporter** | pure rendering | markdown + docx, ordered by severity |

Three properties fall out of this design and are the reason it is worth building:

1. **A hallucinated citation cannot reach the report.** The evidence gate is
   string comparison over the exact passage the model was given. Failing it
   turns the finding into `pass` and it disappears from the violations list.
2. **The mechanical third of a checklist costs nothing.** Rules are Python
   functions (`app/rules.py`); for those, no model is called at all.
3. **Cost and latency are predictable.** Routing is a deterministic function of
   severity and retrieval score, not a model's mood.

### Architecture

```mermaid
flowchart TD
    A[document .docx/.pdf/.txt] --> B[ingest<br/>text + heading map + content hash]
    C[checklist.yaml] --> D[planner<br/><i>deterministic policy</i>]

    B --> E[retriever<br/>BM25 chunks, stable ids]
    E --> D

    D -->|kind: rule| F[rule engine<br/><i>no model, ~1 ms</i>]
    D -->|kind: semantic, weak evidence| G[analyzer<br/><b>strong tier</b>]
    D -->|kind: semantic, good evidence| H[analyzer<br/><b>cheap tier</b>]

    F --> K[findings]
    G --> K
    H --> K

    K --> L{evidence gate<br/><i>quote in passage?</i>}
    L -->|no| M[demoted to pass]
    L -->|yes| N[adversarial verifier<br/>confirm / reject / downgrade]
    N --> O[report .md + .docx]
    M --> O

    K -.-> T[(trace: stage, model, ms, tokens, $)]
    T -.-> U[live UI stream]
```

Guardrails on the model boundary: strict pydantic schemas, per-call cost metering
against a USD budget, call cap, content-addressed cache, bounded retries with
backoff, and an offline mode that keeps the app runnable with no network.

## Quick start

```bash
python -m pip install -r requirements.txt
cp .env.example .env          # put your key in ZYRELYX_API_KEY

# CLI
python -m app.cli rules                                   # list the rules
python -m app.cli check samples/sample-report.docx -o out --json

# Web UI
python -m uvicorn app.web:app --port 8099   # http://127.0.0.1:8099
```

`ZYRELYX_API_BASE` defaults to an OpenAI-compatible endpoint, so any
OpenAI-shaped provider works. `--offline` runs every stage on stubs.

Generate the demo document with `python samples/make_sample.py`.

## Output

Real excerpt from `samples/sample-report.docx` (a deliberately broken report):

```
### 2. FMT-03 — Единственный рисунок в тексте не имеет подписи с номером и наименованием

> «[рисунок: динамика доли электронной коммерции, 2020–2025]»
<sub>фрагмент P002</sub>

**Перепроверка:** подтверждено — во фрагменте действительно только служебная
пометка, слова «Рисунок», номера и наименования под иллюстрацией нет.
```

Full run on that document: **8 violations, 20% compliance, $0.0059, 37 s,
22 model calls** — of which 6 rules cost zero calls because they are code.

## Writing a checklist

YAML (or the same structure in Markdown headings) — a checklist is data, no
deploy needed:

```yaml
id: my-standard
rules:
  - id: FMT-03
    title: Рисунки подписаны
    requirement: Каждый рисунок имеет номер и наименование под рисунком.
    kind: semantic            # or: rule
    rule: references_count    # required when kind: rule
    severity: major           # critical | major | minor
    keywords: [рисунок, подпись]
```

Severity is not decoration: `critical` forces the strong tier, and it lifts the
evidence budget from 4 to 6 passages.

## Limits, honestly

- **Layout is invisible.** Text extraction sees no fonts, indents, margins or
  running page numbers. Any rule about geometry is reported `unclear`.
- **Retrieval is lexical.** Russian morphology is handled only by prefix
  matching, so a rule phrased very differently from the document can miss.
  An embedding retriever slots in behind `Retriever.retrieve`.
- **Run state is in memory.** Restarting the server drops in-flight runs.
- **`unclear` is a real answer.** Roughly a third of semantic rules land there
  on short documents; it is counted as "not a violation", not as "pass".
- **The verifier is a second model, not ground truth.** It catches fabricated
  quotes and overstatement; it cannot catch a rule both models misread.
- **No auth, single user.** Demo scope.

## Tests

```bash
python -m pytest tests -q      # 37 tests, no network required
```

Coverage is concentrated on the contracts and the trust boundary: checklist
parsing (including every malformed shape), schema rejection, retriever id
stability, and the verifier's gate — hallucinated quote, unknown passage id,
violation without citation, ё/whitespace normalisation, and the rule that
deterministic findings never reach the model.

## Layout

```
app/schemas.py       contracts for every boundary, incl. the LLM output model
app/llm.py           gateway: schema-or-retry, budget, cache, proxy fix, offline
app/document.py      ingestion (docx/pdf/txt) → text + offsets
app/checklist.py     YAML/Markdown → Checklist
app/rules.py         deterministic rule registry
app/retriever.py     chunking + BM25
app/planner.py       tiering and evidence budget
app/analyzer.py      per-rule structured findings, threaded
app/verifier.py      evidence gate + adversarial re-read
app/reporter.py      markdown/docx rendering
app/orchestrator.py  stage sequencing + trace
app/cli.py, app/web.py
```

MIT licensed.
