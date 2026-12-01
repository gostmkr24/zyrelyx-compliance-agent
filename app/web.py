"""FastAPI app: upload -> run -> trace + findings + report download.

Kept deliberately small: three routes and one HTML page. The page polls
`/api/run/{run_id}` for live trace; the run itself executes in a thread so the
event loop is never blocked by the LLM calls.
"""

from __future__ import annotations

import os
import tempfile
import threading
import uuid
from pathlib import Path

from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .checklist import parse_checklist, parse_checklist_file
from .document import parse_bytes
from .llm import Budget, DiskCache, LLMClient
from .orchestrator import run as run_pipeline

BASE = Path(__file__).resolve().parent.parent
OUT = BASE / "out"
OUT.mkdir(exist_ok=True)
CHECKLIST_DIR = BASE / "checklists"
DEFAULT_CHECKLIST = CHECKLIST_DIR / "gost-7.32-2017.yaml"

app = FastAPI(title="Zyrelyx Compliance Agent", version="1.0.0")
app.mount("/static", StaticFiles(directory=str(BASE / "static")), name="static")

# In-memory run registry: a demo-scale store, documented as such in the README.
RUNS: dict[str, dict] = {}
_LOCK = threading.Lock()


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    return HTMLResponse((BASE / "static" / "index.html").read_text(encoding="utf-8"))


@app.get("/api/checklists")
def list_checklists() -> JSONResponse:
    items = []
    for path in sorted(CHECKLIST_DIR.glob("*.yaml")) + sorted(CHECKLIST_DIR.glob("*.md")):
        try:
            cl = parse_checklist_file(str(path))
        except ValueError:
            continue
        items.append({"file": path.name, "id": cl.id, "title": cl.title, "rules": len(cl.rules)})
    return JSONResponse({"checklists": items})


@app.post("/api/check")
async def check(
    background: BackgroundTasks,
    file: UploadFile = File(...),
    checklist: str = Form("gost-7.32-2017.yaml"),
    budget: float = Form(0.50),
    offline: bool = Form(False),
) -> JSONResponse:
    raw = await file.read()
    if len(raw) > 20 * 1024 * 1024:
        raise HTTPException(413, "файл больше 20 МБ")
    try:
        doc = parse_bytes(file.filename or "document.txt", raw)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc

    path = CHECKLIST_DIR / checklist
    if not path.exists():
        raise HTTPException(404, f"чек-лист не найден: {checklist}")
    cl = parse_checklist_file(str(path))

    run_id = uuid.uuid4().hex[:10]
    with _LOCK:
        RUNS[run_id] = {
            "status": "running",
            "document": doc.filename,
            "document_id": doc.document_id,
            "words": doc.word_count,
            "checklist": cl.title,
            "traces": [],
            "result": None,
            "error": None,
        }

    def worker() -> None:
        try:
            client = LLMClient(
                budget=Budget(max_usd=budget),
                cache=DiskCache(os.getenv("ZYRELYX_CACHE", ".cache")),
                offline=offline,
            )

            def on_step(trace) -> None:
                RUNS[run_id]["traces"].append(trace.model_dump())

            result = run_pipeline(
                doc,
                cl,
                client=client,
                report_path=str(OUT / f"report-{run_id}.md"),
                docx_path=str(OUT / f"report-{run_id}.docx"),
                on_step=on_step,
            )
            client.close()
            payload = result.model_dump()
            # `final_verdict` and `verified_by` are derived properties, so they
            # are not part of model_dump(); the UI needs them explicitly.
            payload["compliance_rate"] = result.compliance_rate
            for item, verified in zip(payload["findings"], result.findings):
                item["final_verdict"] = verified.final_verdict
                item["verified_by"] = verified.verified_by
            RUNS[run_id]["result"] = payload
            RUNS[run_id]["status"] = "done"
        except Exception as exc:  # noqa: BLE001 - surface the failure to the UI
            RUNS[run_id]["status"] = "error"
            RUNS[run_id]["error"] = f"{type(exc).__name__}: {exc}"

    background.add_task(worker)
    return JSONResponse({"run_id": run_id, "document_id": doc.document_id, "words": doc.word_count})


@app.get("/api/run/{run_id}")
def run_status(run_id: str) -> JSONResponse:
    state = RUNS.get(run_id)
    if not state:
        raise HTTPException(404, "run not found")
    return JSONResponse(state)


@app.get("/api/report/{run_id}.{ext}")
def report(run_id: str, ext: str) -> FileResponse:
    if ext not in ("md", "docx"):
        raise HTTPException(400, "ext must be md or docx")
    path = OUT / f"report-{run_id}.{ext}"
    if not path.exists():
        raise HTTPException(404, "report not ready")
    media = (
        "text/markdown; charset=utf-8"
        if ext == "md"
        else "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    )
    return FileResponse(str(path), media_type=media, filename=f"compliance-{run_id}.{ext}")


@app.get("/api/health")
def health() -> dict:
    return {
        "ok": True,
        "api_key_present": bool(os.getenv("ZYRELYX_API_KEY")),
        "runs": len(RUNS),
    }
