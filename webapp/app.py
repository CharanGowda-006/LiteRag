"""Local LiteRag dashboard. Run with python -m uvicorn webapp.app:app."""
from concurrent.futures import ThreadPoolExecutor
from collections import OrderedDict
from threading import Lock
from uuid import uuid4
from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from . import adapter

STATIC = Path(__file__).resolve().parent / "static"
app = FastAPI(title="LiteRAG Research Console", version="1.0")
app.mount("/static", StaticFiles(directory=STATIC), name="static")
pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="retrieval")
jobs = OrderedDict()
job_lock = Lock()


class RunRequest(BaseModel):
    split: str
    question_id: str
    mode: str
    checkpoint: str | None = None


@app.get("/")
def home():
    return FileResponse(STATIC / "index.html")


@app.get("/api/status")
def status():
    return adapter.status()


@app.get("/api/report")
def report():
    return adapter.report()


@app.get("/api/questions/{split}")
def questions(split: str):
    if split not in adapter.SPLITS:
        raise HTTPException(404, "Unknown split")
    if not adapter.source(split).is_file():
        return {"questions": [], "message": "Processed inputs are missing. See the setup guide."}
    try:
        return {"questions": [{"id": r["id"], "question": r["question"]} for r in adapter.rows(split).values()]}
    except Exception as exc:
        raise HTTPException(422, str(exc)) from exc


def execute(job_id, request):
    with job_lock:
        jobs[job_id]["state"] = "running"
    try:
        result = adapter.run(request.split, request.question_id, request.mode, request.checkpoint)
        update = {"state": "complete", "result": result}
    except Exception as exc:
        update = {"state": "error", "error": f"{type(exc).__name__}: {exc}"}
    with job_lock:
        jobs[job_id].update(update)


@app.post("/api/runs", status_code=202)
def start(request: RunRequest):
    if request.split not in adapter.SPLITS or request.mode not in adapter.MODES:
        raise HTTPException(400, "Unknown split or retrieval strategy")
    if request.mode == "ppo" and request.checkpoint not in adapter.checkpoints():
        raise HTTPException(409, "PPO requires a trusted trained checkpoint under checkpoints/.")
    if not adapter.source(request.split).is_file():
        raise HTTPException(409, "Processed dataset is missing. See System Status.")
    with job_lock:
        if sum(j["state"] in ("queued", "running") for j in jobs.values()) >= 4:
            raise HTTPException(429, "Retrieval queue is full. Try again shortly.")
        while len(jobs) >= 32:
            old = next((k for k, v in jobs.items() if v["state"] in ("complete", "error")), None)
            if old is None:
                break
            del jobs[old]
        job_id = uuid4().hex
        jobs[job_id] = {"id": job_id, "state": "queued"}
    pool.submit(execute, job_id, request)
    return {"id": job_id, "state": "queued"}


@app.get("/api/runs/{job_id}")
def result(job_id: str):
    with job_lock:
        if job_id not in jobs:
            raise HTTPException(404, "Run not found or expired")
        return dict(jobs[job_id])
