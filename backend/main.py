import json
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import history_db
from config import AZURE_OPENAI_CHAT_DEPLOYMENT, EVAL_RESULTS_PATH, TOP_K
from rag import RagEngine

engine = RagEngine()


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        engine.load()
    except FileNotFoundError as e:
        print(f"WARNING: {e}")
    try:
        history_db.ensure_schema()
    except Exception as e:
        print(f"WARNING: could not reach history DB: {e}")
    yield


app = FastAPI(title="Support RAG", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class AskRequest(BaseModel):
    question: str
    top_k: int = TOP_K


class AskResponse(BaseModel):
    log_id: int | None
    suggested_reply: str
    rationale: str
    sources: list[dict]
    top_score: float
    confidence: str


class FeedbackRequest(BaseModel):
    log_id: int
    feedback: str  # "up" or "down"


@app.get("/api/health")
def health():
    return {"status": "ok", "index_loaded": engine.store.is_loaded()}


@app.post("/api/ask", response_model=AskResponse)
def ask(req: AskRequest):
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="question must not be empty")
    if not engine.store.is_loaded():
        raise HTTPException(
            status_code=503,
            detail="Index not loaded. Run `python ingest.py` in backend/ first, then restart the server.",
        )

    start = time.monotonic()
    result = engine.answer(req.question, top_k=req.top_k)
    latency_ms = int((time.monotonic() - start) * 1000)

    log_id = None
    try:
        log_id = history_db.log_qa(
            question=req.question,
            suggested_reply=result["suggested_reply"],
            rationale=result["rationale"],
            sources=result["sources"],
            top_k=req.top_k,
            model=AZURE_OPENAI_CHAT_DEPLOYMENT,
            latency_ms=latency_ms,
        )
    except Exception as e:
        print(f"WARNING: failed to log chat to history DB: {e}")

    return {**result, "log_id": log_id}


@app.post("/api/feedback")
def feedback(req: FeedbackRequest):
    if req.feedback not in ("up", "down"):
        raise HTTPException(status_code=400, detail="feedback must be 'up' or 'down'")
    try:
        updated = history_db.set_feedback(req.log_id, req.feedback)
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"History DB unavailable: {e}")
    if not updated:
        raise HTTPException(status_code=404, detail="log_id not found")
    return {"status": "ok"}


@app.get("/api/history")
def history(limit: int = 50):
    try:
        return history_db.get_history(limit=limit)
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"History DB unavailable: {e}")


@app.get("/api/metrics")
def metrics():
    """Offline eval accuracy (data/eval_results.json, written by eval.py) plus live agent feedback
    collected via /api/feedback — two independent accuracy signals, not one number pretending to
    be both."""
    result = {"available": False}
    if EVAL_RESULTS_PATH.exists():
        with open(EVAL_RESULTS_PATH, encoding="utf-8") as f:
            data = json.load(f)
        result = {
            "available": True,
            "accuracy_pct": round(data.get("accuracy_pct", 0), 1),
            "coverage_pct": round(data.get("coverage_pct", 0), 1),
            "mean_score": round(data.get("mean_score", 0), 2),
            "n": data.get("n", 0),
        }
    try:
        result["feedback"] = history_db.get_feedback_stats()
    except Exception:
        result["feedback"] = None
    return result


frontend_dir = Path(__file__).resolve().parent.parent / "frontend"
if frontend_dir.exists():
    app.mount("/", StaticFiles(directory=str(frontend_dir), html=True), name="frontend")
