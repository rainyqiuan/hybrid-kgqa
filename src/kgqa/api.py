"""FastAPI backend for the HybridPath-KGQA demo system."""
from __future__ import annotations

import json
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .pipeline import PROJECT_ROOT, HybridQASystem

WEB_DIR = PROJECT_ROOT / "web"
RESULTS = PROJECT_ROOT / "results"

app = FastAPI(title="HybridPath-KGQA", version="1.0.0")
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"],
)

_state: dict = {}


def get_system() -> HybridQASystem:
    if "system" not in _state:
        t0 = __import__("time").time()
        system = HybridQASystem(k_memory=64, use_llm=True, llm_mode="cache_only")
        # arbitrary questions may call the local model: attach the client and switch to live mode
        system.llm_mode = "live"
        system.guide.client = system.client
        _state["system"] = system
        _state["load_s"] = round(__import__("time").time() - t0, 2)
    return _state["system"]


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=500)
    hop: str | int = "auto"
    method: str = "hybrid"
    use_llm: bool = True
    scoring: str = "ranker"
    use_calibration: bool = True


@app.on_event("startup")
def _warmup():
    try:
        get_system()
    except Exception as exc:  # pragma: no cover
        _state["error"] = str(exc)


@app.get("/api/health")
def health():
    try:
        s = get_system()
    except Exception as exc:
        return {"status": "error", "error": str(exc)}
    return {
        "status": "ok",
        "kb": s.kb.stats(),
        "k_memory": s.k_memory,
        "models": {"chat": s.chat_model, "embedding": s.embed_model},
        "ollama": s.client.health(),
        "load_s": _state.get("load_s"),
    }


@app.get("/api/examples")
def examples():
    path = PROJECT_ROOT / "data" / "examples.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    rows = [json.loads(l) for l in (PROJECT_ROOT / "data" / "eval" / "test.jsonl").read_text(encoding="utf-8").splitlines()]
    out = []
    for hop in [1, 2, 3]:
        for split in ["vanilla", "ntm"]:
            r = next(x for x in rows if x["hop"] == hop and x["split"] == split)
            out.append({"question": r["question"], "hop": hop, "tag": f"{hop} 跳 / {split}", "expected": r["answers"]})
    return out


@app.post("/api/query")
def query(req: QueryRequest):
    s = get_system()
    hop = req.hop
    if isinstance(hop, str) and hop.isdigit():
        hop = int(hop)
    method = req.method if req.method in {"hybrid", "astar", "mcts", "ga", "exhaustive", "beam"} else "hybrid"
    try:
        result = s.query(
            req.question, hop=hop, method=method, use_llm=req.use_llm,
            scoring=req.scoring, use_calibration=req.use_calibration,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
    return result


@app.get("/api/metrics")
def metrics():
    out = {}
    for name in ["main_results", "ablation", "fewshot", "budget", "llm_baseline", "llm_plan_stats", "cases"]:
        p = RESULTS / f"{name}.json"
        if p.exists():
            out[name] = json.loads(p.read_text(encoding="utf-8"))
    return out


app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")


@app.get("/")
def index():
    return FileResponse(str(WEB_DIR / "index.html"))
