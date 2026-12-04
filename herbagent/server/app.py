"""HerbAgent FastAPI Web Server.

Endpoints
---------
GET  /                       Web Studio frontend
GET  /health                 Health & readiness probe
GET  /metrics                Prometheus-compatible runtime metrics
GET  /api/meta               KG statistics, active model, agents & tool registry
POST /api/analyze            Run Multi-Agent or ReAct analysis via Server-Sent Events (SSE)
POST /api/analyze/sync       Synchronous JSON analysis endpoint for programmatic pipelines
GET  /api/demos              Recorded interactive demo list
GET  /api/demos/{id}         Full demo trace & result for offline replay
GET  /api/eval               Comparative benchmark metrics, ranker calibration & LLM-as-a-Judge
GET  /api/dataset            Paginated 4-hop pathway benchmark browser
GET  /api/dataset/stats      Dataset distribution statistics
GET  /api/search?q=          Entity autocomplete
GET  /api/graph              Interactive KG neighborhood explorer
GET  /download/{name}        Download dataset artifacts (xlsx / jsonl)
"""
from __future__ import annotations

import json
import queue
import threading
import uuid

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from .. import __version__
from ..algorithms.combination_synergy import analyze_pair_synergy
from ..algorithms.repurposing import repurpose_for_disease
from ..config import DATASET_DIR, EXPERIMENTS_DIR, FRONTEND_DIR, LLM_MODEL, ROOT
from ..engine.observability import METRICS
from ..engine.schemas import AnalyzeRequest, HealthResponse, RepurposeRequest, SynergyRequest
from ..kg.graph import KGView, get_kg
from ..kg.linker import EntityLinker
from ..orchestrator import MultiAgentSystem
from ..tools import TOOLS
from .graph import router as graph_router

DEMO_DIR = ROOT / "data" / "demos"
app = FastAPI(
    title="HerbAgent · Multi-Agent Polypharmacology & MoA Discovery Engine",
    version=__version__,
    description=(
        "Multi-Agent AI Co-Scientist with Dempster-Shafer Belief Fusion, Bradley-Terry/RRF "
        "Tournament Ranking, Submodular MMR Selection, 17 Bio/KG/Lit Tools & Native MCP Server."
    ),
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(graph_router)


@app.middleware("http")
async def request_tracing_middleware(request: Request, call_next):
    req_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
    response = await call_next(request)
    response.headers["X-Request-ID"] = req_id
    METRICS.inc_http(request.method, request.url.path, response.status_code)
    return response


_system: MultiAgentSystem | None = None
_lock = threading.Lock()


def system() -> MultiAgentSystem:
    global _system
    with _lock:
        if _system is None:
            _system = MultiAgentSystem()
    return _system


# ---------------------------------------------------------------- Health, Metrics & Frontend
@app.get("/health", response_model=HealthResponse, tags=["system"])
def health():
    kg = get_kg()
    return HealthResponse(
        status="ok",
        version=__version__,
        model=LLM_MODEL,
        herbs=kg.stats()["herbs"],
        tools=len(TOOLS),
    )


@app.get("/metrics", response_class=PlainTextResponse, tags=["system"])
def metrics():
    return METRICS.render_prometheus(kg_stats=get_kg().stats())


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(FRONTEND_DIR / "index.html")


app.mount("/assets", StaticFiles(directory=FRONTEND_DIR / "assets"), name="assets")


# ---------------------------------------------------------------- Metadata & Search
@app.get("/api/meta", tags=["metadata"])
def meta():
    kg = get_kg()
    return {
        "version": __version__,
        "model": LLM_MODEL,
        "kg": kg.stats(),
        "architecture": MultiAgentSystem.architecture(),
    }


@app.get("/api/search", tags=["knowledge-graph"])
def search(q: str, k: int = 8):
    linker = EntityLinker(KGView(get_kg()))
    return {"results": linker.search(q, k=k) if q.strip() else []}


# ---------------------------------------------------------------- Streaming & Sync Analysis
@app.post("/api/analyze", tags=["analysis"])
def analyze(req: AnalyzeRequest):
    q: queue.Queue = queue.Queue()
    DONE = object()

    def emit(ev: dict):
        q.put(ev)

    def worker():
        try:
            if req.engine == "react":
                from ..baselines.react_agent import ReActAgent

                ReActAgent().run(req.query, on_event=emit)
            else:
                system().run(
                    req.query,
                    on_event=emit,
                    options={**req.options, "thinking": req.thinking},
                    save=True,
                )
        except Exception as e:
            q.put({"type": "error", "agent": None, "message": f"{type(e).__name__}: {e}"})
        finally:
            q.put(DONE)

    threading.Thread(target=worker, daemon=True).start()

    def stream():
        while True:
            try:
                ev = q.get(timeout=15)
            except queue.Empty:
                yield ": keep-alive\n\n"
                continue
            if ev is DONE:
                yield "event: end\ndata: {}\n\n"
                break
            yield "data: " + json.dumps(ev, ensure_ascii=False, default=str) + "\n\n"

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/api/analyze/sync", tags=["analysis"])
def analyze_sync(req: AnalyzeRequest):
    if req.engine == "react":
        from ..baselines.react_agent import ReActAgent

        result = ReActAgent().run(req.query)
    else:
        result = system().run(req.query, options={**req.options, "thinking": req.thinking}, save=True)
    return {k: v for k, v in result.items() if k != "trace"}


# ---------------------------------------------------------------- Reverse Repurposing & Synergy
@app.get("/api/repurpose", tags=["discovery"])
def repurpose_get(disease: str, top_k: int = 10):
    return repurpose_for_disease(disease, top_k=top_k)


@app.post("/api/repurpose", tags=["discovery"])
def repurpose_post(req: RepurposeRequest):
    return repurpose_for_disease(req.disease, top_k=req.top_k)


@app.get("/api/synergy", tags=["discovery"])
def synergy_get(drug_a: str, drug_b: str):
    return analyze_pair_synergy(drug_a, drug_b)


@app.post("/api/synergy", tags=["discovery"])
def synergy_post(req: SynergyRequest):
    return analyze_pair_synergy(req.drug_a, req.drug_b)


# ---------------------------------------------------------------- Recorded Demos
@app.get("/api/demos", tags=["demos"])
def demos():
    out = []
    for p in sorted(DEMO_DIR.glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        out.append(
            {
                "id": p.stem,
                "title": d.get("demo_title") or d.get("query"),
                "query": d.get("query"),
                "subtitle": d.get("demo_subtitle", ""),
                "drug": (d.get("drug") or {}).get("name"),
                "seen": (d.get("drug") or {}).get("seen"),
                "pinyin": (d.get("drug") or {}).get("pinyin"),
                "latency_s": d.get("latency_s"),
            }
        )
    order = {"huoxiang": 0, "qishen": 1, "renshen": 2, "danggui": 3}
    return {"demos": sorted(out, key=lambda x: order.get(x["id"].split("_")[0], 9))}


@app.get("/api/demos/{demo_id}", tags=["demos"])
def demo(demo_id: str):
    p = DEMO_DIR / f"{demo_id}.json"
    if not p.exists():
        raise HTTPException(404, f"Demo '{demo_id}' not found")
    return json.loads(p.read_text(encoding="utf-8"))


# ---------------------------------------------------------------- Benchmarks & Dataset
@app.get("/api/eval", tags=["benchmarks"])
def evaluation():
    res = EXPERIMENTS_DIR / "results"
    load = lambda n: json.loads((res / n).read_text(encoding="utf-8")) if (res / n).exists() else {}  # noqa: E731
    return {
        "metrics": load("metrics.json"),
        "training": load("ranker_training.json"),
        "judge": load("judge.json"),
        "behavior": load("behavior.json"),
    }


def _test_records() -> list[dict]:
    p = DATASET_DIR / "test.jsonl"
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()] if p.exists() else []


@app.get("/api/dataset", tags=["benchmarks"])
def dataset(setting: str = "", q: str = "", category: str = "", page: int = 1, size: int = 20):
    rows = _test_records()
    if setting:
        rows = [r for r in rows if r["setting"] == setting]
    if category:
        rows = [r for r in rows if r["drug_category"] == category]
    if q:
        ql = q.lower()
        rows = [r for r in rows if q in r["answer_path"] or ql in r["ingredient_en"].lower()]
    total = len(rows)
    rows = rows[(page - 1) * size : page * size]
    return {"total": total, "page": page, "size": size, "rows": rows}


@app.get("/api/dataset/stats", tags=["benchmarks"])
def dataset_stats():
    p = DATASET_DIR / "dataset_stats.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


@app.get("/download/{name}", tags=["benchmarks"])
def download(name: str):
    allowed = {"test.xlsx", "test.jsonl", "train.jsonl", "dev.jsonl"}
    if name not in allowed or not (DATASET_DIR / name).exists():
        raise HTTPException(404, f"Artifact '{name}' not found")
    return FileResponse(DATASET_DIR / name, filename=name)
