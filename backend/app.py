"""FastAPI backend for the Money Mule Ring Detector.

State is in-memory and single-dataset: the last uploaded or generated
dataset is what /api/dataset and /api/rings serve. That is deliberate for
a local demo tool; a multi-user service would persist datasets (SQLite)
instead — see README "Known limits".

All flagged rings are labelled by dataset source: "synthetic" datasets are
clearly SYNTHETIC everywhere (API + UI); user uploads are labelled "upload".
"""
from __future__ import annotations

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

import neo4j_export
import synthetic
from detector import Ring, Transaction, detect_rings, parse_csv

app = FastAPI(title="Money Mule Ring Detector")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory store for the current dataset (see module docstring).
_store: dict = {"source": None, "txns": [], "rings": [], "errors": [], "planted": []}


class RingOut(BaseModel):
    id: int
    members: list[str]
    total_flow: float
    txn_count: int
    score: int
    signals: list[str]


class DatasetSummary(BaseModel):
    source: str | None
    transactions: int
    accounts: int
    rings: list[RingOut]
    errors: list[str]
    synthetic: bool


def _load(txns: list[Transaction], errors: list[str], source: str, planted=None):
    _store.update(
        {
            "source": source,
            "txns": txns,
            "rings": detect_rings(txns),
            "errors": errors,
            "planted": planted or [],
        }
    )
    return _summary()


def _summary() -> DatasetSummary:
    accounts = {t.src for t in _store["txns"]} | {t.dst for t in _store["txns"]}
    return DatasetSummary(
        source=_store["source"],
        transactions=len(_store["txns"]),
        accounts=len(accounts),
        rings=[
            RingOut(
                id=r.id,
                members=r.members,
                total_flow=r.total_flow,
                txn_count=r.txn_count,
                score=r.score,
                signals=r.signals,
            )
            for r in _store["rings"]
        ],
        errors=_store["errors"],
        synthetic=_store["source"] == "synthetic",
    )


@app.get("/api/health")
def health():
    return {"ok": True, "neo4j_configured": neo4j_export.is_configured()}


@app.post("/api/dataset/synthetic", response_model=DatasetSummary)
def load_synthetic(seed: int = 42):
    csv_text, planted = synthetic.generate(seed=seed)
    txns, errors = parse_csv(csv_text)
    return _load(txns, errors, "synthetic", planted=[sorted(p) for p in planted])


@app.post("/api/dataset/clean", response_model=DatasetSummary)
def load_clean(seed: int = 7):
    """Control dataset: background traffic only, no planted rings."""
    txns, errors = parse_csv(synthetic.generate_clean(seed=seed))
    return _load(txns, errors, "synthetic-clean")


@app.post("/api/dataset/upload", response_model=DatasetSummary)
async def upload(file: UploadFile = File(...)):
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="upload a .csv file")
    raw = await file.read()
    if len(raw) > 10 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="file too large (max 10 MB)")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        raise HTTPException(status_code=400, detail="file is not valid UTF-8 text")
    txns, errors = parse_csv(text)
    if not txns and errors:
        raise HTTPException(status_code=400, detail="no valid rows: " + "; ".join(errors[:5]))
    return _load(txns, errors, "upload")


@app.get("/api/dataset", response_model=DatasetSummary)
def get_dataset():
    return _summary()


@app.get("/api/rings/{ring_id}")
def get_ring(ring_id: int):
    ring = next((r for r in _store["rings"] if r.id == ring_id), None)
    if ring is None:
        raise HTTPException(status_code=404, detail="ring not found")
    nodes = [{"id": m} for m in ring.members]
    links = [
        {"source": t.src, "target": t.dst, "amount": t.amount, "ts": t.ts.isoformat()}
        for t in ring.evidence
    ]
    return {
        "ring": RingOut(
            id=ring.id,
            members=ring.members,
            total_flow=ring.total_flow,
            txn_count=ring.txn_count,
            score=ring.score,
            signals=ring.signals,
        ),
        "graph": {"nodes": nodes, "links": links},
        "evidence": [
            {"from": t.src, "to": t.dst, "amount": t.amount, "timestamp": t.ts.isoformat()}
            for t in ring.evidence
        ],
        "synthetic": _store["source"] in ("synthetic", "synthetic-clean"),
    }


@app.post("/api/neo4j/export")
def export_neo4j():
    if not neo4j_export.is_configured():
        raise HTTPException(
            status_code=501,
            detail="Neo4j not configured — set NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD and install the neo4j driver",
        )
    try:
        return neo4j_export.export_rings(_store["rings"], _store["txns"])
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.post("/api/gnn/train")
def train_gnn():
    """Experimental GNN scoring. Needs planted-ring labels, so it only runs
    on the synthetic dataset; on uploads it explains why it cannot train."""
    if _store["source"] != "synthetic" or not _store["planted"]:
        raise HTTPException(
            status_code=400,
            detail="GNN training needs labelled data — load the synthetic dataset first (planted rings are the labels)",
        )
    try:
        import gnn  # lazy: torch import is slow; the API must start without it
    except ImportError as exc:
        raise HTTPException(
            status_code=501, detail=f"GNN unavailable — torch/PyG not installed: {exc}"
        ) from exc
    positives = set().union(*[set(p) for p in _store["planted"]])
    scores = gnn.train(_store["txns"], positives)
    ranked = sorted(scores.items(), key=lambda kv: -kv[1])
    return {
        "experimental": True,
        "top": [{"account": n, "probability": p} for n, p in ranked[:10]],
        "ring_mean": round(
            sum(scores[n] for n in positives) / len(positives), 3
        ),
        "background_mean": round(
            sum(s for n, s in scores.items() if n not in positives)
            / max(1, len(scores) - len(positives)),
            3,
        ),
    }
