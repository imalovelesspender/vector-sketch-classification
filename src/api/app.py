"""FastAPI backend for sketch retrieval and recognition.

Run (from the repository root):
    RETRIEVAL_CONFIG=configs/retrieval_backend.local.json \
        uvicorn src.api.app:app --host 127.0.0.1 --port 8000

Configuration comes from a JSON file named by RETRIEVAL_CONFIG (keys below) and
can be overridden by environment variables RETRIEVAL_CHECKPOINT, RETRIEVAL_DATABASE,
RETRIEVAL_CACHE_ROOT, RETRIEVAL_DEVICE, RETRIEVAL_CORS_ORIGINS (comma separated).
See docs/RETRIEVAL_BACKEND.md for request/response formats.
"""
from __future__ import annotations

import json
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.retrieval.database import PredictionSettings, RetrievalService
from src.retrieval.preprocess import SketchInputError

API_VERSION = "1.0"


def load_config() -> dict:
    cfg: dict[str, Any] = {}
    path = os.environ.get("RETRIEVAL_CONFIG")
    if path:
        cfg.update(json.loads(Path(path).read_text(encoding="utf-8")))
    env = dict(checkpoint="RETRIEVAL_CHECKPOINT", database="RETRIEVAL_DATABASE",
               cache_root="RETRIEVAL_CACHE_ROOT", device="RETRIEVAL_DEVICE")
    for key, var in env.items():
        if os.environ.get(var):
            cfg[key] = os.environ[var]
    if os.environ.get("RETRIEVAL_CORS_ORIGINS"):
        cfg["cors_origins"] = os.environ["RETRIEVAL_CORS_ORIGINS"].split(",")
    for key in ("checkpoint", "database"):
        if not cfg.get(key):
            raise RuntimeError(f"missing config '{key}' (set RETRIEVAL_CONFIG or RETRIEVAL_{key.upper()})")
    return cfg


class SketchIn(BaseModel):
    strokes: list = Field(..., description="Drawing; layout depends on `format`.")
    format: Literal["points", "quickdraw", "stroke3"] = "points"
    normalized: bool = Field(True, description="stroke3 only: already in model space (as returned by this API).")
    exclude_ids: list[str] = Field(default_factory=list, description="Database IDs to leave out of the results.")


class RetrieveIn(SketchIn):
    k: int = Field(5, ge=1, le=100)
    include_strokes: bool = True


class PredictIn(SketchIn):
    top_n: int = Field(5, ge=1, le=50)


class QueryIn(SketchIn):
    k: int = Field(5, ge=1, le=100)
    top_n: int = Field(5, ge=1, le=50)
    include_strokes: bool = True


class FrontendIn(BaseModel):
    """Request contract of Anson's frontend (origin/retrieval-frontend, frontend/backend.py)."""
    format: Literal["stroke3"] = "stroke3"
    points: list = Field(..., description="normalized stroke-3 rows [[dx, dy, pen_up], ...]")
    length: Optional[int] = None
    top_k: int = Field(5, ge=1, le=50)
    include_neighbors: bool = True


SERVICE: Optional[RetrievalService] = None


def build_service(cfg: dict) -> RetrievalService:
    settings = PredictionSettings.from_file(cfg.get("prediction_settings"))
    for k in PredictionSettings.__dataclass_fields__:
        if k in cfg.get("prediction", {}):
            setattr(settings, k, cfg["prediction"][k])
    return RetrievalService(cfg["checkpoint"], cfg["database"], cache_root=cfg.get("cache_root"),
                            device=cfg.get("device", "cpu"), architecture=cfg.get("architecture"),
                            settings=settings)


@asynccontextmanager
async def lifespan(app: FastAPI):
    global SERVICE
    if SERVICE is None:
        SERVICE = build_service(app.state.config)
    yield


def create_app(config: dict | None = None, service: RetrievalService | None = None) -> FastAPI:
    global SERVICE
    cfg = config if config is not None else (load_config() if service is None else {})
    if service is not None:
        SERVICE = service
    app = FastAPI(title="QuickDraw sketch retrieval backend", version=API_VERSION, lifespan=lifespan)
    app.state.config = cfg
    app.add_middleware(CORSMiddleware, allow_origins=cfg.get("cors_origins", ["*"]),
                       allow_methods=["GET", "POST"], allow_headers=["*"])

    @app.exception_handler(SketchInputError)
    async def bad_sketch(_: Request, exc: SketchInputError):
        from fastapi.responses import JSONResponse
        return JSONResponse(status_code=422, content={"detail": str(exc)})

    def svc() -> RetrievalService:
        if SERVICE is None:
            raise HTTPException(503, "service not loaded")
        return SERVICE

    def timed(fn):
        t0 = time.perf_counter()
        out = fn()
        out["latency_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        return out

    @app.get("/health")
    def health():
        s = svc()
        return {"status": "ok", "api_version": API_VERSION, "database_size": len(s.db),
                "model": s.model.architecture}

    @app.get("/info")
    def info():
        return svc().info()

    @app.get("/categories")
    def categories():
        return {"categories": svc().db.categories}

    @app.get("/sketch/{sketch_id:path}")
    def sketch(sketch_id: str):
        s = svc()
        i = s.db.id_to_index.get(sketch_id)
        if i is None:
            raise HTTPException(404, "unknown sketch id")
        return {"id": sketch_id, "label": s.db.categories[int(s.db.labels[i])], "strokes": s.sketch_polylines(i)}

    @app.post("/retrieve")
    def retrieve(body: RetrieveIn):
        s = svc()
        def run():
            emb, _, info = s.encode(body.model_dump())
            return {"results": s.retrieve(emb, body.k, body.exclude_ids, body.include_strokes), "input": info}
        return timed(run)

    @app.post("/predict")
    def predict(body: PredictIn):
        s = svc()
        def run():
            emb, _, info = s.encode(body.model_dump())
            return {"prediction": s.predict(emb, body.top_n, body.exclude_ids), "input": info}
        return timed(run)

    @app.post("/query")
    def query(body: QueryIn):
        """Prediction and top-k similar sketches from one encoder pass (what the frontend should call)."""
        s = svc()
        def run():
            emb, _, info = s.encode(body.model_dump())
            pred, results = s.query(emb, body.k, body.top_n, body.exclude_ids, body.include_strokes)
            return {"prediction": pred, "results": results, "input": info}
        return timed(run)

    @app.post("/classify")
    def classify(body: FrontendIn):
        """Drop-in endpoint for frontend/app.py: point its backend url here."""
        s = svc()
        if body.length is not None and body.length != len(body.points):
            raise HTTPException(422, f"length {body.length} != number of points {len(body.points)}")
        def run():
            emb, _, info = s.encode({"format": "stroke3", "strokes": body.points, "normalized": True})
            pred, results = s.query(emb, body.top_k, body.top_k, include_strokes=False)
            out = {"predictions": [{"label": p["label"], "score": p["score"]} for p in pred[pred["method"]]],
                   "method": pred["method"], "classifier": pred["classifier"], "knn": pred["knn"]}
            if body.include_neighbors:
                out["neighbors"] = [{"id": r["id"], "label": r["label"], "score": r["similarity"],
                                     "points": s.sketch_stroke3(r["db_index"])} for r in results]
            return out
        return timed(run)

    return app


app = create_app() if os.environ.get("RETRIEVAL_CONFIG") or os.environ.get("RETRIEVAL_CHECKPOINT") else None
