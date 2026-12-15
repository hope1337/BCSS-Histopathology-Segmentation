"""FastAPI backend for the BCSS interactive segmentation demo."""
from __future__ import annotations

import os
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from fastapi import FastAPI, HTTPException, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from inference import (
    CLASS_KEYS, DATA_DIR, MODEL_ORDER, MODELS, ResultStore, VAL_IMG, VAL_MASK,
    ModelManager, compute_metrics, get_sample, load_gt5, load_image, load_samples,
    render_boundary, render_error, render_layer,
)

FRONTEND_DIST = Path(__file__).resolve().parents[1] / "frontend" / "dist"

manager = ModelManager()
store = ResultStore()
gt_layer_cache: dict[str, bytes] = {}
cache_lock = threading.Lock()
infer_lock = threading.Lock()
state = {"status": "loading", "ready": False, "error": None, "load_seconds": None}


def _boot_models():
    try:
        state["status"] = "loading"
        manager.load_all()
        state["load_seconds"] = round(manager.load_seconds or 0.0, 1)
        manager.warmup()
        state["status"] = "ready"
        state["ready"] = True
        print("[demo] Backend ready.", flush=True)
    except Exception as exc:  # pragma: no cover
        state["status"] = "error"
        state["error"] = repr(exc)
        print(f"[demo] Model boot failed: {exc!r}", flush=True)


@asynccontextmanager
async def lifespan(app: FastAPI):
    t = threading.Thread(target=_boot_models, name="model-boot", daemon=True)
    t.start()
    yield


app = FastAPI(title="BCSS Segmentation Demo API", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _wait_ready(timeout: float = 180.0) -> None:
    if state["ready"]:
        return
    if state["status"] == "error":
        raise HTTPException(status_code=503, detail=f"Models failed to load: {state['error']}")
    deadline = time.time() + timeout
    while time.time() < deadline:
        if state["ready"]:
            return
        if state["status"] == "error":
            raise HTTPException(status_code=503, detail=f"Models failed to load: {state['error']}")
        time.sleep(0.2)
    raise HTTPException(status_code=503, detail="Models are still loading, please retry shortly")


def _public_model(mid: str) -> dict:
    m = MODELS[mid]
    return {
        "id": m["id"],
        "name": m["name"],
        "label_short": m["label_short"],
        "workstream": m["workstream"],
        "role": m["role"],
        "role_detail": m["role_detail"],
        "description": m["description"],
        "params_m": m["params_m"],
        "context": m["context"],
        "reference": m["reference"],
    }


@app.get("/api/health")
def health():
    return {
        "status": state["status"],
        "ready": state["ready"],
        "error": state["error"],
        "load_seconds": state["load_seconds"],
        "device": str(manager.device),
        "gpu": manager.device.type == "cuda",
    }


@app.get("/api/models")
def models():
    tabs = {
        "A": {
            "id": "A",
            "name": "Workstream A",
            "headline": "Frozen PFM vs full fine-tuning",
            "repo": "bcss_study",
            "tagline": "20-class protocol on BCSS_512 with cross-site evaluation",
            "description": (
                "Pre-registered 20-class study on BCSS_512 (12 CORE classes) with cross-site 5-fold CV "
                "and official S2 evaluation. Demo scores use the harmonised 5-class map from the combined report."
            ),
            "chips": ["20-class protocol", "Cross-site CV", "3 seeds on official test"],
            "models": ["unet_r34_a", "segformer_b2", "pfm_adapter"],
        },
        "B": {
            "id": "B",
            "name": "Workstream B",
            "headline": "Leak-free 5-class benchmark",
            "repo": "BCSS-Histopathology-Segmentation",
            "tagline": "Hospital-level split, ablation and multi-scale ensembling",
            "description": (
                "Hospital-level split on BCSS_256 (5 classes: Tumor, Stroma, Inflammatory, Necrosis, Other), "
                "systematic ablation of loss, context, augmentation and ensembling."
            ),
            "chips": ["5-class native", "0% patient leakage", "Official 6-hospital test"],
            "models": ["unet_r34_b", "segformer_b3", "ensemble_c"],
        },
    }
    return {
        "models": [_public_model(mid) for mid in MODEL_ORDER],
        "model_map": {mid: _public_model(mid) for mid in MODEL_ORDER},
        "tabs": tabs,
        "classes": [{"key": k, "label": {"tumor": "Tumor", "stroma": "Stroma", "inflammatory": "Inflammatory", "necrosis": "Necrosis", "other": "Other"}[k]} for k in CLASS_KEYS],
        "presets": [
            {"label": "U-Net R34 (B) vs SegFormer-B2", "a": "unet_r34_b", "b": "segformer_b2"},
            {"label": "SegFormer-B2 vs PFM-Adapter", "a": "segformer_b2", "b": "pfm_adapter"},
            {"label": "U-Net R34 (B) vs Ensemble C", "a": "unet_r34_b", "b": "ensemble_c"},
            {"label": "U-Net R34 (A) vs SegFormer-B2", "a": "unet_r34_a", "b": "segformer_b2"},
        ],
    }


@app.get("/api/samples")
def api_samples():
    samples = load_samples()
    if not samples:
        return JSONResponse({"samples": [], "total": 0, "error": "demo_samples.json missing"}, status_code=503)
    good = [s for s in samples if s["group"] == "good"]
    hard = [s for s in samples if s["group"] == "hard"]
    return {
        "samples": samples,
        "total": len(samples),
        "good_count": len(good),
        "hard_count": len(hard),
        "hard_start_index": len(good),
    }


@app.get("/api/samples/{sample_id}/image")
def sample_image(sample_id: str):
    try:
        s = get_sample(sample_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="Unknown sample")
    path = VAL_IMG / s["filename"]
    if not path.exists():
        raise HTTPException(status_code=404, detail="Image missing on disk")
    return FileResponse(path, media_type="image/png", headers={"Cache-Control": "public, max-age=86400"})


@app.get("/api/samples/{sample_id}/gt.png")
def sample_gt_layer(sample_id: str):
    try:
        s = get_sample(sample_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="Unknown sample")
    with cache_lock:
        blob = gt_layer_cache.get(sample_id)
    if blob is None:
        gt = load_gt5(s["filename"])
        blob = render_layer(gt, "gt")
        with cache_lock:
            gt_layer_cache[sample_id] = blob
    return Response(content=blob, media_type="image/png", headers={"Cache-Control": "public, max-age=86400"})


@app.get("/api/results/{rid}/{name}")
def result_image(rid: str, name: str):
    if not name.endswith(".png"):
        raise HTTPException(status_code=404, detail="Not found")
    key = name[:-4]
    if key not in ("pred", "error", "boundary"):
        raise HTTPException(status_code=404, detail="Not found")
    blob = store.get(rid, key)
    if blob is None:
        raise HTTPException(status_code=404, detail="Result expired or unknown")
    return Response(content=blob, media_type="image/png", headers={"Cache-Control": "public, max-age=3600"})


def _run_inference(sample_id: str, model_id: str) -> dict:
    if model_id not in MODELS:
        raise HTTPException(status_code=400, detail=f"Unknown model: {model_id}")
    try:
        sample = get_sample(sample_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="Unknown sample")
    _wait_ready()
    with infer_lock:
        img = load_image(sample["filename"])
        gt = load_gt5(sample["filename"])
        pred, ms = manager.predict_single(model_id, img)
        metrics = compute_metrics(gt, pred)
        blobs = {
            "pred": render_layer(pred, "pred"),
            "error": render_error(gt, pred),
            "boundary": render_boundary(pred),
        }
        rid = store.put(blobs)
    return {
        "result_id": rid,
        "sample_id": sample_id,
        "model_id": model_id,
        "model": _public_model(model_id),
        "images": {
            "input": f"/api/samples/{sample_id}/image",
            "gt": f"/api/samples/{sample_id}/gt.png",
            "pred": f"/api/results/{rid}/pred.png",
            "error": f"/api/results/{rid}/error.png",
            "boundary": f"/api/results/{rid}/boundary.png",
        },
        "metrics": metrics,
        "inference_ms": round(ms, 1),
        "device": str(manager.device),
    }


class InferRequest(BaseModel):
    sample_id: str
    model_id: str


class CompareRequest(BaseModel):
    sample_id: str
    model_a: str
    model_b: str


@app.post("/api/infer")
def infer(req: InferRequest):
    return _run_inference(req.sample_id, req.model_id)


@app.post("/api/compare")
def compare(req: CompareRequest):
    res_a = _run_inference(req.sample_id, req.model_a)
    res_b = _run_inference(req.sample_id, req.model_b)
    ma, mb = res_a["metrics"], res_b["metrics"]
    return {
        "sample_id": req.sample_id,
        "a": res_a,
        "b": res_b,
        "delta": {
            "miou": (mb["miou"] - ma["miou"]) if (mb["miou"] is not None and ma["miou"] is not None) else None,
            "mdice": (mb["mdice"] - ma["mdice"]) if (mb["mdice"] is not None and ma["mdice"] is not None) else None,
            "pixel_acc": mb["pixel_acc"] - ma["pixel_acc"],
            "inference_ms": res_b["inference_ms"] - res_a["inference_ms"],
        },
    }


# ---------------------------------------------------------------------------
# Static frontend (production build)
# ---------------------------------------------------------------------------
if FRONTEND_DIST.exists():
    assets_dir = FRONTEND_DIST / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    @app.get("/")
    def index():
        return FileResponse(FRONTEND_DIST / "index.html")

    @app.get("/{full_path:path}")
    def spa_fallback(full_path: str):
        if full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="Not found")
        candidate = FRONTEND_DIST / full_path
        if candidate.exists() and candidate.is_file():
            return FileResponse(candidate)
        return FileResponse(FRONTEND_DIST / "index.html")
else:
    @app.get("/")
    def index_dev():
        return {
            "message": "BCSS demo backend is running. Build the frontend (npm run build) or run the Vite dev server on :5173.",
            "api": ["/api/health", "/api/models", "/api/samples"],
        }
