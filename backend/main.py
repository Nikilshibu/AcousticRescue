"""
AcousticRescue — FastAPI Backend
==================================
Online enhancement layer for AcousticRescue.

This server is NEVER in the critical path for core detection.
The app works completely without it.
It unlocks enhanced features when network is available:
    - Enhanced inference with Whisper Large
    - Annotated spectrogram explanations
    - Session cloud sync
    - Team coordination
    - OTA model updates

Run locally:
    uvicorn src.api.main:app --reload --port 8000

Deploy:
    Railway / Render — see docs/deployment.md

Author: Nikil Basil Shibu
License: MIT
"""

import os
import io
import base64
import uuid
import time
import logging
from typing import Optional
from contextlib import asynccontextmanager
import numpy as np
from fastapi import FastAPI, HTTPException, BackgroundTasks, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from src.pipeline.fast_pipeline import FastPipeline
from src.pipeline.fusion_engine import fuse_pipeline_results
from src.pipeline.explainer_router import ExplainerRouter, ConnectivityMonitor

# ── Logging ───────────────────────────────────────────────────────────────────

logging.basicConfig(
    level   = logging.INFO,
    format  = "%(asctime)s [%(levelname)s] %(name)s — %(message)s"
)
log = logging.getLogger("acousticrescue.api")

from contextlib import asynccontextmanager
@asynccontextmanager
async def lifespan(app: FastAPI):
    log.info("AcousticRescue API starting up...")
    try:
        get_pipeline()
        get_explainer_router()
        log.info("Pipeline warmed up successfully")
    except Exception as e:
        log.warning(f"Pipeline warmup failed: {e}")
    yield
    log.info("AcousticRescue API shutting down...")

# ── App Initialisation ────────────────────────────────────────────────────────
app = FastAPI(
    title       = "AcousticRescue API",
    description = (
        "Online enhancement layer for AcousticRescue. "
        "Core detection runs on-device — this API provides enhanced features "
        "when network is available."
    ),
    version     = "1.0.0",
    docs_url    = "/docs",
    redoc_url   = "/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins     = ["*"],   # Tighten in production
    allow_credentials = True,
    allow_methods     = ["*"],
    allow_headers     = ["*"],
)


# ── Pipeline Singleton ────────────────────────────────────────────────────────
# Initialised once at startup — not per request

_pipeline : Optional[FastPipeline]    = None
_router   : Optional[ExplainerRouter] = None


def get_pipeline() -> FastPipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = FastPipeline()
    return _pipeline


def get_explainer_router() -> ExplainerRouter:
    global _router
    if _router is None:
        _router = ExplainerRouter(
            connectivity_monitor=ConnectivityMonitor()
        )
    return _router


# ── Request / Response Schemas ────────────────────────────────────────────────

class InferenceRequest(BaseModel):
    audio_b64    : str            = Field(..., description="Base64 encoded WAV audio (3 seconds at 22050Hz)")
    session_id   : Optional[str] = Field(None, description="Session UUID for grouping detections")
    scan_number  : Optional[int] = Field(None, description="Scan number within session")
    location     : Optional[dict]= Field(None, description='GPS coords {"lat": float, "lng": float}')
    user_hint    : Optional[str] = Field(None, description='Environment hint e.g. "outdoor", "fire"')
    fire_mode    : bool           = Field(False, description="Force fire environment classification")


class SyncRequest(BaseModel):
    session_id   : str
    device_id    : str
    detections   : list          = Field(..., description="List of local detection records to sync")


class TeamSyncRequest(BaseModel):
    session_id   : str
    device_id    : str
    device_name  : str
    detection    : dict
    location     : Optional[dict] = None


class DetectionRecord(BaseModel):
    detection_id  : str
    session_id    : str
    timestamp     : float
    detected_class: str
    confidence    : float
    explanation   : Optional[dict] = None
    location      : Optional[dict] = None


# ── Utility Functions ─────────────────────────────────────────────────────────

def decode_audio(audio_b64: str) -> np.ndarray:
    """
    Decode base64 WAV audio to float32 numpy array.
    Handles both raw PCM and WAV container format.
    """
    try:
        audio_bytes = base64.b64decode(audio_b64)
        buf         = io.BytesIO(audio_bytes)

        try:
            import soundfile as sf
            audio, sr = sf.read(buf, dtype="float32")
            if audio.ndim > 1:
                audio = np.mean(audio, axis=1)  # Stereo → mono
        except Exception:
            # Fallback — treat as raw float32 PCM
            audio = np.frombuffer(audio_bytes, dtype=np.float32)

        # Normalise
        max_val = np.max(np.abs(audio))
        if max_val > 0:
            audio = audio / max_val

        return audio.astype(np.float32)

    except Exception as e:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid audio data: {str(e)}"
        )


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    """
    Health check endpoint.
    Used by the mobile app to determine online/offline mode.
    Returns 200 immediately — no pipeline required.
    """
    return {
        "status"   : "ok",
        "service"  : "AcousticRescue API",
        "version"  : "1.0.0",
        "timestamp": time.time(),
    }


@app.get("/")
async def root():
    """API root — basic info."""
    return {
        "service"    : "AcousticRescue API",
        "version"    : "1.0.0",
        "description": "Online enhancement layer — core detection runs on-device",
        "docs"       : "/docs",
        "health"     : "/health",
    }


@app.post("/inference/enhanced")
async def inference_enhanced(
    request  : InferenceRequest,
    pipeline : FastPipeline    = Depends(get_pipeline),
    router   : ExplainerRouter = Depends(get_explainer_router),
):
    """
    Server-side enhanced inference.

    Runs the full pipeline server-side with:
    - Whisper Large (vs Tiny on-device)
    - Enhanced explainer with annotated spectrogram
    - Full Claude API narrative explanation

    Use when the device wants richer analysis than on-device can provide.
    """
    start = time.time()
    log.info(f"Enhanced inference — session={request.session_id} scan={request.scan_number}")

    # Decode audio
    audio = decode_audio(request.audio_b64)

    # Run full pipeline
    try:
        pipeline_result = pipeline.run(
            audio      = audio,
            user_hint  = request.user_hint,
            fire_mode  = request.fire_mode,
        )
    except Exception as e:
        log.error(f"Pipeline error: {e}")
        raise HTTPException(status_code=500, detail=f"Pipeline error: {str(e)}")

    # Fusion
    fusion_result = fuse_pipeline_results(
        neural_result     = pipeline_result.get("neural_classification", {}),
        physics_result    = pipeline_result.get("detections", {}),
        background_result = pipeline_result.get("background_characterization", {}),
    )

    # Explanation — router handles online/offline automatically
    explanation = router.explain_from_pipeline(pipeline_result, fusion_result)

    # Detection record
    detection_id = str(uuid.uuid4())
    latency_ms   = round((time.time() - start) * 1000, 1)

    log.info(
        f"Enhanced inference complete — "
        f"class={fusion_result['final_class']} "
        f"conf={fusion_result['final_confidence']:.2f} "
        f"latency={latency_ms}ms"
    )

    return {
        "detection_id"   : detection_id,
        "session_id"     : request.session_id,
        "scan_number"    : request.scan_number,
        "detection"      : {
            "class"      : fusion_result["final_class"],
            "confidence" : fusion_result["final_confidence"],
            "alert_level": fusion_result["alert_level"],
            "environment": pipeline_result.get("environment", {}).get("label"),
            "timestamp"  : time.time(),
        },
        "explainer"      : {
            "summary"            : explanation["offline"]["summary"],
            "evidence"           : explanation["offline"]["evidence"],
            "false_positive_risk": explanation["offline"]["risk"],
            "risk_reasoning"     : explanation["offline"]["risk_reasoning"],
            "recommendation"     : explanation["offline"]["recommendation"],
            "component_scores"   : explanation["offline"]["components"],
            "narrative"          : explanation["online"]["explanation"],
            "narrative_source"   : explanation["online"]["source"],
            "mobile_card"        : explanation["mobile_card"],
        },
        "fusion"         : {
            "agreeing_count"    : fusion_result["agreeing_count"],
            "agreement_bonus"   : fusion_result["agreement_bonus"],
            "neural_score"      : fusion_result["neural_score"],
            "physics_score"     : fusion_result["physics_score"],
            "whisper_score"     : fusion_result["whisper_score"],
            "suppression_applied": fusion_result["suppression_applied"],
            "reasoning"         : fusion_result["reasoning"],
        },
        "acoustic"       : {
            "breathing_hz"      : fusion_result.get("breathing_hz"),
            "formants"          : fusion_result.get("formants", []),
            "dominant_noise_hz" : fusion_result.get("dominant_noise_hz"),
            "snr_db"            : pipeline_result.get("detections", {}).get("snr_db"),
            "environment_rt60"  : (pipeline_result.get("environment", {})
                                   .get("measurements", {})
                                   .get("rt60_sec")),
        },
        "meta"           : {
            "latency_ms" : latency_ms,
            "mode"       : explanation["mode"],
            "pipeline_stages": pipeline_result.get("stage_times", {}),
        }
    }


@app.post("/inference/classify")
async def inference_classify(
    request  : InferenceRequest,
    pipeline : FastPipeline = Depends(get_pipeline),
):
    """
    Lightweight classification only — no explanation, no narrative.
    Faster than /inference/enhanced.
    Use when the app only needs the class + confidence for a quick scan.
    """
    audio = decode_audio(request.audio_b64)

    try:
        pipeline_result = pipeline.run(
            audio     = audio,
            user_hint = request.user_hint,
            fire_mode = request.fire_mode,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    fusion_result = fuse_pipeline_results(
        neural_result     = pipeline_result.get("neural_classification", {}),
        physics_result    = pipeline_result.get("detections", {}),
        background_result = pipeline_result.get("background_characterization", {}),
    )

    return {
        "class"      : fusion_result["final_class"],
        "confidence" : fusion_result["final_confidence"],
        "alert_level": fusion_result["alert_level"],
        "human_count": pipeline_result.get("detections", {}).get("human_count", 0),
        "latency_ms" : pipeline_result.get("total_time_ms"),
    }


@app.post("/explainer/annotate")
async def explainer_annotate(
    request : InferenceRequest,
    pipeline: FastPipeline    = Depends(get_pipeline),
    router  : ExplainerRouter = Depends(get_explainer_router),
):
    """
    Returns annotated explanation for an audio clip.
    Runs both offline (evidence) and online (narrative) explainers.
    Does not return a 3D figure — use /inference/enhanced for that.
    """
    audio           = decode_audio(request.audio_b64)
    pipeline_result = pipeline.run(audio=audio, user_hint=request.user_hint)
    fusion_result   = fuse_pipeline_results(
        neural_result     = pipeline_result.get("neural_classification", {}),
        physics_result    = pipeline_result.get("detections", {}),
        background_result = pipeline_result.get("background_characterization", {}),
    )
    explanation = router.explain_from_pipeline(pipeline_result, fusion_result)

    return {
        "detected_class"     : explanation["detected_class"],
        "confidence"         : explanation["confidence"],
        "mode"               : explanation["mode"],
        "offline_summary"    : explanation["offline"]["summary"],
        "evidence"           : explanation["offline"]["evidence"],
        "risk"               : explanation["offline"]["risk"],
        "recommendation"     : explanation["offline"]["recommendation"],
        "narrative"          : explanation["online"]["explanation"],
        "mobile_card"        : explanation["mobile_card"],
        "components"         : explanation["offline"]["components"],
    }


@app.post("/session/sync")
async def session_sync(
    request          : SyncRequest,
    background_tasks : BackgroundTasks,
):
    """
    Sync local detection sessions to cloud.
    Accepts a batch of local detection records.
    Returns sync confirmation with any server-side enrichments.

    Processing happens in background — response is immediate.
    """
    sync_id    = str(uuid.uuid4())
    received   = len(request.detections)

    # Process sync in background — don't block the response
    background_tasks.add_task(
        _process_sync,
        sync_id    = sync_id,
        session_id = request.session_id,
        device_id  = request.device_id,
        detections = request.detections,
    )

    log.info(f"Sync received — session={request.session_id} records={received}")

    return {
        "sync_id"   : sync_id,
        "received"  : received,
        "status"    : "queued",
        "message"   : f"{received} detection(s) queued for processing",
    }


@app.get("/session/{session_id}")
async def get_session(session_id: str):
    """
    Retrieve a synced session with full detection history.
    Returns all detections for the session ordered by timestamp.
    """
    # In production this queries the database
    # Placeholder response for now
    return {
        "session_id": session_id,
        "status"    : "not_found",
        "message"   : "Session storage not yet configured — coming in Phase 2.6",
    }


@app.post("/report/generate")
async def report_generate(request: dict):
    """
    Generate a shareable PDF report of a detection session.
    Returns a download URL valid for 24 hours.
    """
    # Placeholder — full implementation in Phase 2.7
    return {
        "status" : "not_implemented",
        "message": "PDF report generation coming in Phase 2.7",
    }


@app.get("/model/version")
async def model_version():
    """
    Check current model version.
    Used by the app to determine if an OTA update is available.
    """
    return {
        "current_version" : "1.0.0",
        "release_date"    : "2026-03-23",
        "update_available": False,
        "changelog"       : "Initial release — ResNet38 + Conformer Phase 1 weights",
    }


@app.get("/model/download")
async def model_download():
    """
    OTA model weight download endpoint.
    Returns a signed URL to download the latest ONNX weights.
    """
    # Placeholder — requires cloud storage setup
    return {
        "status" : "not_implemented",
        "message": "OTA model updates coming in Phase 2.8",
    }


@app.post("/team/sync")
async def team_sync(request: TeamSyncRequest):
    """
    Multi-device team coordination.
    Broadcasts a detection to all devices in the same session.
    Real-time via WebSocket in production — REST polling for Phase 1.
    """
    return {
        "status"     : "received",
        "session_id" : request.session_id,
        "device_id"  : request.device_id,
        "message"    : "Team sync via WebSocket coming in Phase 2.9",
    }


# ── Background Tasks ──────────────────────────────────────────────────────────

async def _process_sync(
    sync_id    : str,
    session_id : str,
    device_id  : str,
    detections : list,
):
    """
    Background task to process synced detections.
    In production: writes to database, triggers any server-side enrichment.
    """
    log.info(
        f"Processing sync — sync_id={sync_id} "
        f"session={session_id} records={len(detections)}"
    )
    # Database writes go here in Phase 2.6
    await _async_sleep(0)   # Placeholder


async def _async_sleep(seconds: float):
    import asyncio
    await asyncio.sleep(seconds)


# ── Error Handlers ─────────────────────────────────────────────────────────────

@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    log.error(f"Unhandled exception: {exc}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={
            "error"  : "Internal server error",
            "detail" : str(exc),
            "service": "AcousticRescue API"
        }
    )
# ── Dev Entry Point ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host    = "0.0.0.0",
        port    = int(os.environ.get("PORT", 8000)),
        reload  = True,
        log_level="info"
    )
