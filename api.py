"""FastAPI surface for the Ndeko agent."""

import os
import uuid
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel

from agent import RECOMMENDATION_AUDIO_PATH, run_diagnosis
from db import sites_collection

app = FastAPI(title="Ndeko — Telecom Field Agent")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class DiagnoseRequest(BaseModel):
    site_id: str
    current_load_kw: float


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/sites")
def list_sites() -> list[dict]:
    return list(sites_collection.find({}, {"_id": 0}))


@app.post("/diagnose")
def diagnose(req: DiagnoseRequest) -> dict:
    thread_id = f"diagnose-{req.site_id}-{uuid.uuid4().hex[:8]}"
    result = run_diagnosis(req.site_id, req.current_load_kw, thread_id=thread_id)

    if result.get("site_context", {}).get("error"):
        raise HTTPException(status_code=404, detail=result["site_context"]["error"])

    audio_url = "/audio" if Path(RECOMMENDATION_AUDIO_PATH).exists() else None

    return {
        "recommendation": result.get("final_recommendation", ""),
        "site_context": result.get("site_context", {}),
        "relevant_sops": result.get("relevant_sops", []),
        "meter_analysis": result.get("meter_analysis", {}),
        "audio_url": audio_url,
    }


@app.get("/audio")
def audio() -> FileResponse:
    if not Path(RECOMMENDATION_AUDIO_PATH).exists():
        raise HTTPException(status_code=404, detail="No audio available yet")
    return FileResponse(RECOMMENDATION_AUDIO_PATH, media_type="audio/mpeg")


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    frontend = Path(__file__).parent / "frontend" / "index.html"
    if not frontend.exists():
        return HTMLResponse("<h1>Ndeko</h1><p>frontend/index.html missing</p>", status_code=200)
    return HTMLResponse(frontend.read_text(encoding="utf-8"))
