"""FastAPI app: serves the UI and runs clip jobs in the background."""
from __future__ import annotations

import os
import threading
import uuid
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from clipper import Segment, download_video, make_clip

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FRONTEND_DIR = os.path.join(BASE_DIR, "frontend")
DATA_DIR = os.path.join(BASE_DIR, "data")
CACHE_DIR = os.path.join(DATA_DIR, "downloads")
OUTPUT_DIR = os.path.join(DATA_DIR, "output")

for d in (CACHE_DIR, OUTPUT_DIR):
    os.makedirs(d, exist_ok=True)

app = FastAPI(title="YouTube Clipper")


# --- request/response models ----------------------------------------------

class SegmentIn(BaseModel):
    start: str | float
    end: str | float


class ClipRequest(BaseModel):
    url: str
    segments: list[SegmentIn]


# --- in-memory job store ---------------------------------------------------

class Job:
    def __init__(self, job_id: str):
        self.id = job_id
        self.status = "queued"   # queued | downloading | clipping | done | error
        self.message = ""
        self.output_file: Optional[str] = None
        self.title: Optional[str] = None


JOBS: dict[str, Job] = {}
JOBS_LOCK = threading.Lock()


def _run_job(job: Job, url: str, segments: list[Segment]):
    try:
        job.status = "downloading"

        def hook(d):
            if d.get("status") == "downloading":
                pct = d.get("_percent_str", "").strip()
                job.message = f"Downloading source video {pct}".strip()
            elif d.get("status") == "finished":
                job.message = "Download finished, preparing to clip"

        input_path, info = download_video(url, CACHE_DIR, progress_hook=hook)
        job.title = info.get("title")

        job.status = "clipping"
        job.message = f"Clipping {len(segments)} segment(s)"
        out_path = os.path.join(OUTPUT_DIR, f"{job.id}.mp4")
        make_clip(input_path, segments, out_path)

        job.output_file = out_path
        job.status = "done"
        job.message = "Clip ready"
    except Exception as exc:  # surface the real error to the UI
        job.status = "error"
        job.message = str(exc)


# --- API -------------------------------------------------------------------

@app.post("/api/clip")
def create_clip(req: ClipRequest):
    if not req.segments:
        raise HTTPException(400, "at least one segment is required")
    try:
        segments = [Segment.from_raw(s.start, s.end) for s in req.segments]
    except ValueError as exc:
        raise HTTPException(400, str(exc))

    job = Job(uuid.uuid4().hex)
    with JOBS_LOCK:
        JOBS[job.id] = job

    threading.Thread(
        target=_run_job, args=(job, req.url, segments), daemon=True
    ).start()
    return {"job_id": job.id}


@app.get("/api/jobs/{job_id}")
def job_status(job_id: str):
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(404, "job not found")
    return {
        "id": job.id,
        "status": job.status,
        "message": job.message,
        "title": job.title,
        "download_url": f"/api/jobs/{job.id}/download"
        if job.status == "done"
        else None,
    }


@app.get("/api/jobs/{job_id}/download")
def download(job_id: str):
    job = JOBS.get(job_id)
    if not job or job.status != "done" or not job.output_file:
        raise HTTPException(404, "clip not ready")
    safe_title = "".join(
        c for c in (job.title or "clip") if c.isalnum() or c in " -_"
    ).strip() or "clip"
    return FileResponse(
        job.output_file,
        media_type="video/mp4",
        filename=f"{safe_title}.mp4",
    )


# Serve the frontend at root (mounted last so /api routes win).
app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
