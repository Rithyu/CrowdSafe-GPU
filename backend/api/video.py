"""Video-driven evacuation scenario: upload (or generate a synthetic stand-in for)
a crowd video, detect where people are, simulate every exit on/off combination
against that observed crowd through the real native engine, and recommend whichever
configuration clears the crowd fastest/safest — then hand back a live session seeded
with that same crowd and exit plan so the frontend can watch it actually play out.
"""
from __future__ import annotations

import os
import shutil
import uuid

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from typing import Literal

from core import venues
from core.simulation_runtime import manager
from optimization.exit_search import search_exit_configurations
from schemas.video import AnalyzeVideoResponse, ScenarioResultOut, SyntheticVideoRequest
from video_analysis import crowd_state, detector, synthetic
from video_analysis.crowd_state import CALIBRATION_NOTE

router = APIRouter(prefix="/api/video", tags=["video"])

STORAGE_DIR = os.path.join(os.path.dirname(__file__), "..", "storage", "videos")
os.makedirs(STORAGE_DIR, exist_ok=True)


def _run_pipeline(
    video_url: str,
    preview_url: str,
    venue_id: str,
    engine: str,
    seed: int,
    detection: detector.DetectionResult,
) -> AnalyzeVideoResponse:
    venue = venues.get_venue(venue_id)
    xs, ys = crowd_state.positions_from_detections(detection, venue)
    if not xs:
        raise HTTPException(
            status_code=422, detail="No people were detected in the video; nothing to simulate."
        )

    # The exit search runs the engine to completion once per candidate combination
    # (up to ~15-31 full runs), not interactively — at the crowd sizes this pipeline
    # deals with, OpenMP already outperforms CUDA (fixed per-step launch overhead
    # dominates below a few thousand agents, see docs/PROGRESS.md's benchmark table),
    # so the search always uses OpenMP regardless of which engine the live replay
    # afterwards is asked to use.
    try:
        results = search_exit_configurations(venue, xs, ys, engine="openmp", seed=seed)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    if not results:
        raise HTTPException(status_code=422, detail="Venue has no exits to evaluate.")

    best = results[0]
    try:
        session = manager.create(venue_id, len(xs), engine, seed, initial_positions=(xs, ys))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    session.set_exit_mask(set(best.open_exits))

    return AnalyzeVideoResponse(
        session_id=session.id,
        venue=session.venue_dict(),
        engine=session.engine_name,
        agent_count=session.agent_count,
        detection_mode=detection.mode,
        detection_note=detection.note,
        calibration_note=CALIBRATION_NOTE,
        frame_width=detection.frame_width,
        frame_height=detection.frame_height,
        sampled_frames=detection.total_frames_sampled,
        video_url=video_url,
        preview_url=preview_url,
        results=[ScenarioResultOut(**vars(r)) for r in results],
        recommended_index=0,
    )


@router.post("/synthetic", response_model=AnalyzeVideoResponse)
def analyze_synthetic(req: SyntheticVideoRequest):
    venue_probe = venues.get_venue(req.venue_id)
    video_id = uuid.uuid4().hex[:12]
    video_filename = f"synthetic_{video_id}.mp4"
    gif_filename = f"synthetic_{video_id}.gif"
    video_path = os.path.join(STORAGE_DIR, video_filename)
    gif_path = os.path.join(STORAGE_DIR, gif_filename)
    synthetic.generate_synthetic_crowd_video(
        video_path, gif_path, venue_probe.width, venue_probe.height, num_people=req.num_people, seed=req.seed
    )
    detection = detector.detect_synthetic_markers(video_path, marker_radius_px=synthetic.MARKER_RADIUS_PX)
    return _run_pipeline(
        f"/media/videos/{video_filename}",
        f"/media/videos/{gif_filename}",
        req.venue_id,
        req.engine,
        req.seed,
        detection,
    )


@router.post("/upload", response_model=AnalyzeVideoResponse)
async def analyze_upload(
    venue_id: Literal["concert_hall", "shopping_mall", "university_building"] = Form(...),
    engine: Literal["sequential", "openmp", "cuda"] = Form("openmp"),
    seed: int = Form(42),
    file: UploadFile = File(...),
):
    video_id = uuid.uuid4().hex[:12]
    ext = os.path.splitext(file.filename or "")[1] or ".mp4"
    filename = f"upload_{video_id}{ext}"
    path = os.path.join(STORAGE_DIR, filename)
    with open(path, "wb") as f:
        shutil.copyfileobj(file.file, f)
    detection = detector.detect_people_yolo(path)
    video_url = f"/media/videos/{filename}"
    return _run_pipeline(video_url, video_url, venue_id, engine, seed, detection)
