from __future__ import annotations

from typing import Literal, Optional
from pydantic import BaseModel, Field


class SyntheticVideoRequest(BaseModel):
    venue_id: Literal["concert_hall", "shopping_mall", "university_building"] = "concert_hall"
    num_people: int = Field(default=60, ge=2, le=2000)
    engine: Literal["sequential", "openmp", "cuda"] = "openmp"
    seed: int = 7


class ScenarioResultOut(BaseModel):
    open_exits: list[int]
    blocked_exits: list[int]
    cleared: bool
    steps: int
    sim_time: float
    evacuated: int
    remaining: int
    peak_max_density: float
    peak_mean_density: float


class AnalyzeVideoResponse(BaseModel):
    session_id: str
    venue: dict
    engine: str
    agent_count: int
    detection_mode: Literal["yolo", "motion", "synthetic_markers"]
    detection_note: Optional[str] = None
    calibration_note: str
    frame_width: int
    frame_height: int
    sampled_frames: int
    video_url: str
    # Always browser-renderable (an <img>-displayable .gif for the synthetic stand-in,
    # since OpenCV's local build has no H.264 encoder for a browser-playable .mp4 —
    # see video_analysis/synthetic.py; the original file itself for a real upload).
    preview_url: str
    results: list[ScenarioResultOut]
    recommended_index: int = 0
