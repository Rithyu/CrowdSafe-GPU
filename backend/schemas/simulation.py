from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field


class CreateSessionRequest(BaseModel):
    venue_id: Literal["concert_hall", "shopping_mall", "university_building"] = "concert_hall"
    agent_count: int = Field(default=300, ge=1, le=100_000)
    engine: Literal["sequential", "openmp", "cuda"] = "cuda"
    seed: int = 42


class CreateSessionResponse(BaseModel):
    session_id: str
    venue: dict
    engine: str
    agent_count: int


class ControlRequest(BaseModel):
    action: Literal["start", "pause", "reset"]


class SwitchEngineRequest(BaseModel):
    engine: Literal["sequential", "openmp", "cuda"]


class ExitControlRequest(BaseModel):
    exit_index: int
    blocked: bool


class HazardRequest(BaseModel):
    x: float
    y: float
    radius: float = Field(default=2.0, gt=0)
    intensity: float = Field(default=1.0, ge=0, le=1)
