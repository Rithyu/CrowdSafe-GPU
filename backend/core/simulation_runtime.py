"""Owns live SimulationSession objects and steps them. The backend is the source of
truth for simulation state (section 18): the frontend never computes agent positions
itself, it only renders whatever this module streams out, and whatever this module
streams out came from an actual native_engine step() call.
"""
from __future__ import annotations

import sys
import os
import threading
import uuid
from typing import Dict, Optional

_NATIVE_DIR = os.path.join(os.path.dirname(__file__), "_native")
if _NATIVE_DIR not in sys.path:
    sys.path.insert(0, _NATIVE_DIR)

import crowdsafe_native as cn  # noqa: E402

from . import venues  # noqa: E402

ENGINE_KIND_MAP = {
    "sequential": cn.EngineKind.Sequential,
    "openmp": cn.EngineKind.OpenMP,
    "cuda": cn.EngineKind.Cuda,
}


def available_engines() -> list[str]:
    names = ["sequential", "openmp"]
    if cn.cuda_available():
        names.append("cuda")
    return names


def _venue_to_dict(v: cn.Venue) -> dict:
    return {
        "id": v.id,
        "width": v.width,
        "height": v.height,
        "walls": [[w.x1, w.y1, w.x2, w.y2] for w in v.walls],
        "obstacles": [[o.x, o.y, o.radius] for o in v.obstacles],
        "exits": [[e.id, e.x1, e.y1, e.x2, e.y2, e.capacity, e.blocked] for e in v.exits],
        "hazards": [[h.id, h.x, h.y, h.radius, h.intensity, h.active] for h in v.hazards],
    }


class SimulationSession:
    def __init__(
        self,
        session_id: str,
        venue_id: str,
        agent_count: int,
        engine: str,
        seed: int = 42,
        initial_positions: Optional[tuple[list[float], list[float]]] = None,
    ):
        if engine not in ENGINE_KIND_MAP:
            raise ValueError(f"Unknown engine: {engine}")
        if engine == "cuda" and not cn.cuda_available():
            raise ValueError("CUDA requested but no CUDA device is available on this machine")

        self.id = session_id
        self.venue_id = venue_id
        # initial_positions, when given (video-seeded sessions), is the source of truth
        # for how many agents exist and where they start — agent_count is derived from
        # it rather than independently specified, so reset()/engine-switch always
        # reproduce the same observed crowd instead of a fresh random spawn.
        self._initial_positions = initial_positions
        self.agent_count = len(initial_positions[0]) if initial_positions else agent_count
        self.seed = seed
        self.engine_name = engine
        self.running = False
        self.step_count = 0
        self.cfg = cn.SimConfig()
        self.lock = threading.Lock()

        self._venue = venues.get_venue(venue_id)
        self._engine = cn.Engine(ENGINE_KIND_MAP[engine])
        self._engine.set_venue(self._venue)
        self._spawn(self._engine)

    def _spawn(self, engine: "cn.Engine") -> None:
        if self._initial_positions is not None:
            xs, ys = self._initial_positions
            state = cn.make_agent_state_from_positions(xs, ys, self._venue, self.seed)
            engine.load_agent_state(state)
        else:
            engine.spawn_agents(self.agent_count, self.seed)

    def venue_dict(self) -> dict:
        return _venue_to_dict(self._venue)

    def switch_engine(self, engine: str) -> None:
        if engine not in ENGINE_KIND_MAP:
            raise ValueError(f"Unknown engine: {engine}")
        if engine == "cuda" and not cn.cuda_available():
            raise ValueError("CUDA requested but no CUDA device is available on this machine")
        with self.lock:
            new_engine = cn.Engine(ENGINE_KIND_MAP[engine])
            new_engine.set_venue(self._venue)
            self._spawn(new_engine)
            self._engine = new_engine
            self.engine_name = engine
            self.step_count = 0

    def reset(self) -> None:
        with self.lock:
            self._engine.set_venue(self._venue)
            self._spawn(self._engine)
            self.step_count = 0
            self.running = False

    def set_exit_mask(self, open_indices: set[int]) -> None:
        """Blocks every exit not in open_indices, opens every one that is. Used to
        apply a recommended exit configuration (from optimization/exit_search.py) onto
        a freshly created session so its live replay matches whichever combination the
        search found best, rather than every exit defaulting open."""
        with self.lock:
            for i, ex in enumerate(self._venue.exits):
                ex.blocked = i not in open_indices
            self._engine.set_venue(self._venue)

    def set_exit_blocked(self, exit_index: int, blocked: bool) -> None:
        with self.lock:
            if 0 <= exit_index < len(self._venue.exits):
                self._venue.exits[exit_index].blocked = blocked
                self._engine.set_venue(self._venue)

    def set_hazard(self, x: float, y: float, radius: float, intensity: float) -> None:
        with self.lock:
            hazard = cn.Hazard(len(self._venue.hazards), x, y, radius, intensity, True)
            self._venue.hazards = list(self._venue.hazards) + [hazard]
            self._engine.set_venue(self._venue)

    def clear_hazards(self) -> None:
        with self.lock:
            self._venue.hazards = []
            self._engine.set_venue(self._venue)

    def step(self) -> None:
        with self.lock:
            self._engine.step(self.cfg)
            self.step_count += 1

    def snapshot(self) -> dict:
        with self.lock:
            agents = self._engine.agents()
            metrics = self._engine.last_metrics()
            assigned = agents["assigned_exit"]
            evacuated = agents["evacuated"].astype(bool)
            # Per-exit evacuated counts, computed here (not on the frontend) since the
            # full per-agent assigned_exit array would otherwise need to ride along on
            # every websocket frame just for this. Lets the UI show "how many left
            # through which door" live, not just the aggregate evacuated/remaining
            # totals the engine already reported.
            exit_evacuated_counts = [
                int(((assigned == i) & evacuated).sum()) for i in range(len(self._venue.exits))
            ]
            return {
                "type": "state",
                "step": self.step_count,
                "sim_time": metrics.sim_time,
                "engine": self._engine.name(),
                "last_step_ms": self._engine.last_step_millis(),
                "evacuated": metrics.evacuated_count,
                "remaining": metrics.remaining_count,
                "max_density": metrics.max_cell_density,
                "mean_density": metrics.mean_cell_density,
                "running": self.running,
                "exit_evacuated_counts": exit_evacuated_counts,
                "agents": {
                    "count": int(agents["count"]),
                    "pos_x": agents["pos_x"].tolist(),
                    "pos_y": agents["pos_y"].tolist(),
                    "radius": agents["radius"].tolist(),
                    "evacuated": agents["evacuated"].tolist(),
                },
            }


class SessionManager:
    def __init__(self):
        self._sessions: Dict[str, SimulationSession] = {}
        self._lock = threading.Lock()

    def create(
        self,
        venue_id: str,
        agent_count: int,
        engine: str,
        seed: int = 42,
        initial_positions: Optional[tuple[list[float], list[float]]] = None,
    ) -> SimulationSession:
        session_id = uuid.uuid4().hex[:12]
        session = SimulationSession(session_id, venue_id, agent_count, engine, seed, initial_positions)
        with self._lock:
            self._sessions[session_id] = session
        return session

    def get(self, session_id: str) -> Optional[SimulationSession]:
        return self._sessions.get(session_id)

    def delete(self, session_id: str) -> None:
        with self._lock:
            self._sessions.pop(session_id, None)


manager = SessionManager()
