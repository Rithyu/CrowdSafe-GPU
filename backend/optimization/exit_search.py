"""Exit-configuration search: given an observed/estimated crowd (positions produced by
video_analysis) and a venue, this re-runs the real native engine once per candidate set
of open exits and ranks the outcomes by actual simulated evacuation time and crowd
density, instead of the system just spawning one arbitrary scenario and showing
whatever happens. This is the "Strategy A vs alternatives" comparison from section 13/14
of the spec, scoped to exit on/off combinations rather than a full multi-objective
routing optimizer (capacity/congestion/hazard-aware assignment strategies B-F still only
exist as the single nearest-exit baseline inside the engine itself).
"""
from __future__ import annotations

import itertools
import sys
import os
from dataclasses import dataclass

_NATIVE_DIR = os.path.join(os.path.dirname(__file__), "..", "core", "_native")
if _NATIVE_DIR not in sys.path:
    sys.path.insert(0, _NATIVE_DIR)

import crowdsafe_native as cn  # noqa: E402

ENGINE_KIND_MAP = {
    "sequential": cn.EngineKind.Sequential,
    "openmp": cn.EngineKind.OpenMP,
    "cuda": cn.EngineKind.Cuda,
}

MAX_SEARCH_STEPS = 1800  # 1800 * 0.08s dt = 144s simulated horizon before giving up


@dataclass
class ScenarioResult:
    open_exits: list[int]
    blocked_exits: list[int]
    cleared: bool
    steps: int
    sim_time: float
    evacuated: int
    remaining: int
    peak_max_density: float
    peak_mean_density: float


def _venue_with_open_exits(base_venue: "cn.Venue", open_set: set[int]) -> "cn.Venue":
    v = cn.Venue()
    v.id = base_venue.id
    v.width = base_venue.width
    v.height = base_venue.height
    v.walls = list(base_venue.walls)
    v.obstacles = list(base_venue.obstacles)
    v.hazards = list(base_venue.hazards)
    v.exits = [
        cn.ExitGate(ex.id, ex.x1, ex.y1, ex.x2, ex.y2, ex.capacity, i not in open_set)
        for i, ex in enumerate(base_venue.exits)
    ]
    return v


def _run_one(base_venue, xs, ys, open_set, engine_kind, seed, max_steps) -> ScenarioResult:
    venue = _venue_with_open_exits(base_venue, open_set)
    engine = cn.Engine(engine_kind)
    engine.set_venue(venue)
    state = cn.make_agent_state_from_positions(xs, ys, venue, seed)
    engine.load_agent_state(state)
    cfg = cn.SimConfig()
    peak_max = 0.0
    peak_mean = 0.0
    steps = 0
    metrics = engine.last_metrics()
    for steps in range(1, max_steps + 1):
        engine.step(cfg)
        metrics = engine.last_metrics()
        peak_max = max(peak_max, metrics.max_cell_density)
        peak_mean = max(peak_mean, metrics.mean_cell_density)
        if metrics.remaining_count == 0:
            break
    cleared = metrics.remaining_count == 0
    n_exits = len(base_venue.exits)
    return ScenarioResult(
        open_exits=sorted(open_set),
        blocked_exits=sorted(set(range(n_exits)) - open_set),
        cleared=cleared,
        steps=steps,
        sim_time=metrics.sim_time,
        evacuated=metrics.evacuated_count,
        remaining=metrics.remaining_count,
        peak_max_density=peak_max,
        peak_mean_density=peak_mean,
    )


def search_exit_configurations(
    base_venue: "cn.Venue",
    xs: list[float],
    ys: list[float],
    engine: str = "openmp",
    seed: int = 42,
    max_steps: int = MAX_SEARCH_STEPS,
    max_combinations: int = 31,
) -> list[ScenarioResult]:
    """Simulates every (capped) non-empty subset of open exits against the same
    observed crowd and returns results ranked best-first: fully cleared beats not
    cleared, then fewer agents left stuck, then faster clearance, then lower peak
    density. results[0] is the recommendation.
    """
    n_exits = len(base_venue.exits)
    if n_exits == 0 or not xs:
        return []
    if engine not in ENGINE_KIND_MAP:
        raise ValueError(f"Unknown engine: {engine}")
    if engine == "cuda" and not cn.cuda_available():
        raise ValueError("CUDA requested but no CUDA device is available on this machine")
    kind = ENGINE_KIND_MAP[engine]

    subsets: list[set[int]] = []
    for r in range(1, n_exits + 1):
        for combo in itertools.combinations(range(n_exits), r):
            subsets.append(set(combo))
            if len(subsets) >= max_combinations:
                break
        if len(subsets) >= max_combinations:
            break

    results = [_run_one(base_venue, xs, ys, s, kind, seed, max_steps) for s in subsets]
    results.sort(key=lambda r: (not r.cleared, r.remaining, r.sim_time, r.peak_max_density))
    return results
