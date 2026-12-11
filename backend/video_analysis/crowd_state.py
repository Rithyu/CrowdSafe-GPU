"""Maps detected person positions (frame-normalized pixel coordinates) onto venue
world coordinates, producing the (x, y) list the native engine's
`make_agent_state_from_positions` seeds agents from.

Camera-to-venue calibration (a real homography from a specific camera's perspective
onto the venue floor plan) is Phase 8, "digital twin / calibration", and is not built.
Until it exists this performs a direct proportional mapping — frame-normalized (x, y)
in [0,1] scaled straight onto [0, venue.width] x [0, venue.height] — which only matches
reality for a roughly top-down camera. That assumption is not hidden: callers get it
back as a documented limitation, not a claim of precision this pipeline doesn't have.
"""
from __future__ import annotations

import sys
import os

_NATIVE_DIR = os.path.join(os.path.dirname(__file__), "..", "core", "_native")
if _NATIVE_DIR not in sys.path:
    sys.path.insert(0, _NATIVE_DIR)

import crowdsafe_native as cn  # noqa: E402

from .detector import DetectionResult

CALIBRATION_NOTE = (
    "Positions are mapped from the video by direct proportional scaling of "
    "frame-normalized coordinates onto the venue's floor plan (assumes a roughly "
    "top-down camera). Real camera calibration is not implemented yet."
)


def _resolve_obstacle_overlap(x: float, y: float, venue: "cn.Venue", margin: float) -> tuple[float, float]:
    # Pushes a point outside any obstacle's clearance circle. Interior wall segments
    # (room dividers) are deliberately left to the engine's own per-step wall
    # collision correction rather than resolved here — this layer only has to avoid
    # starting an agent *inside* solid geometry, not guarantee it starts far from it.
    for ob in venue.obstacles:
        dx, dy = x - ob.x, y - ob.y
        dist = (dx * dx + dy * dy) ** 0.5
        min_dist = ob.radius + margin
        if dist < min_dist:
            if dist < 1e-6:
                dx, dy, dist = 1.0, 0.0, 1.0
            scale = min_dist / dist
            x, y = ob.x + dx * scale, ob.y + dy * scale
    return x, y


def positions_from_detections(
    detection: DetectionResult, venue: "cn.Venue", margin: float = 0.35
) -> tuple[list[float], list[float]]:
    """Picks the most recent sampled frame that has any detections — the most relevant
    snapshot for "where is the crowd right now, plan the evacuation from there" — maps
    its normalized centers onto the venue, and nudges any point landing inside an
    obstacle's clearance radius back out. Returns ([], []) if nothing was ever detected.
    """
    chosen = None
    for f in reversed(detection.frames):
        if f.centers_norm:
            chosen = f
            break
    if chosen is None:
        return [], []

    xs: list[float] = []
    ys: list[float] = []
    for nx, ny in chosen.centers_norm:
        x = min(max(nx, 0.0), 1.0) * venue.width
        y = min(max(ny, 0.0), 1.0) * venue.height
        x, y = _resolve_obstacle_overlap(x, y, venue, margin)
        x = min(max(x, margin), venue.width - margin)
        y = min(max(y, margin), venue.height - margin)
        xs.append(x)
        ys.append(y)
    return xs, ys
