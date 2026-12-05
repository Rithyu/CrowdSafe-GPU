"""Example venues (section 4 of the spec): clearly-labelled synthetic layouts, not
replicas of real buildings. Each builds a native_engine Venue directly so there is
exactly one geometry representation shared by the simulation engine and anything that
later needs to render or edit it (the venue designer, Phase 10, will read/write this
same structure instead of inventing a parallel format).
"""
from __future__ import annotations

import sys
import os

_NATIVE_DIR = os.path.join(os.path.dirname(__file__), "_native")
if _NATIVE_DIR not in sys.path:
    sys.path.insert(0, _NATIVE_DIR)

import crowdsafe_native as cn  # noqa: E402


def _venue(venue_id: str, width: float, height: float) -> cn.Venue:
    v = cn.Venue()
    v.id = venue_id
    v.width = width
    v.height = height
    return v


def concert_hall() -> cn.Venue:
    """Synthetic rectangular concert hall, two exits of different capacity."""
    v = _venue("concert_hall", 60.0, 40.0)
    v.walls = [
        cn.Wall(0, 0, 25, 0),
        cn.Wall(35, 0, 60, 0),
        cn.Wall(0, 40, 60, 40),
        cn.Wall(0, 0, 0, 40),
        cn.Wall(60, 0, 60, 17),
        cn.Wall(60, 23, 60, 40),
    ]
    v.exits = [
        cn.ExitGate(0, 60, 17, 60, 23, 4.0, False),
        cn.ExitGate(1, 25, 0, 35, 0, 3.0, False),
    ]
    v.obstacles = [cn.Obstacle(30, 20, 2.0)]  # stage-front barrier, synthetic
    v.hazards = []
    return v


def shopping_mall() -> cn.Venue:
    """Synthetic single-level mall atrium, four exits around the perimeter."""
    v = _venue("shopping_mall", 80.0, 50.0)
    v.walls = [
        cn.Wall(0, 0, 36, 0), cn.Wall(44, 0, 80, 0),
        cn.Wall(0, 50, 36, 50), cn.Wall(44, 50, 80, 50),
        cn.Wall(0, 0, 0, 22), cn.Wall(0, 28, 0, 50),
        cn.Wall(80, 0, 80, 22), cn.Wall(80, 28, 80, 50),
    ]
    v.exits = [
        cn.ExitGate(0, 36, 0, 44, 0, 3.5, False),
        cn.ExitGate(1, 36, 50, 44, 50, 3.5, False),
        cn.ExitGate(2, 0, 22, 0, 28, 3.0, False),
        cn.ExitGate(3, 80, 22, 80, 28, 3.0, False),
    ]
    v.obstacles = [cn.Obstacle(20, 15, 1.5), cn.Obstacle(60, 35, 1.5), cn.Obstacle(40, 25, 2.5)]
    v.hazards = []
    return v


def university_building() -> cn.Venue:
    """Synthetic corridor-and-rooms layout, one main exit."""
    v = _venue("university_building", 50.0, 20.0)
    v.walls = [
        cn.Wall(0, 0, 50, 0), cn.Wall(0, 20, 50, 20),
        cn.Wall(0, 0, 0, 20),
        cn.Wall(50, 0, 50, 8), cn.Wall(50, 12, 50, 20),
        cn.Wall(15, 0, 15, 7), cn.Wall(30, 0, 30, 7),  # room divider stubs
    ]
    v.exits = [cn.ExitGate(0, 50, 8, 50, 12, 2.5, False)]
    v.obstacles = []
    v.hazards = []
    return v


REGISTRY = {
    "concert_hall": concert_hall,
    "shopping_mall": shopping_mall,
    "university_building": university_building,
}


def get_venue(venue_id: str) -> cn.Venue:
    if venue_id not in REGISTRY:
        raise KeyError(f"Unknown venue id: {venue_id}")
    return REGISTRY[venue_id]()
