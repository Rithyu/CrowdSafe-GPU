"""Generates a synthetic stand-in crowd video so the full
upload -> detect -> seed -> optimize -> recommend pipeline can be built, demonstrated
and tested end to end before a real venue clip is available.

This is explicitly a stand-in, not a shortcut: the .mp4 it writes is read back and run
through detect_synthetic_markers() (video_analysis/detector.py) exactly like a real
clip would be — the simulator is never handed the generator's ground-truth positions
directly. A second file, a .gif made from the same frames, is written purely so the
frontend has something guaranteed to preview in a browser: OpenCV's FFmpeg build on
this machine has no H.264 *encoder* available (openh264 isn't installed), so an
OpenCV-written .mp4 here uses a codec (mp4v/MPEG-4 Part 2) that OpenCV itself can read
back fine for detection but that Chrome/Firefox's <video> tag will not play. This does
not affect real uploaded videos — the browser plays those straight from their own
original bytes, with no OpenCV re-encoding involved.
"""
from __future__ import annotations

import os
import random

import cv2
import numpy as np
from PIL import Image

MARKER_RADIUS_PX = 9.0


def generate_synthetic_crowd_video(
    video_out_path: str,
    gif_out_path: str,
    venue_width: float,
    venue_height: float,
    num_people: int = 60,
    seconds: float = 4.0,
    fps: int = 15,
    pixels_per_meter: float = 12.0,
    seed: int = 7,
) -> None:
    """Writes a short top-down-style video of moving dots standing in for people.
    70% of them start clustered near a random point (a plausible pre-evacuation
    crowding pattern — everyone bunched near a stage or entrance) and the rest are
    scattered, so the exit-search optimizer downstream has a non-trivial choice to
    make rather than a uniformly-easy room.
    """
    rng = random.Random(seed)
    width = max(64, int(venue_width * pixels_per_meter))
    height = max(64, int(venue_height * pixels_per_meter))
    n_frames = max(1, int(seconds * fps))
    r = MARKER_RADIUS_PX

    # Kept away from the venue's outer walls (0.3-0.5 / 0.35-0.65 of width/height,
    # moderate spread) rather than near a corner: the native engine only has
    # straight-line nearest-exit targeting with no pathfinding around walls (Phase 5,
    # "not started" per docs/PROGRESS.md), so a cluster generated hard against a wall
    # segment away from that wall's one exit gap would strand agents permanently —
    # a real engine limitation, not something this generator should paper over by
    # faking an easier crowd, so instead it just doesn't manufacture that edge case.
    cluster_x = rng.uniform(0.3, 0.5) * width
    cluster_y = rng.uniform(0.35, 0.65) * height
    n_clustered = int(num_people * 0.7)
    people = []
    for i in range(num_people):
        if i < n_clustered:
            x = min(max(rng.gauss(cluster_x, width * 0.05), r), width - r)
            y = min(max(rng.gauss(cluster_y, height * 0.08), r), height - r)
        else:
            x = rng.uniform(r, width - r)
            y = rng.uniform(r, height - r)
        vx, vy = rng.uniform(-6, 6), rng.uniform(-6, 6)
        people.append([x, y, vx, vy])

    os.makedirs(os.path.dirname(video_out_path), exist_ok=True)
    writer = cv2.VideoWriter(video_out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Could not open video writer for {video_out_path}")

    rendered_frames: list[np.ndarray] = []
    dt = 1.0 / fps
    try:
        for _ in range(n_frames):
            frame = np.full((height, width, 3), 24, dtype=np.uint8)
            for p in people:
                p[0] += p[2] * dt
                p[1] += p[3] * dt
                if p[0] < r or p[0] > width - r:
                    p[2] *= -1
                if p[1] < r or p[1] > height - r:
                    p[3] *= -1
                p[0] = min(max(p[0], r), width - r)
                p[1] = min(max(p[1], r), height - r)
                cv2.circle(frame, (int(p[0]), int(p[1])), int(r), (90, 200, 255), -1)
            writer.write(frame)
            rendered_frames.append(frame)
    finally:
        writer.release()

    _save_gif_preview(rendered_frames, gif_out_path, fps)


def _save_gif_preview(frames_bgr: list[np.ndarray], out_path: str, fps: int, max_frames: int = 40) -> None:
    step = max(1, len(frames_bgr) // max_frames)
    pil_frames = [Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)) for f in frames_bgr[::step]]
    if not pil_frames:
        return
    duration_ms = int(1000 / fps) * step
    pil_frames[0].save(out_path, save_all=True, append_images=pil_frames[1:], duration=duration_ms, loop=0)
