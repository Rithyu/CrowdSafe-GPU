"""Turns a video file into estimated person positions per sampled frame (Phase 7,
"video intelligence" — the first real piece of it: person detection. Tracking across
frames, camera calibration and full digital-twin reconstruction, section 8, are still
not built; this module only answers "where were people, in this frame").

Three detection modes:
  - "yolo": real person detection via a pretrained YOLOv8n model (ultralytics). Used
    for actual uploaded footage. Model weights (yolov8n.pt, ~6MB) download once on
    first use via ultralytics' own cache.
  - "motion": a model-free heuristic (OpenCV background subtraction + connected
    components) that finds moving blobs instead of recognizing people. Used as the
    automatic fallback for real uploads if the YOLO model cannot be loaded (e.g. no
    network access to fetch weights). Blob areas are ratio-estimated against a
    learned single-person unit size, since overlapping people merge into one
    connected blob — approximate by construction, which detection_note says plainly
    rather than presenting as precise.
  - "synthetic_markers": Hough-circle detection tuned for the synthetic stand-in
    video's drawn circular markers (video_analysis/synthetic.py). A real person
    detector will not reliably fire on plain drawn circles, and generic background-
    subtraction blob counting proved too inaccurate on tightly overlapping markers
    (see docs/PROGRESS.md) — Hough circles vote in parameter space per-circle rather
    than relying on connected-component separation, so overlapping markers still
    resolve individually. This mode is for the synthetic stand-in only; it is never
    used on an uploaded video.
Which mode actually ran is always reported back to the caller rather than silently
substituted.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

_yolo_model = None
_yolo_load_error: str | None = None


def _get_yolo_model():
    global _yolo_model, _yolo_load_error
    if _yolo_model is not None or _yolo_load_error is not None:
        return _yolo_model
    try:
        from ultralytics import YOLO

        _yolo_model = YOLO("yolov8n.pt")
    except Exception as exc:  # pragma: no cover - depends on local env/network
        _yolo_load_error = str(exc)
    return _yolo_model


@dataclass
class FrameDetections:
    frame_index: int
    centers_norm: list[tuple[float, float]] = field(default_factory=list)  # (x, y) in [0, 1]


@dataclass
class DetectionResult:
    mode: str  # "yolo" or "motion"
    frame_width: int
    frame_height: int
    total_frames_sampled: int
    frames: list[FrameDetections]
    note: str | None = None  # non-fatal explanation, e.g. a YOLO->motion fallback reason


def detect_people_yolo(
    video_path: str, sample_every_n_frames: int = 5, max_frames_sampled: int = 40
) -> DetectionResult:
    model = _get_yolo_model()
    if model is None:
        result = detect_people_motion(video_path, sample_every_n_frames=3, max_frames_sampled=max_frames_sampled)
        result.note = f"YOLO model unavailable ({_yolo_load_error}); used motion-blob fallback instead."
        return result

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 1
    frames: list[FrameDetections] = []
    idx = 0
    try:
        while len(frames) < max_frames_sampled:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % sample_every_n_frames == 0:
                pred = model.predict(frame, classes=[0], verbose=False)[0]  # class 0 = "person"
                centers = []
                for box in pred.boxes:
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    centers.append(((x1 + x2) / 2.0 / width, (y1 + y2) / 2.0 / height))
                frames.append(FrameDetections(idx, centers))
            idx += 1
    finally:
        cap.release()
    return DetectionResult(mode="yolo", frame_width=width, frame_height=height, total_frames_sampled=len(frames), frames=frames)


def _split_blob(bbox: tuple[int, int, int, int], k: int) -> list[tuple[float, float]]:
    """A crowded contour (several overlapping people merged by cv2.findContours'
    external-only mode into one connected blob) is not one person — it's estimated to
    be `k` of them (see the area-ratio estimate in detect_people_motion) and spread
    across a small grid inside the blob's bounding box. This is a density heuristic,
    not real instance segmentation: it approximates *how many* and *roughly where*,
    not exact per-person boundaries."""
    x, y, w, h = bbox
    if k <= 1:
        return [(x + w / 2.0, y + h / 2.0)]
    cols = max(1, round((k * max(w, 1) / max(h, 1)) ** 0.5))
    rows = max(1, int(np.ceil(k / cols)))
    pts = []
    for r in range(rows):
        for c in range(cols):
            if len(pts) >= k:
                break
            pts.append((x + (c + 0.5) * w / cols, y + (r + 0.5) * h / rows))
    return pts


def detect_people_motion(
    video_path: str, sample_every_n_frames: int = 3, max_frames_sampled: int = 40
) -> DetectionResult:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 1
    backsub = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=16, detectShadows=False)
    kernel = np.ones((3, 3), np.uint8)
    min_contour_area = 15.0
    warmup_frames = 10  # learn the static background only from these, then freeze it
    # (learningRate=0 below) — otherwise a crowd that lingers/moves slowly within the
    # same region gets gradually absorbed into MOG2's own background model and
    # "disappears" from the foreground mask well before the clip ends, which is
    # exactly what happened before this fix: detections going to zero after frame 0.
    # Raw (area, bbox) per sampled frame, collected in one pass; a second pass below
    # turns each blob into an estimated person count once a single-person reference
    # area is known from across the whole sample (not just one frame, which could be
    # unluckily all-merged or all-isolated).
    raw_frames: list[tuple[int, list[tuple[float, tuple[int, int, int, int]]]]] = []
    idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            learning_rate = -1 if idx < warmup_frames else 0
            fg = backsub.apply(gray, learningRate=learning_rate)
            if idx >= warmup_frames and idx % sample_every_n_frames == 0 and len(raw_frames) < max_frames_sampled:
                fg_clean = cv2.morphologyEx(fg, cv2.MORPH_OPEN, kernel)
                contours, _ = cv2.findContours(fg_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                blobs = []
                for c in contours:
                    area = cv2.contourArea(c)
                    if area < min_contour_area:
                        continue
                    blobs.append((area, cv2.boundingRect(c)))
                raw_frames.append((idx, blobs))
            idx += 1
    finally:
        cap.release()

    all_areas = sorted(area for _, blobs in raw_frames for area, _ in blobs)
    # The 25th-percentile blob area stands in for "one isolated person": most single
    # people aren't overlapping anyone, so the smaller half of blobs skew toward
    # single-person size while merged multi-person blobs skew larger and pull the
    # distribution's upper half up — a low percentile is the more robust unit estimate.
    unit_area = all_areas[len(all_areas) // 4] if all_areas else min_contour_area

    frames: list[FrameDetections] = []
    for frame_idx, blobs in raw_frames:
        centers: list[tuple[float, float]] = []
        for area, bbox in blobs:
            k = max(1, round(area / unit_area))
            for px, py in _split_blob(bbox, k):
                centers.append((px / width, py / height))
        frames.append(FrameDetections(frame_idx, centers))
    return DetectionResult(mode="motion", frame_width=width, frame_height=height, total_frames_sampled=len(frames), frames=frames)


def detect_synthetic_markers(
    video_path: str, marker_radius_px: float, sample_every_n_frames: int = 3, max_frames_sampled: int = 40
) -> DetectionResult:
    """Hough-circle detection for the synthetic stand-in video's drawn markers (see
    module docstring for why this is split out from detect_people_motion). Radius
    bounds are given a wide margin around the generator's actual marker radius since
    Hough's radius estimate drifts slightly from the drawn size."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 1
    min_r = max(2, int(marker_radius_px * 0.6))
    max_r = int(marker_radius_px * 1.6)
    frames: list[FrameDetections] = []
    idx = 0
    try:
        while len(frames) < max_frames_sampled:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % sample_every_n_frames == 0:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                gray = cv2.GaussianBlur(gray, (5, 5), 1.2)
                circles = cv2.HoughCircles(
                    gray, cv2.HOUGH_GRADIENT, dp=1, minDist=marker_radius_px * 0.9,
                    param1=40, param2=10, minRadius=min_r, maxRadius=max_r,
                )
                centers = []
                if circles is not None:
                    for cx, cy, _ in circles[0]:
                        centers.append((float(cx) / width, float(cy) / height))
                frames.append(FrameDetections(idx, centers))
            idx += 1
    finally:
        cap.release()
    return DetectionResult(
        mode="synthetic_markers", frame_width=width, frame_height=height, total_frames_sampled=len(frames), frames=frames
    )
