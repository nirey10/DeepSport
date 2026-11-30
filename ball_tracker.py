"""Optional YOLO ball detector that adds coarse ball tracks to VLM context."""

from __future__ import annotations

import importlib.util
import os
import threading

import numpy as np
from PIL import Image

_MODEL = None
_MODEL_LOCK = threading.Lock()
_SPORTS_BALL_CLASS = 32  # COCO class used by the pretrained yolo11n.pt weights.


def available() -> bool:
    """Return whether the optional Ultralytics package is installed."""
    return importlib.util.find_spec("ultralytics") is not None


def _get_model():
    global _MODEL
    if _MODEL is None:
        from ultralytics import YOLO

        _MODEL = YOLO(os.environ.get("YOLO_BALL_WEIGHTS", "yolo11n.pt"))
    return _MODEL


def _track_ids(detections: list[dict], frame_index: int,
               active_tracks: list[dict], next_id: int) -> int:
    """Associate detections with recent centers using a loose nearest-neighbor match."""
    for track in active_tracks:
        track["matched"] = False
    for detection in sorted(detections, key=lambda item: item["confidence"], reverse=True):
        candidates = [
            (math_distance(detection["center"], track["center"]), track)
            for track in active_tracks
            if not track["matched"] and frame_index - track["frame"] <= 3
        ]
        distance, track = min(candidates, default=(float("inf"), None), key=lambda pair: pair[0])
        if track is None or distance > 0.45:
            track = {"id": next_id}
            next_id += 1
            active_tracks.append(track)
        track.update(center=detection["center"], frame=frame_index, matched=True)
        detection["track_id"] = track["id"]
    active_tracks[:] = [track for track in active_tracks if frame_index - track["frame"] <= 3]
    return next_id


def math_distance(a: tuple[float, float], b: tuple[float, float]) -> float:
    return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5


def describe_ball_tracks(frames: list[Image.Image], frame_times: list[float]) -> str:
    """Detect COCO sports-ball boxes and return concise positions for the VLM prompt."""
    if not frames:
        return ""

    from ultralytics import YOLO  # noqa: F401 - gives a clear error if optional deps are missing

    positions = []
    active_tracks: list[dict] = []
    next_track_id = 1

    # Use up to twelve evenly spaced frames to keep this helper bounded on long chunks.
    count = min(12, len(frames))
    indices = [round(i * (len(frames) - 1) / max(1, count - 1)) for i in range(count)]
    images = [np.asarray(frames[index].convert("RGB"))[:, :, ::-1].copy() for index in indices]

    # Share the model safely when multiple analysis jobs are submitted at once.
    with _MODEL_LOCK:
        model = _get_model()
        names = model.names
        name_items = names.items() if isinstance(names, dict) else enumerate(names)
        ball_class = next(
            (int(class_id) for class_id, name in name_items
             if str(name).strip().lower() in {"sports ball", "ball"}),
            _SPORTS_BALL_CLASS,
        )
        results = model.predict(
            source=images,
            classes=[ball_class],
            conf=0.08,
            imgsz=960,
            verbose=False,
        )

    for frame_index, (source_index, result) in enumerate(zip(indices, results)):
        height, width = frames[source_index].height, frames[source_index].width
        detections = []
        boxes = result.boxes
        if boxes is not None:
            xyxy = boxes.xyxy.cpu().numpy()
            scores = boxes.conf.cpu().numpy()
            for (x1, y1, x2, y2), score in zip(xyxy, scores):
                center = ((float(x1 + x2) / 2 / width), (float(y1 + y2) / 2 / height))
                detections.append({"center": center, "confidence": float(score)})
        next_track_id = _track_ids(detections, frame_index, active_tracks, next_track_id)
        # A single ball is expected; use the strongest candidate in each sampled frame.
        if detections:
            best = max(detections, key=lambda item: item["confidence"])
            timestamp = frame_times[source_index] if source_index < len(frame_times) else 0.0
            x, y = best["center"]
            positions.append(
                f"frame {source_index + 1} at {timestamp:.2f}s: track {best['track_id']} "
                f"center=({x:.3f}, {y:.3f})"
            )

    if not positions:
        return (
            "YOLO ball detector found no reliable sports-ball boxes in its sampled frames. "
            "This is only a detector miss and does not mean the ball is absent."
        )
    return (
        "Approximate YOLO sports-ball positions in source frames (normalized x,y from 0 to 1; "
        "origin at top-left). Track IDs are rough nearest-position associations, not ground truth. "
        "Use these only as visual hints and verify them against the frames; false detections are possible.\n"
        + "\n".join(positions)
    )
