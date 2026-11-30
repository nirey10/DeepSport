"""Local football match event finder using the DeepSurveillance VLM engine."""
import json
import logging
import math
import os
import re
import threading
import uuid
from pathlib import Path

import cv2
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

import vlm_engine as engine
import ball_tracker

ROOT = Path(__file__).parent
MEDIA = ROOT / "media"
MEDIA.mkdir(exist_ok=True)
MAX_UPLOAD = 20 * 1024**3
JOBS: dict[str, dict] = {}
LOCK = threading.Lock()
VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"}
logger = logging.getLogger("deepsport")
logger.setLevel(logging.INFO)
if not logger.handlers:
    _log_handler = logging.StreamHandler()
    _log_handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.addHandler(_log_handler)
logger.propagate = False

app = FastAPI(title="DeepSport Match Events")
app.mount("/media", StaticFiles(directory=MEDIA), name="media")


@app.get("/")
def index():
    return FileResponse(ROOT / "static" / "index.html", headers={"Cache-Control": "no-store"})


@app.get("/api/config")
def config():
    return {"backend": engine.BACKEND, "models": engine.available_models(),
            "default_model": engine.default_model(),
            "ball_tracking_available": ball_tracker.available()}


@app.post("/api/jobs")
async def create_job(video: UploadFile = File(...), prompts: str = Form(...),
                     chunk_seconds: int = Form(30), overlap_seconds: int = Form(5),
                     sample_fps: float = Form(2), quality: str = Form("high"),
                     base_prompt: str = Form(""),
                     model: str = Form(""), ball_tracking: bool = Form(False)):
    ext = Path(video.filename or "match.mp4").suffix.lower()
    if ext not in VIDEO_EXTS:
        raise HTTPException(400, "Upload an MP4, MOV, MKV, AVI, WebM or M4V video.")
    try:
        event_configs = json.loads(prompts)
        event_configs = [
            {"title": str(e.get("title", "")).strip() or str(e.get("text", "")).strip()[:40],
             "text": str(e.get("text", "")).strip(),
             "enabled": e.get("enabled", True) not in (False, 0, "false", "off", "0"),
             "before_seconds": max(0, min(120, float(e.get("before_seconds", 10)))),
             "after_seconds": max(0, min(120, float(e.get("after_seconds", 5))))}
            for e in event_configs if isinstance(e, dict) and str(e.get("text", "")).strip()
        ]
    except (ValueError, TypeError):
        raise HTTPException(400, "Prompts must be a JSON list of text descriptions.")
    if not any(event["enabled"] for event in event_configs):
        raise HTTPException(400, "Enable at least one event prompt.")
    chunk_seconds = max(10, min(300, chunk_seconds))
    overlap_seconds = max(0, min(chunk_seconds - 1, overlap_seconds))
    sample_fps = max(0.1, min(10, sample_fps))
    quality = quality if quality in {"low", "medium", "high"} else "medium"
    if ball_tracking and not ball_tracker.available():
        raise HTTPException(400, "YOLO ball tracking needs the optional dependencies. Install them with: pip install -r requirements-yolo.txt")
    job_id = uuid.uuid4().hex
    path = MEDIA / f"{job_id}{ext}"
    size = 0
    with path.open("wb") as out:
        while data := await video.read(1024 * 1024):
            size += len(data)
            if size > MAX_UPLOAD:
                path.unlink(missing_ok=True)
                raise HTTPException(413, "Video exceeds the 20 GB upload limit.")
            out.write(data)
    cfg = {"events": event_configs,
           "prompts": [f"{e['title']}: {e['text']}" for e in event_configs if e["enabled"]],
           "chunk_seconds": chunk_seconds,
           "overlap_seconds": overlap_seconds, "sample_fps": sample_fps,
           "quality": quality, "base_prompt": base_prompt.strip()[:4000],
           "ball_tracking": ball_tracking,
           "model": model if model in engine.available_models() else engine.default_model()}
    with LOCK:
        JOBS[job_id] = {"id": job_id, "status": "queued", "progress": 0,
                        "events": [], "error": None, "stop_requested": False,
                        "filename": Path(video.filename).name,
                        "chunk_seconds": chunk_seconds,
                        "overlap_seconds": overlap_seconds}
    threading.Thread(target=process_video, args=(job_id, path, cfg), daemon=True).start()
    return {"id": job_id, "applied_prompts": cfg["prompts"],
            "base_prompt": cfg["base_prompt"],
            "ball_tracking": cfg["ball_tracking"]}


@app.get("/api/jobs/{job_id}")
def job_status(job_id: str):
    with LOCK:
        job = JOBS.get(job_id)
        if not job:
            raise HTTPException(404, "Job not found")
        return dict(job)


@app.post("/api/jobs/{job_id}/stop")
def stop_job(job_id: str):
    with LOCK:
        job = JOBS.get(job_id)
        if not job:
            raise HTTPException(404, "Job not found")
        if job["status"] in {"complete", "stopped", "error"}:
            return {"id": job_id, "status": job["status"]}
        job["stop_requested"] = True
        job["status"] = "stopping"
        return {"id": job_id, "status": "stopping"}


def chunk_starts(duration: float, chunk_seconds: int, overlap_seconds: int) -> list[float]:
    """Return full-coverage starts; each resulting window is at most chunk_seconds."""
    if duration <= chunk_seconds:
        return [0.0]
    step = max(1, chunk_seconds - overlap_seconds)
    starts = [0.0]
    while duration - (starts[-1] + chunk_seconds) > 0.1:
        starts.append(starts[-1] + step)
    return starts


def sample_times(start: float, end: float, fps: float) -> list[float]:
    """Generate source-time sample positions without cumulative float drift."""
    if end <= start or fps <= 0:
        return []
    count = max(1, math.ceil((end - start) * fps - 1e-9))
    return [start + i / fps for i in range(count) if start + i / fps < end]


def overview_windows(start: float, end: float, fps: float) -> list[tuple[float, float]]:
    """Search one complete configured chunk; analyze() downsamples to 12 frames."""
    return [(start, end)] if end > start else []


def extract_frames(cap, start: float, end: float, fps: float,
                   resize_width: int):
    frames, frame_times = [], []
    for pos in sample_times(start, end, fps):
        cap.set(cv2.CAP_PROP_POS_MSEC, pos * 1000)
        ok, frame = cap.read()
        if not ok:
            continue
        h, w = frame.shape[:2]
        if w > resize_width:
            nh = max(1, round(h * resize_width / w))
            frame = cv2.resize(frame, (resize_width, nh), interpolation=cv2.INTER_AREA)
        frames.append(engine.Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
        actual_pos = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
        if not math.isfinite(actual_pos) or actual_pos < start or actual_pos >= end:
            actual_pos = pos
        frame_times.append(actual_pos)
    return frames, frame_times


def process_video(job_id: str, path: Path, cfg: dict):
    cap = cv2.VideoCapture(str(path))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            fps = 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = total_frames / fps if total_frames > 0 else 0
        if duration <= 0:
            raise RuntimeError("Could not read video duration; check the file format.")
        starts = chunk_starts(duration, cfg["chunk_seconds"], cfg["overlap_seconds"])
        logger.info(
            "[%s] START file=%s duration=%.1fs chunks=%d chunk_seconds=%s overlap_seconds=%s sample_fps=%s quality=%s model=%s",
            job_id, path.name, duration, len(starts), cfg["chunk_seconds"],
            cfg["overlap_seconds"], cfg["sample_fps"], cfg["quality"], cfg["model"])
        logger.info("[%s] PROMPTS %s", job_id, json.dumps(cfg["prompts"], ensure_ascii=False))
        with LOCK:
            JOBS[job_id].update(status="processing", duration=duration, total_chunks=len(starts))
        resize_width = {"low": 640, "medium": 960, "high": 1280}[cfg["quality"]]
        for index, start in enumerate(starts):
            with LOCK:
                if JOBS[job_id]["stop_requested"]:
                    JOBS[job_id]["status"] = "stopped"
                    return
            end = min(duration, start + cfg["chunk_seconds"])
            logger.info("[%s] CHUNK %d/%d source=%.2f-%.2fs", job_id,
                        index + 1, len(starts), start, end)
            chunk_fps = min(cfg["sample_fps"], 2.0)
            frames, frame_times = extract_frames(cap, start, end, chunk_fps, resize_width)
            if not frames:
                logger.warning("[%s] DETECTION source=%.2f-%.2fs produced no frames; skipping",
                               job_id, start, end)
                continue
            indices = engine.even_indices(len(frames), 12)
            detection_frames = [frames[i] for i in indices]
            detection_times = [frame_times[i] for i in indices]
            frame_map = ", ".join(f"{i + 1}={t:.3f}s" for i, t in enumerate(detection_times))
            guidance_parts = []
            if cfg["base_prompt"]:
                guidance_parts.append("Match context: " + cfg["base_prompt"])
            if cfg["ball_tracking"]:
                guidance_parts.append(ball_tracker.describe_ball_tracks(frames, frame_times))
            guidance_parts.append(
                f"Analyze this complete football video chunk from {start:.1f} to {end:.1f} seconds. "
                "Frames are chronological and span the full chunk. Decide whether the specific event "
                "described below occurs anywhere in this chunk. Apply that description directly; do "
                "not report a merely possible candidate or unrelated play. If detected, give the frame "
                "number with the clearest evidence from the provided frame-time map."
            )
            guidance = "\n\n".join(guidance_parts)
            logger.info("[%s] DETECTION_START chunk=%d source=%.2f-%.2fs sampled=%d model_frames=%d fps=%.2f quality=%s",
                        job_id, index + 1, start, end, len(frames), len(detection_frames), chunk_fps, cfg["quality"])
            for event_cfg in (e for e in cfg["events"] if e["enabled"]):
                question = (
                    f"{guidance}\n\nEVENT: {event_cfg['title']}\n"
                    f"DEFINITION: {event_cfg['text']}\n"
                    f"Frame-time map: {frame_map}\n\n"
                    "Return exactly:\nDETECTED: YES or NO\nFRAME: frame number, or NONE\n"
                    "EVIDENCE: brief visible evidence, or NONE"
                )
                raw = engine.ask(cfg["model"], detection_frames, question, 192)
                detected = bool(re.search(r"DETECTED\s*:\s*YES\b", raw, re.I))
                frame_match = re.search(r"FRAME\s*:\s*(\d+)\b", raw, re.I)
                evidence_match = re.search(r"EVIDENCE\s*:\s*(.*)", raw, re.I)
                reason = evidence_match.group(1).strip()[:300] if evidence_match else raw[:300]
                frame_index = int(frame_match.group(1)) - 1 if frame_match else -1
                event_time = detection_times[frame_index] if 0 <= frame_index < len(detection_times) else (start + end) / 2
                logger.info("[%s] DETECTION_RESULT event=%s detected=%s time=%s evidence=%s raw=%s",
                            job_id, event_cfg["title"], detected,
                            f"{event_time:.3f}" if detected else "none", reason.replace("\n", " "), raw.replace("\n", " "))
                if not detected:
                    continue
                event_time = min(end, max(start, event_time))
                clip_start = max(0, event_time - event_cfg["before_seconds"])
                clip_end = min(duration, event_time + event_cfg["after_seconds"])
                duplicate_tolerance = max(1.0, cfg["overlap_seconds"])
                event = {"id": uuid.uuid4().hex[:10], "title": event_cfg["title"],
                         "condition": f"{event_cfg['title']}: {event_cfg['text']}",
                         "prompt": event_cfg["text"], "reason": reason,
                         "timestamp_source": "sampled_frame" if frame_index >= 0 else "chunk_midpoint",
                         "time": event_time, "start": clip_start, "end": clip_end,
                         "source": f"/media/{path.name}"}
                with LOCK:
                    previous = next((e for e in JOBS[job_id]["events"]
                                     if e.get("condition", e["prompt"]) == event["condition"]
                                     and abs(e["time"] - event_time) <= duplicate_tolerance), None)
                    if previous:
                        previous["start"] = min(previous["start"], clip_start)
                        previous["end"] = max(previous["end"], clip_end)
                        if event["timestamp_source"] == "sampled_frame":
                            previous.update(time=event_time, reason=reason, timestamp_source="sampled_frame")
                        logger.info("[%s] EVENT_MERGED id=%s event=%s time=%.3f",
                                    job_id, previous["id"], previous["title"], previous["time"])
                    else:
                        JOBS[job_id]["events"].append(event)
                        logger.info("[%s] EVENT_FOUND id=%s event=%s time=%.3f clip=%.3f-%.3f reason=%s",
                                    job_id, event["id"], event_cfg["title"], event_time,
                                    clip_start, clip_end, reason.replace("\n", " "))
            with LOCK:
                JOBS[job_id]["progress"] = round((index + 1) / len(starts) * 100, 1)
        with LOCK:
            JOBS[job_id]["status"] = "stopped" if JOBS[job_id]["stop_requested"] else "complete"
            final_events = list(JOBS[job_id]["events"])
        logger.info("[%s] FINISH status=%s events=%d", job_id,
                    JOBS[job_id]["status"], len(final_events))
        for event in final_events:
            logger.info("[%s] FINAL_EVENT event=%s time=%.3f reason=%s",
                        job_id, event["title"], event["time"],
                        event.get("reason", "").replace("\n", " "))
    except Exception as exc:
        logger.exception("[%s] PIPELINE_ERROR file=%s", job_id, path.name)
        with LOCK:
            JOBS[job_id].update(status="error", error=str(exc))
    finally:
        cap.release()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("PORT", "8000")))
