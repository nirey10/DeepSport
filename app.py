"""Local football match event finder using the DeepSurveillance VLM engine."""
import json
import math
import os
import subprocess
import threading
import uuid
from pathlib import Path

import cv2
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

import vlm_engine as engine

ROOT = Path(__file__).parent
MEDIA = ROOT / "media"
MEDIA.mkdir(exist_ok=True)
MAX_UPLOAD = 20 * 1024**3
JOBS: dict[str, dict] = {}
LOCK = threading.Lock()
VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"}

app = FastAPI(title="DeepSport Match Events")
app.mount("/media", StaticFiles(directory=MEDIA), name="media")


@app.get("/")
def index():
    return FileResponse(ROOT / "static" / "index.html", headers={"Cache-Control": "no-store"})


@app.get("/api/config")
def config():
    return {"backend": engine.BACKEND, "models": engine.available_models(), "default_model": engine.default_model()}


@app.post("/api/jobs")
async def create_job(video: UploadFile = File(...), prompts: str = Form(...),
                     chunk_seconds: int = Form(18), overlap_seconds: int = Form(6),
                     sample_fps: float = Form(1), quality: str = Form("medium"),
                     base_prompt: str = Form(""),
                     model: str = Form("")):
    ext = Path(video.filename or "match.mp4").suffix.lower()
    if ext not in VIDEO_EXTS:
        raise HTTPException(400, "Upload an MP4, MOV, MKV, AVI, WebM or M4V video.")
    try:
        event_configs = json.loads(prompts)
        event_configs = [
            {"title": str(e.get("title", "")).strip() or str(e.get("text", "")).strip()[:40],
             "text": str(e.get("text", "")).strip(),
             "before_seconds": max(0, min(120, float(e.get("before_seconds", 7)))),
             "after_seconds": max(0, min(120, float(e.get("after_seconds", 7))))}
            for e in event_configs if isinstance(e, dict) and str(e.get("text", "")).strip()
        ]
    except (ValueError, TypeError):
        raise HTTPException(400, "Prompts must be a JSON list of text descriptions.")
    if not event_configs:
        raise HTTPException(400, "Add at least one event prompt.")
    chunk_seconds = max(10, min(300, chunk_seconds))
    overlap_seconds = max(0, min(chunk_seconds - 1, overlap_seconds))
    sample_fps = max(0.1, min(10, sample_fps))
    quality = quality if quality in {"low", "medium", "high"} else "medium"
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
           "prompts": [f"{e['title']}: {e['text']}" for e in event_configs],
           "chunk_seconds": chunk_seconds,
           "overlap_seconds": overlap_seconds, "sample_fps": sample_fps,
           "quality": quality, "base_prompt": base_prompt.strip()[:4000],
           "model": model if model in engine.available_models() else engine.default_model()}
    with LOCK:
        JOBS[job_id] = {"id": job_id, "status": "queued", "progress": 0,
                        "events": [], "error": None, "stop_requested": False,
                        "filename": Path(video.filename).name}
    threading.Thread(target=process_video, args=(job_id, path, cfg), daemon=True).start()
    return {"id": job_id, "applied_prompts": cfg["prompts"],
            "base_prompt": cfg["base_prompt"]}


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
    """Return ordered, full-coverage windows using the configured stride."""
    if duration <= chunk_seconds:
        # A short video gets one full-video pass plus a focused tail pass of
        # `overlap_seconds`; this tail is stable even when chunk length changes.
        if overlap_seconds > 0 and duration > overlap_seconds:
            tail_start = max(duration - overlap_seconds, overlap_seconds / 2)
            return [0.0, tail_start] if tail_start < duration else [0.0]
        return [0.0]
    step = max(1, chunk_seconds - overlap_seconds)
    starts = [0.0]
    # Add windows at the exact configured stride. If only a very short tail
    # remains beyond the last window, the worker extends that final window to
    # the video end instead of scheduling a nearly duplicate sliver.
    tail_extension_limit = min(2.0, max(0.25, chunk_seconds * 0.05))
    while starts[-1] + chunk_seconds < duration:
        uncovered = duration - (starts[-1] + chunk_seconds)
        if uncovered <= tail_extension_limit:
            break
        starts.append(starts[-1] + step)
    return starts


def sample_times(start: float, end: float, fps: float) -> list[float]:
    """Generate source-time sample positions without cumulative float drift."""
    if end <= start or fps <= 0:
        return []
    count = max(1, math.ceil((end - start) * fps - 1e-9))
    return [start + i / fps for i in range(count) if start + i / fps < end]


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
        with LOCK:
            JOBS[job_id].update(status="processing", duration=duration, total_chunks=len(starts))
        resize_width = {"low": 640, "medium": 960, "high": 1280}[cfg["quality"]]
        for index, start in enumerate(starts):
            with LOCK:
                if JOBS[job_id]["stop_requested"]:
                    JOBS[job_id]["status"] = "stopped"
                    return
            end = duration if index == len(starts) - 1 else min(duration, start + cfg["chunk_seconds"])
            frames = []
            frame_times = []
            for pos in sample_times(start, end, cfg["sample_fps"]):
                cap.set(cv2.CAP_PROP_POS_MSEC, pos * 1000)
                ok, frame = cap.read()
                if ok:
                    h, w = frame.shape[:2]
                    if w > resize_width:
                        nh = max(1, round(h * resize_width / w))
                        frame = cv2.resize(frame, (resize_width, nh), interpolation=cv2.INTER_AREA)
                    frames.append(engine.Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
                    # OpenCV reports the timestamp of the decoded source frame.
                    # Fall back to the requested seek time for backends that do
                    # not expose a usable position.
                    actual_pos = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
                    if not math.isfinite(actual_pos) or actual_pos < start or actual_pos >= end:
                        actual_pos = pos
                    frame_times.append(actual_pos)
            if frames:
                guidance_parts = []
                if cfg["base_prompt"]:
                    guidance_parts.append("Additional match context from the user: " + cfg["base_prompt"])
                guidance_parts.append(
                    f"This is football match footage from source video time {start:.1f} to {end:.1f} seconds. "
                    "Frames are in chronological order. For a matching event, identify which requested event "
                    "is visible and use the frame timestamp map to select the clearest evidence frame; only report "
                    "events supported by the sampled frames."
                )
                guidance = "\n\n".join(guidance_parts)
                result = engine.analyze(cfg["model"], frames, guidance, cfg["prompts"],
                                        192, end - start, frame_times=frame_times)
                for matched in result["matched"]:
                    event_time = result.get("timestamps", {}).get(matched)
                    timestamp_source = "sampled_frame" if event_time is not None else "window_midpoint"
                    if event_time is None:
                        event_time = (start + end) / 2
                    event_time = min(end, max(start, event_time))
                    event_cfg = next(e for e in cfg["events"]
                                     if f"{e['title']}: {e['text']}" == matched)
                    clip_start = max(0, event_time - event_cfg["before_seconds"])
                    clip_end = min(duration, event_time + event_cfg["after_seconds"])
                    event_id = uuid.uuid4().hex[:10]
                    out_name = f"{job_id}_{event_id}.mp4"
                    export_clip(path, MEDIA / out_name, clip_start, clip_end)
                    event = {"id": event_id, "title": event_cfg["title"],
                             "condition": matched,
                             "prompt": event_cfg["text"], "reason": result["reason"],
                             "timestamp_source": timestamp_source,
                             "time": event_time, "start": clip_start, "end": clip_end,
                             "clip": f"/media/{out_name}"}
                    merged_clip = None
                    with LOCK:
                        # Merge repeated detections of the same prompt in overlapping windows.
                        duplicate_tolerance = max(0.5, 1.0 / cfg["sample_fps"])
                        previous = next((e for e in JOBS[job_id]["events"]
                                         if e.get("condition", e["prompt"]) == matched
                                         and abs(e["time"] - event_time) <= duplicate_tolerance), None)
                        if previous:
                            previous["start"] = min(previous["start"], clip_start)
                            previous["end"] = max(previous["end"], clip_end)
                            if (timestamp_source == "sampled_frame"
                                    and previous.get("timestamp_source") != "sampled_frame"):
                                previous["time"] = event_time
                                previous["reason"] = event["reason"]
                                previous["timestamp_source"] = timestamp_source
                            merged_clip = (MEDIA / Path(previous["clip"]).name,
                                           previous["start"], previous["end"])
                        else:
                            JOBS[job_id]["events"].append(event)
                    if merged_clip:
                        export_clip(path, *merged_clip)
                        (MEDIA / out_name).unlink(missing_ok=True)
            with LOCK:
                JOBS[job_id]["progress"] = round((index + 1) / len(starts) * 100, 1)
        with LOCK:
            JOBS[job_id]["status"] = "stopped" if JOBS[job_id]["stop_requested"] else "complete"
    except Exception as exc:
        with LOCK:
            JOBS[job_id].update(status="error", error=str(exc))
    finally:
        cap.release()


def export_clip(source: Path, target: Path, start: float, end: float):
    # Re-encode as browser-compatible H.264 and retain source audio when present.
    # Clamp to the video bounds so boundary events yield a shorter valid clip.
    start = max(0, start)
    duration = max(0.05, end - start)
    command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
               "-ss", f"{start:.3f}", "-i", str(source), "-t", f"{duration:.3f}",
               "-map", "0:v:0", "-map", "0:a?", "-c:v", "libx264", "-preset", "veryfast",
               "-crf", "20", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k",
               "-movflags", "+faststart", str(target)]
    try:
        subprocess.run(command, check=True, capture_output=True, text=True, timeout=600)
    except FileNotFoundError as exc:
        raise RuntimeError("FFmpeg is required to export playable event clips. Install it with: brew install ffmpeg") from exc
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"Could not create event clip: {exc.stderr[-1000:]}") from exc


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("PORT", "8000")))
