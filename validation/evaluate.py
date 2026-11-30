"""Run the current DeepSport analysis pipeline on the labeled validation clips."""
import argparse
import csv
import json
import sys
import uuid
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import app
import vlm_engine as engine


ROOT = Path(__file__).parent
MANIFEST = ROOT / "manifest.csv"
RESULTS = ROOT / "results.json"
EVENT_TITLE = "Match highlight"
EVENT_PROMPT = (
    "Detect a visually supported goal or likely goal, a shot that hits the post or crossbar, "
    "or a goalkeeper save/deflection. Briefly identify which event happened. Do not count "
    "ordinary passes, crosses, shots that miss the goal, or routine play. A likely goal is "
    "allowed when the exact crossing is unclear but nearby frames support that the ball went in."
)

EVENT_PROMPTS = {
    "goal": (
        "Detect a goal or visually supported likely goal. Track the ball relative to the actual "
        "goal mouth. Count a goal when the ball crosses the line between the posts and beneath "
        "the crossbar. If the exact crossing is hidden, count a likely goal only when the shot "
        "trajectory and immediate following frames strongly support that the ball went in. Do "
        "not count a goalkeeper save, a post/crossbar rebound, a shot that misses, or player "
        "reactions alone."
    ),
    "shot_hit_post": (
        "Detect a shot that hits the goal post or crossbar. Require visual evidence that the ball "
        "reaches the frame and contacts it, such as a visible impact or an abrupt rebound at the "
        "frame. Do not count a shot toward goal that misses, a goal, or goalkeeper movement "
        "without ball contact evidence."
    ),
    "none": EVENT_PROMPT,
}


def score(outcomes):
    tp = sum(o["label"] == "positive" and o["detected"] for o in outcomes)
    fp = sum(o["label"] == "negative" and o["detected"] for o in outcomes)
    tn = sum(o["label"] == "negative" and not o["detected"] for o in outcomes)
    fn = sum(o["label"] == "positive" and not o["detected"] for o in outcomes)
    return {
        "clips": len(outcomes), "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
        "accuracy": (tp + tn) / len(outcomes) if outcomes else None,
    }


def run_clip(row, model, overview_fps, quality):
    clip_path = ROOT / row["file"]
    if not clip_path.is_file():
        raise FileNotFoundError(f"Missing validation clip: {clip_path}")
    job_id = "validation-" + uuid.uuid4().hex[:10]
    target_prompt = EVENT_PROMPTS.get(row["event_type"], EVENT_PROMPT)
    event = {"title": EVENT_TITLE, "text": target_prompt, "enabled": True,
             "before_seconds": 10, "after_seconds": 5}
    cfg = {
        "events": [event], "prompts": [f"{EVENT_TITLE}: {target_prompt}"],
        "chunk_seconds": 30, "overlap_seconds": 0, "sample_fps": overview_fps,
        "quality": quality, "base_prompt": "", "ball_tracking": False,
        "model": model,
    }
    with app.LOCK:
        app.JOBS[job_id] = {
            "id": job_id, "status": "queued", "progress": 0,
            "events": [], "error": None, "stop_requested": False,
            "filename": clip_path.name,
        }
    analysis_trace = []
    original_ask = app.engine.ask

    def trace_ask(model_name, frames, question, max_tokens=192):
        result = original_ask(model_name, frames, question, max_tokens)
        analysis_trace.append({
            "stage": "single_pass_detection",
            "frame_count": len(frames),
            "question": question,
            "response": result,
        })
        return result

    app.engine.ask = trace_ask
    try:
        app.process_video(job_id, clip_path, cfg)
    finally:
        app.engine.ask = original_ask
    with app.LOCK:
        job = dict(app.JOBS.pop(job_id))
    if job["status"] == "error":
        raise RuntimeError(f"{clip_path.name}: {job['error']}")
    detections = [
        {"title": e.get("title"), "time_sec": e.get("time"),
         "reason": e.get("reason", "")}
        for e in job["events"]
    ]
    return {
        "clip_id": row["clip_id"], "file": row["file"], "label": row["label"],
        "event_type": row["event_type"], "event_prompt": target_prompt,
        "detected": bool(detections),
        "detections": detections, "analysis_trace": analysis_trace,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=engine.default_model(),
                        help="Model identifier; defaults to the active backend's default")
    parser.add_argument("--overview-fps", type=float, default=1.0)
    parser.add_argument("--quality", choices=("low", "medium", "high"), default="medium")
    parser.add_argument("--clip-ids", nargs="+", help="Run selected manifest clip IDs only")
    parser.add_argument("--output", type=Path, default=RESULTS)
    args = parser.parse_args()

    with MANIFEST.open(newline="") as f:
        clips = list(csv.DictReader(f))
    if args.clip_ids:
        requested = set(args.clip_ids)
        clips = [row for row in clips if row["clip_id"] in requested]
        missing = requested - {row["clip_id"] for row in clips}
        if missing:
            parser.error("unknown clip ID(s): " + ", ".join(sorted(missing)))
    outcomes = []
    for index, row in enumerate(clips, 1):
        print(f"[{index}/{len(clips)}] {row['clip_id']} — {row['label']}", flush=True)
        outcomes.append(run_clip(row, args.model, args.overview_fps, args.quality))

    report = {"model": args.model, "overview_fps": args.overview_fps,
              "quality": args.quality, "prompts_by_event_type": EVENT_PROMPTS,
              "metrics": score(outcomes), "clips": outcomes,
              "false_positives": [o["clip_id"] for o in outcomes
                                  if o["label"] == "negative" and o["detected"]],
              "false_negatives": [o["clip_id"] for o in outcomes
                                  if o["label"] == "positive" and not o["detected"]]}
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["metrics"], indent=2))
    print(f"Detailed single-pass responses and detections: {args.output}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"Validation run failed: {exc}", file=sys.stderr)
        raise
