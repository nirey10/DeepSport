"""Ask the configured VLM a direct question about one labeled event window."""
import argparse
import csv
import json
import sys
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import app
import vlm_engine as engine


ROOT = Path(__file__).parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clip_id")
    parser.add_argument("--model", default=engine.default_model())
    parser.add_argument("--window", type=float, default=3.0,
                        help="Focused window length in seconds")
    parser.add_argument("--fps", type=float, default=8.0)
    parser.add_argument("--crop", help="Normalized ROI left,top,right,bottom; e.g. 0.55,0.25,1,0.8")
    parser.add_argument("--question", help="Override the event-specific question")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    with (ROOT / "manifest.csv").open(newline="") as f:
        row = next((r for r in csv.DictReader(f) if r["clip_id"] == args.clip_id), None)
    if row is None:
        parser.error(f"unknown clip ID: {args.clip_id}")
    if row["label"] != "positive":
        parser.error("focused event probes need a positive clip with a marked event time")

    clip = ROOT / row["file"]
    event_time = float(row["event_time_sec"]) - float(row["source_start_sec"])
    window_start = max(0.0, event_time - args.window / 2)
    window_end = min(30.0, event_time + args.window / 2)
    cap = cv2.VideoCapture(str(clip))
    try:
        frames, frame_times = app.extract_frames(cap, window_start, window_end,
                                                 args.fps, 1280)
    finally:
        cap.release()
    indexes = engine.even_indices(len(frames), 12)
    frames = [frames[i] for i in indexes]
    frame_times = [frame_times[i] for i in indexes]
    if not frames:
        raise RuntimeError("No frames could be decoded from the event window.")
    if args.crop:
        left, top, right, bottom = map(float, args.crop.split(","))
        for i, frame in enumerate(frames):
            w, h = frame.size
            box = (round(left * w), round(top * h), round(right * w), round(bottom * h))
            frames[i] = frame.crop(box)

    event_questions = {
        "goal": "Does the ball enter the goal in this sequence, or is a likely goal strongly supported?",
        "shot_hit_post": "Does a shot hit the goal post or crossbar in this sequence?",
    }
    question = args.question or (
        "You are reviewing a short amateur soccer sequence. "
        + event_questions.get(row["event_type"], "Does the marked soccer event occur in this sequence?")
        + " Do not infer a goal from the presence of netting or player reactions alone. "
        "Answer YES, NO, or UNCERTAIN first, then describe the visual evidence briefly."
    )
    guidance = (
        f"The frames cover clip time {window_start:.2f}–{window_end:.2f} seconds in chronological order. "
        "Frame numbers are left-to-right, top-to-bottom. Frame time map: "
        + ", ".join(f"{i + 1}={t:.2f}s" for i, t in enumerate(frame_times))
    )
    generate = engine._ollama_generate if engine.BACKEND == "ollama" else engine._mlx_generate
    answer = generate(args.model, frames, guidance + "\n\n" + question, 256)
    result = {"clip_id": args.clip_id, "model": args.model,
              "event_type": row["event_type"], "window_sec": [window_start, window_end],
              "sample_fps": args.fps, "model_frames": len(frames),
              "crop": args.crop, "question": question, "answer": str(answer)}
    output = args.output or ROOT / f"probe_{args.clip_id}.json"
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
