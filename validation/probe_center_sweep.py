"""Test a balanced candidate question around each clip's marked event center."""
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
MODEL = "mlx-community/Qwen3-VL-8B-Instruct-bf16"
QUESTION = """Review this focused soccer sequence for a goal, a shot hitting the
post/crossbar, or a goalkeeper save/deflection. This is candidate screening:
include a plausible event if the frames show a shot directed toward the goal and
supporting ball or goalkeeper movement, even if the exact result is unclear.
Do not count an ordinary pass, a shot clearly wide, or player/goalkeeper movement
without a related ball trajectory. A ball briefly hidden near the goal may still
support a candidate when the surrounding frames show the shot and immediate play.

Use the frame-time map. Answer:
CANDIDATE: YES or NO
TYPE: goal / post-crossbar / goalkeeper-save / uncertain / none
FRAME: best evidence frame number, or none
TIME: copy that frame's timestamp, or none
EVIDENCE: brief description of the sequence"""


def main():
    with (ROOT / "manifest.csv").open(newline="") as f:
        clips = list(csv.DictReader(f))
    print(f"Loading {MODEL} once", flush=True)
    engine._mlx_get(MODEL)
    results = []
    for index, row in enumerate(clips, 1):
        center = 15.0
        start, end = center - 3, center + 3
        cap = cv2.VideoCapture(str(ROOT / row["file"]))
        try:
            frames, times = app.extract_frames(cap, start, end, 8, 1280)
        finally:
            cap.release()
        indexes = engine.even_indices(len(frames), 12)
        frames = [frames[i] for i in indexes]
        times = [times[i] for i in indexes]
        guidance = (
            f"Frames cover clip time {start:.2f}s to {end:.2f}s in chronological order. "
            "Frame-time map: " + ", ".join(f"{i + 1}={t:.2f}s" for i, t in enumerate(times))
        )
        print(f"[{index}/{len(clips)}] {row['clip_id']} ({row['label']})", flush=True)
        answer = engine._mlx_generate(MODEL, frames, guidance + "\n\n" + QUESTION, 192)
        results.append({
            "clip_id": row["clip_id"], "label": row["label"],
            "event_type": row["event_type"], "window_sec": [start, end],
            "frame_times": times, "question": QUESTION, "answer": str(answer),
        })
        print(str(answer).strip(), flush=True)
    output = ROOT / "probe_center_sweep_8b_bf16.json"
    output.write_text(json.dumps({"model": MODEL, "question": QUESTION,
                                  "results": results}, indent=2) + "\n")
    print(f"Saved {output}", flush=True)


if __name__ == "__main__":
    main()
