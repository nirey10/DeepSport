"""Test a middle-ground candidate prompt requiring event-specific evidence."""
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
QUESTION = """Search the full 30-second soccer sequence for these target events.
Be lenient about a tiny or briefly hidden ball, but decide based on the sequence:

- Goal: the ball's path and nearby frames support that it went between the posts
  and into the goal, even if the exact line crossing is hard to see.
- Post/crossbar: the ball reaches the goal frame and visibly rebounds or changes
  direction at the point of contact.
- Goalkeeper save/deflection: the ball reaches the goalkeeper and is blocked,
  caught, or visibly changes direction.

A shot toward goal by itself is not enough. Do not infer an event from a dive,
player position, or a ball disappearing without related ball movement in nearby
frames. Return YES if at least one target event is supported; otherwise NO.
For YES, give the earliest sampled frame that supports the event and copy its
timestamp exactly from the map.

Return:
CANDIDATE: YES or NO
TYPE: goal / post-crossbar / goalkeeper-save / none
FRAME: number, or NONE
TIME: mapped timestamp, or NONE
EVIDENCE: brief visible sequence"""


def main():
    with (ROOT / "manifest.csv").open(newline="") as f:
        clips = list(csv.DictReader(f))
    print(f"Loading {MODEL} once", flush=True)
    engine._mlx_get(MODEL)
    results = []
    for index, row in enumerate(clips, 1):
        cap = cv2.VideoCapture(str(ROOT / row["file"]))
        try:
            frames, times = app.extract_frames(cap, 0, 30, 2, 1280)
        finally:
            cap.release()
        indexes = engine.even_indices(len(frames), 12)
        frames = [frames[i] for i in indexes]
        times = [times[i] for i in indexes]
        guidance = "Full clip sampled chronologically. Frame-time map: " + ", ".join(
            f"{i + 1}={t:.2f}s" for i, t in enumerate(times))
        print(f"[{index}/{len(clips)}] {row['clip_id']} ({row['label']})", flush=True)
        answer = engine._mlx_generate(MODEL, frames, guidance + "\n\n" + QUESTION, 192)
        results.append({"clip_id": row["clip_id"], "label": row["label"],
                        "event_type": row["event_type"], "frame_times": times,
                        "question": QUESTION, "answer": str(answer)})
        print(str(answer).strip(), flush=True)
    output = ROOT / "prompt_sweep_evidence_8b_bf16.json"
    output.write_text(json.dumps({"model": MODEL, "question": QUESTION,
                                  "results": results}, indent=2) + "\n")
    print(f"Saved {output}", flush=True)


if __name__ == "__main__":
    main()
