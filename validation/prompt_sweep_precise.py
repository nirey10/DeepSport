"""Test a frame-grounded, more selective candidate prompt on all six clips."""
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
QUESTION = """Inspect the 12 sampled frames as one chronological 30-second sequence.
Does any frame sequence show a plausible candidate for a goal, a shot hitting the
post/crossbar, or a goalkeeper saving/deflecting a shot?

Count a candidate only when the ball's visible path toward the goal is supported
by a nearby frame showing it entering the goal, contacting the frame, or being
saved/deflected. An unclear outcome may still be a candidate if those frames show
the ball approaching the goal and the relevant contact/reaction. Do not infer an
event from a player pose, goalkeeper movement, or a ball merely disappearing.
Do not count routine play or shots clearly wide.

If YES, give the exact numbered montage frame(s) that show the evidence and copy
the corresponding timestamp from the supplied map. Do not estimate frame numbers
or timestamps. If the evidence is not in the supplied frames, answer NO.

Return exactly:
CANDIDATE: YES or NO
TYPE: goal / post-crossbar / goalkeeper-save / uncertain / none
EVIDENCE_FRAME: frame number(s), or none
TIME: timestamp copied from the map, or none
EVIDENCE: one short description tied to those frames"""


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
        guidance = (
            "The full clip is represented by these chronological frames. Frame-time map: "
            + ", ".join(f"{i + 1}={t:.2f}s" for i, t in enumerate(times))
        )
        print(f"[{index}/{len(clips)}] {row['clip_id']} ({row['label']})", flush=True)
        answer = engine._mlx_generate(MODEL, frames, guidance + "\n\n" + QUESTION, 192)
        results.append({
            "clip_id": row["clip_id"], "label": row["label"],
            "event_type": row["event_type"], "frame_times": times,
            "question": QUESTION, "answer": str(answer),
        })
        print(str(answer).strip(), flush=True)
    output = ROOT / "prompt_sweep_precise_8b_bf16.json"
    output.write_text(json.dumps({"model": MODEL, "question": QUESTION,
                                  "results": results}, indent=2) + "\n")
    print(f"Saved {output}", flush=True)


if __name__ == "__main__":
    main()
