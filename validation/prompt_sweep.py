"""Load one VLM checkpoint once and ask the same candidate question on all clips."""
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
QUESTION = """Review the entire 30-second soccer sequence as one event-search pass.
Decide whether it contains a plausible candidate for any of these events:
1. A goal or likely goal: a shot appears to enter the actual goal, including when
   the tiny ball is briefly hidden but its trajectory and the immediate sequence
   support that it went in.
2. A shot that hits the goal post or crossbar.
3. A goalkeeper save or deflection of a shot.

This is candidate discovery, so include a plausible event when the exact outcome
is unclear. Look for a shot or ball moving toward the goal together with a
goalkeeper reaction, a ball changing direction at the frame, or an immediate
goal response. Do not count routine passes, crosses, player movement near goal,
or a shot that clearly misses. Player reactions alone are not enough.

Answer in this format:
CANDIDATE: YES or NO
TYPE: goal / post-crossbar / goalkeeper-save / uncertain / none
TIME: approximate clip time in seconds, or none
EVIDENCE: brief visible sequence supporting the decision"""


def main():
    with (ROOT / "manifest.csv").open(newline="") as f:
        clips = list(csv.DictReader(f))

    print(f"Loading {MODEL} once", flush=True)
    engine._mlx_get(MODEL)
    results = []
    for index, row in enumerate(clips, 1):
        clip = ROOT / row["file"]
        cap = cv2.VideoCapture(str(clip))
        try:
            frames, times = app.extract_frames(cap, 0, 30, 2, 1280)
        finally:
            cap.release()
        selected = engine.even_indices(len(frames), 12)
        frames = [frames[i] for i in selected]
        times = [times[i] for i in selected]
        guidance = (
            "Frames are chronological samples from the entire 30-second clip. "
            "Frame-to-time map: " + ", ".join(
                f"{i + 1}={t:.2f}s" for i, t in enumerate(times))
        )
        print(f"[{index}/{len(clips)}] {row['clip_id']} ({row['label']})", flush=True)
        answer = engine._mlx_generate(MODEL, frames, guidance + "\n\n" + QUESTION, 256)
        results.append({
            "clip_id": row["clip_id"], "label": row["label"],
            "event_type": row["event_type"], "model": MODEL,
            "frames": len(frames), "frame_times": times,
            "question": QUESTION, "answer": str(answer),
        })
        print(str(answer).strip(), flush=True)

    output = ROOT / "prompt_sweep_8b_bf16.json"
    output.write_text(json.dumps({"model": MODEL, "question": QUESTION,
                                  "results": results}, indent=2) + "\n")
    print(f"Saved {output}", flush=True)


if __name__ == "__main__":
    main()
