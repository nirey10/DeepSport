"""Run a strict, focused confirmation question for each broad candidate."""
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
INITIAL = ROOT / "prompt_sweep_8b_bf16.json"
QUESTION = """Strictly verify whether the requested event is visible in this focused
sequence. Use the ball's visible position and movement relative to the actual goal
mouth, posts, crossbar, and goalkeeper.

CONFIRMED only if the frames show the ball entering the goal, contacting the post
or crossbar, or being saved/deflected by the goalkeeper. A shot attempt, goalkeeper
movement, player reaction, or ball disappearing from view by itself is not proof.
If a clear shot is visible but its outcome/contact is hidden, answer UNCERTAIN.
If no event-specific evidence is visible, answer REJECT.

Return: VERDICT: CONFIRMED / UNCERTAIN / REJECT; TYPE; strongest visible evidence."""


def main():
    report = json.loads(INITIAL.read_text())
    clips = {row["clip_id"]: row for row in report["results"]}
    print(f"Loading {MODEL} once", flush=True)
    engine._mlx_get(MODEL)
    results = []
    for index, row in enumerate(clips.values(), 1):
        candidate = row["answer"]
        try:
            candidate_time = float(candidate.split("TIME:", 1)[1].splitlines()[0].strip().rstrip("s"))
        except (IndexError, ValueError):
            candidate_time = 15.0
        clip = ROOT / "clips" / f"{row['clip_id']}.mp4"
        start, end = max(0.0, candidate_time - 2), min(30.0, candidate_time + 2)
        cap = cv2.VideoCapture(str(clip))
        try:
            frames, times = app.extract_frames(cap, start, end, 8, 1280)
        finally:
            cap.release()
        selected = engine.even_indices(len(frames), 12)
        frames = [frames[i] for i in selected]
        times = [times[i] for i in selected]
        guidance = (
            f"This is a focused verification of a candidate near {candidate_time:.2f}s. "
            f"Frames run from {start:.2f}s to {end:.2f}s. Frame-to-time map: "
            + ", ".join(f"{i + 1}={t:.2f}s" for i, t in enumerate(times))
        )
        print(f"[{index}/{len(clips)}] {row['clip_id']} ({row['label']}) at {candidate_time:.2f}s",
              flush=True)
        answer = engine._mlx_generate(MODEL, frames, guidance + "\n\n" + QUESTION, 192)
        results.append({
            "clip_id": row["clip_id"], "label": row["label"],
            "candidate_time": candidate_time, "window_sec": [start, end],
            "frame_times": times, "question": QUESTION, "answer": str(answer),
        })
        print(str(answer).strip(), flush=True)
    output = ROOT / "verify_sweep_8b_bf16.json"
    output.write_text(json.dumps({"model": MODEL, "question": QUESTION,
                                  "results": results}, indent=2) + "\n")
    print(f"Saved {output}", flush=True)


if __name__ == "__main__":
    main()
