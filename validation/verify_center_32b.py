"""Check whether 32B can verify each marked event in a correctly centered window."""
import csv
import json
import re
import sys
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import app
import vlm_engine as engine


ROOT = Path(__file__).parent
MODEL = "mlx-community/Qwen3-VL-32B-Instruct-4bit"
QUESTION_BY_TYPE = {
    "goal": """Check this focused sequence for a goal or likely goal. Track the ball
relative to the actual goal mouth. Answer YES if the ball enters between the posts
and beneath the bar, or if the shot trajectory and immediate frames strongly support
that it went in even though the exact crossing is obscured. Answer NO for a save,
post rebound, shot that misses, or routine play. Player reactions alone are not proof.
Return VERDICT: YES/NO/UNCERTAIN, FRAME: number/NONE, EVIDENCE: brief cue.""",
    "shot_hit_post": """Check this focused sequence for a shot hitting the post or
crossbar. Answer YES only if the ball visibly contacts the frame or visibly rebounds
at the point of contact. A shot toward goal, goalkeeper movement, or ball disappearing
is not enough. Return VERDICT: YES/NO/UNCERTAIN, FRAME: number/NONE, EVIDENCE: brief cue.""",
    "none": """Check this focused sequence for a goal, shot hitting the post/crossbar,
or goalkeeper save/deflection. Require event-specific ball movement and visible goal,
frame, or goalkeeper interaction; a shot attempt or player movement alone is not enough.
Return VERDICT: YES/NO/UNCERTAIN, FRAME: number/NONE, EVIDENCE: brief cue.""",
}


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
            f"High-resolution frames span clip time {start:.2f}–{end:.2f}s, chronologically. "
            "Frame-time map: " + ", ".join(f"{i + 1}={t:.2f}s" for i, t in enumerate(times))
        )
        print(f"[{index}/{len(clips)}] {row['clip_id']} ({row['label']})", flush=True)
        answer = str(engine._mlx_generate(
            MODEL, frames, guidance + "\n\n" + QUESTION_BY_TYPE[row["event_type"]], 192))
        verdict = re.search(r"VERDICT\s*:\s*(YES|NO|UNCERTAIN)", answer, re.I)
        results.append({
            "clip_id": row["clip_id"], "label": row["label"],
            "event_type": row["event_type"], "window_sec": [start, end],
            "frame_times": times,
            "verdict": verdict.group(1).upper() if verdict else "UNPARSED",
            "question": QUESTION_BY_TYPE[row["event_type"]], "answer": answer,
        })
        print(answer.strip().replace("\n", " "), flush=True)
    output = ROOT / "verify_center_32b.json"
    output.write_text(json.dumps({"model": MODEL, "results": results}, indent=2) + "\n")
    print(f"Saved {output}", flush=True)


if __name__ == "__main__":
    main()
