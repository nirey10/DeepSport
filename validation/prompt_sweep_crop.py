"""Test full-chunk candidate screening using enlarged goal-area crops."""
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
ROI = (0.55, 0.20, 1.0, 0.85)
QUESTION = """Search these enlarged goal-area frames across the whole chunk for a
goal, a shot hitting the post/crossbar, or a goalkeeper save/deflection. Treat
this as candidate screening: allow an unclear outcome when the ball's path and
nearby frames suggest a shot at the goal. Do not count a player near the goal or
goalkeeper movement without related ball action. Use the exact frame-time map.

Return:
CANDIDATE: YES or NO
FRAME: frame number, or NONE
EVIDENCE: brief visual cue, or NONE"""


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
        crops = []
        for frame in frames:
            w, h = frame.size
            box = tuple(round(v * dim) for v, dim in zip(ROI, (w, h, w, h)))
            crops.append(frame.crop(box))
        guidance = (
            "Frames are chronological crops of the goal-side of the full 30-second clip. "
            "Frame-time map: " + ", ".join(f"{i + 1}={t:.2f}s" for i, t in enumerate(times))
        )
        print(f"[{index}/{len(clips)}] {row['clip_id']} ({row['label']})", flush=True)
        answer = engine._mlx_generate(MODEL, crops, guidance + "\n\n" + QUESTION, 160)
        results.append({"clip_id": row["clip_id"], "label": row["label"],
                        "event_type": row["event_type"], "frame_times": times,
                        "roi": ROI, "question": QUESTION, "answer": str(answer)})
        print(str(answer).strip(), flush=True)
    output = ROOT / "prompt_sweep_crop_8b_bf16.json"
    output.write_text(json.dumps({"model": MODEL, "question": QUESTION,
                                  "roi": ROI, "results": results}, indent=2) + "\n")
    print(f"Saved {output}", flush=True)


if __name__ == "__main__":
    main()
