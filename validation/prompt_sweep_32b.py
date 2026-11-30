"""Compare candidate-screen prompt variants with one loaded 32B model."""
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
from evaluate import score


ROOT = Path(__file__).parent
MODEL = "mlx-community/Qwen3-VL-32B-Instruct-4bit"
PROMPTS = {
    "broad_candidate": """Review the whole 30-second soccer sequence for a candidate goal,
shot hitting the post/crossbar, or goalkeeper save/deflection. This is a high-recall
screen: include a plausible attacking shot toward goal, ball near the goal mouth,
goalkeeper save reaction, or an unclear likely goal. The exact crossing/contact need
not be visible. Do not count routine play or player/goalkeeper movement without related
ball action. Identify the earliest sampled frame supporting a candidate.
Return CANDIDATE: YES/NO, FRAME: number or NONE, EVIDENCE: brief cue.""",
    "evidence_balanced": """Inspect the whole 30-second sequence for a goal, post/crossbar hit,
or goalkeeper save/deflection. A candidate needs ball movement toward the actual goal
and nearby visual evidence of entry, frame contact/rebound, or keeper contact/deflection.
If the ball is briefly hidden, adjacent frames may support the event. A shot toward goal,
a goalkeeper dive, or player position alone is not enough. Return CANDIDATE: YES only
when this event-specific sequence is plausible; otherwise NO. Give the earliest supporting
montage frame and one short reason. Format CANDIDATE: YES/NO; FRAME: number/NONE; EVIDENCE.""",
    "onset_localization": """Search the entire 30-second sequence for a plausible goal,
post/crossbar impact, or goalkeeper save. Allow an unclear outcome only when ball motion
and nearby frames support one of these events; do not count a shot attempt by itself.
When you find one, select the earliest frame showing the event sequence, before its later
aftermath. Use the supplied frame-time map and copy the frame number exactly. If only
routine play or an unsupported shot is shown, answer NO.
Return CANDIDATE: YES/NO; FRAME: number/NONE; EVIDENCE: short cue.""",
}


def candidate_yes(answer):
    return bool(re.search(r"CANDIDATE\s*:\s*YES\b", answer, re.I))


def main():
    with (ROOT / "manifest.csv").open(newline="") as f:
        clips = list(csv.DictReader(f))
    print(f"Loading {MODEL} once", flush=True)
    engine._mlx_get(MODEL)
    results = {name: [] for name in PROMPTS}
    for clip_index, row in enumerate(clips, 1):
        cap = cv2.VideoCapture(str(ROOT / row["file"]))
        try:
            frames, times = app.extract_frames(cap, 0, 30, 2, 1280)
        finally:
            cap.release()
        indexes = engine.even_indices(len(frames), 12)
        frames = [frames[i] for i in indexes]
        times = [times[i] for i in indexes]
        mapping = ", ".join(f"{i + 1}={t:.2f}s" for i, t in enumerate(times))
        for name, prompt in PROMPTS.items():
            question = (
                f"Frames cover the complete clip chronologically. Frame-time map: {mapping}\n\n"
                + prompt
            )
            print(f"[{clip_index}/{len(clips)}] {row['clip_id']} · {name}", flush=True)
            answer = str(engine._mlx_generate(MODEL, frames, question, 192))
            yes = candidate_yes(answer)
            results[name].append({
                "clip_id": row["clip_id"], "label": row["label"],
                "event_type": row["event_type"], "detected": yes,
                "frame_times": times, "answer": answer,
            })
            print(answer.strip().replace("\n", " "), flush=True)
    summaries = {}
    for name, outcomes in results.items():
        summaries[name] = score(outcomes)
    output = ROOT / "prompt_sweep_32b.json"
    output.write_text(json.dumps({"model": MODEL, "prompts": PROMPTS,
                                  "metrics": summaries, "results": results}, indent=2) + "\n")
    print(json.dumps(summaries, indent=2), flush=True)
    print(f"Saved {output}", flush=True)


if __name__ == "__main__":
    main()
