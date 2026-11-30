# Event validation set

Six silent, 30-second H.264 clips cut from `IMG_5949 2.MOV`. Positive windows are centered on the three events and negative windows are sampled elsewhere without overlapping them. The negative clips were screened with sampled-frame contact sheets, not exhaustively annotated frame by frame, so review them if you notice another target event.

The binary target is a goal/likely goal, shot hitting the post or crossbar, or goalkeeper save/deflection. The two goals and post shot are positive examples. The three other clips are labeled negative. The manifest records source offsets and event times.

Run the current DeepSport pipeline on all clips from the project root with the project's active backend and model:

```sh
.venv/bin/python validation/evaluate.py
```

The script processes clips sequentially without copying them into `media/`, then writes per-clip detections, false-positive and false-negative clip IDs, and precision/recall/F1/accuracy to `validation/results.json`. You can override the model, overview rate, or quality with `--model`, `--overview-fps`, and `--quality`.

This is a small initial validation sample. Metrics will be highly sensitive to each clip and are not a stable estimate of match-wide performance.

## Prompt experiments

`prompt_sweep.py`, `prompt_sweep_precise.py`, `prompt_sweep_evidence.py`, and `prompt_sweep_crop.py` compare direct questions with the 8B BF16 VLM, keeping the model loaded once per run. The permissive full-chunk question found candidates in all three marked positives, but also all three negatives. Evidence-strict and goal-area-crop questions returned no candidates, including on the positives. `prompt_sweep_32b.py` compared three prompts on 32B 4-bit: the broad prompt found two positives and two negatives; the two stricter prompts found no positives. `verify_center_32b.json` records that centered verification also returned NO for all six clips. This small set does not show a prompt that reliably separates positives from negatives, and the negative clips have not been exhaustively annotated.

The app now runs one direct detection pass per full chunk, so the older candidate and verification metrics above describe prior experiments only. `evaluate.py` evaluates the current single-pass behavior and writes the raw model response and detected timestamps for each clip. The app defaults to 32B 4-bit based on the prior prompt comparisons; the new single-pass results should be reviewed against the clips because this is a changed pipeline.
