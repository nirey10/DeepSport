# DeepSport — football match event finder

A local web app for uploading a football match, describing events in plain English, and reviewing the resulting timestamped clips. It reuses the Qwen2.5-VL model engine and MLX/Ollama backends from `DeepSurveillanceLocal`.

## Run

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
brew install ffmpeg
python app.py
```

Open http://127.0.0.1:8000. On Apple Silicon, MLX is the default and runs locally on Metal; the default model is now Qwen3-VL 8B 8-bit. Qwen3-VL 4B 8-bit is also available. Use `pip install -r requirements.txt` to ensure a recent `mlx-vlm` version with Qwen3-VL support. To use Ollama instead, set `VLM_BACKEND=ollama` and `OLLAMA_HOST` before starting the app; Ollama uses its own model list and defaults to `qwen2.5vl:3b`.

To download or verify every model listed for the active backend before analysis, run `python download_models.py` from this project with the same virtual environment and backend settings. Already cached models are skipped/reused.

The MLX model menu also includes full-precision BF16 variants: Qwen2.5-VL 3B and 7B, and Qwen3-VL 8B, plus [InternVL 3.5 8B](https://huggingface.co/OpenGVLab/InternVL3_5-8B-HF). These large models require more memory and disk space than their quantized counterparts. MLX downloads a selected model on its first load and caches it locally. The InternVL 3.5 checkpoint requires `mlx-vlm>=0.7.12`, included in `requirements.txt`.

## Workflow and settings

- Upload a match video (MP4, MOV, MKV, AVI, WebM, or M4V; 20 GB maximum).
- Add a short title and a separate plain language detection description per event, with its own before/after clip window. Results use the short title.
- Defaults: 18-second chunks, 6-second overlap, an amateur-match base prompt, and a goal event prompt. You can edit these for each analysis. General settings also include frame sampling rate, model input resolution, and model selection.
- Result clips retain the source video's original frame rate and resolution, use browser-compatible H.264, and retain audio when present. Requested clip ranges are clamped at the start and end of the source video.
- Watch progress and play each generated event clip in the results list.
- Stop a running analysis gracefully. The active model call and its clip exports finish, then no further chunks are analyzed; partial detections remain available.

Videos are analyzed in chronological order in a background job. Sample rate sets the source-time intervals used to extract frames. Chunk length and overlap alone determine window starts and stride. Up to 12 chronological frames are shown to the model per window, so higher input sampling rates are uniformly reduced to that montage limit. The model is asked to identify the clearest evidence frame; that frame's source timestamp is used for the event and crop. If the model omits a frame index, the app falls back to the window midpoint and marks that time as approximate. Exported clips retain source playback speed. The model analyzes sampled images only; audio is not sent. Review detections against the source footage.

The server saves uploaded matches and generated clips in `media/`. Jobs currently live in memory and are cleared when the app restarts.

## Files

- `app.py` — FastAPI upload, background analysis, status API, and clip export
- `vlm_engine.py` — shared Qwen2.5-VL inference adapter, copied from DeepSurveillanceLocal
- `static/index.html` — upload, configuration, progress, and clip review UI
