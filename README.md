# DeepSport — football match event finder

A local web app for uploading a football match, describing events in plain English, and reviewing detected event timestamps. It reuses the Qwen2.5-VL model engine and MLX/Ollama backends from `DeepSurveillanceLocal`.

## Run

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
brew install ffmpeg
python app.py
```

Open http://127.0.0.1:8000. On Apple Silicon, MLX is the default and runs locally on Metal; the default model is Qwen3-VL Instruct 32B 4-bit. Use `pip install -r requirements.txt` to ensure a recent `mlx-vlm` version with Qwen3-VL support. To use Ollama instead, set `VLM_BACKEND=ollama` and `OLLAMA_HOST` before starting the app; Ollama uses its own model list and defaults to `qwen2.5vl:3b`.

To download or verify every model listed for the active backend before analysis, run `python download_models.py` from this project with the same virtual environment and backend settings. Already cached models are skipped/reused.

The MLX model menu also includes Qwen3-VL Instruct 32B in 4-bit and 8-bit, plus full-precision BF16 variants: Qwen2.5-VL 3B and 7B, and Qwen3-VL 8B, and [InternVL 3.5 8B](https://huggingface.co/OpenGVLab/InternVL3_5-8B-HF). These 32B models require substantial memory and disk space (about 19.6 GB for 4-bit and more for 8-bit). MLX downloads a selected model on its first load and caches it locally. The InternVL 3.5 checkpoint requires `mlx-vlm>=0.7.12`, included in `requirements.txt`.

YOLO ball hints are an optional per-analysis feature. Install them with `pip install -r requirements-yolo.txt`, then enable **YOLO ball tracking hints** in the general settings. The first enabled analysis downloads the pretrained `yolo11n.pt` weights. It detects the COCO sports-ball class on up to 12 sampled frames per chunk and adds approximate normalized ball coordinates and rough track IDs to the VLM context. Treat these as hints: small, distant, or occluded balls may be missed, and false detections can occur.

## Workflow and settings

- Upload a match video (MP4, MOV, MKV, AVI, WebM, or M4V; 20 GB maximum).
- The Goal event is enabled by default. You can edit its title and detection description or add other event prompts.
- Defaults: Qwen3-VL 32B 4-bit, 30-second chunks, 5-second overlap, 2 FPS sampling, high image quality, and an amateur-match base prompt. The model makes one detection pass over each complete chunk, using up to 12 frames sampled across that chunk. YOLO ball tracking hints are optional and off by default. You can edit these for each analysis.
- Review detected event timestamps and explanations, and play each event's time range from the uploaded source video. Separate event MP4 files are not generated or stored.
- Stop a running analysis gracefully. The active model call finishes, then no further chunks are analyzed; partial detections remain available.

Videos are analyzed in chronological order in a background job. The selected sampling rate controls frame extraction (up to 2 FPS); the model uniformly selects up to 12 frames across each complete configured chunk and checks each enabled event description directly. The returned evidence-frame timestamp is used when available. The model analyzes sampled images only; audio is not sent. Review detections against the source footage.

The server saves uploaded matches in `media/`; event results are kept in memory. Event videos play directly from those source files, so no extra MP4 clips are created. Jobs are cleared when the app restarts.

## Files

- `app.py` — FastAPI upload, background analysis, and status API
- `ball_tracker.py` — optional YOLO ball-position hints for each analyzed chunk
- `vlm_engine.py` — shared Qwen2.5-VL inference adapter, copied from DeepSurveillanceLocal
- `static/index.html` — upload, configuration, progress, and event timestamp review UI
- `requirements-yolo.txt` — optional Ultralytics dependency for ball tracking
