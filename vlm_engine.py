"""
Shared VLM inference engine for the live surveillance app.

Backend-pluggable so the same app runs two ways (chosen by the VLM_BACKEND env var):

  * "mlx"    (default) — Qwen2.5-VL via MLX. Fast on Apple Silicon. Native only:
             MLX needs the Metal GPU, which is NOT available inside Docker on macOS.
  * "ollama"          — talks to an Ollama server over HTTP. Cross-platform and
             container-friendly (CPU in a Mac container, GPU on a Linux/NVIDIA host).

Either way, a short burst of recent frames is tiled into ONE montage image and
sent to the model. (The 4-bit Qwen2.5-VL MLX quant degenerates on the multi-image
/ native-video paths but is solid on a single image; the montage keeps us there
while still capturing motion.)

Alert mode: when an `alert_condition` is given, the model is asked to answer
'ALERT: YES/NO' on the first line, which we parse into a structured flag.
"""

import os
import io
import re
import math
import base64
import threading
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageChops, ImageStat

# MLX is the default backend (fast, in-process, Metal GPU on Apple Silicon).
# Set VLM_BACKEND=ollama to talk to an Ollama server instead (e.g. in Docker).
BACKEND = os.environ.get("VLM_BACKEND", "mlx").lower()

# Montage canvas kept near 16:9 at a resolution both backends handle reliably.
CANVAS_W, CANVAS_H = 1280, 720

# Cap tiles in the montage so a long window stays readable (and fast).
MONTAGE_MAX_FRAMES = 12

MLX_MODELS = [
    "mlx-community/Qwen3-VL-32B-Instruct-4bit",
    "mlx-community/Qwen3-VL-8B-Instruct-bf16",
    "mlx-community/Qwen3-VL-8B-Instruct-8bit",
    "mlx-community/Qwen3-VL-32B-Instruct-8bit",
    "OpenGVLab/InternVL3_5-8B-HF",
    "mlx-community/Qwen2.5-VL-3B-Instruct-8bit",   # better quality, ~3.5GB
    "mlx-community/Qwen3-VL-4B-Instruct-8bit",
    "mlx-community/Qwen2.5-VL-3B-Instruct-bf16",   # full precision, ~7.5GB
    "mlx-community/Qwen2.5-VL-7B-Instruct-bf16",   # full precision, ~16.6GB
    "mlx-community/Qwen2.5-VL-3B-Instruct-4bit",   # faster, ~2GB
    "mlx-community/Qwen2.5-VL-7B-Instruct-4bit",   # most accurate, ~4.5GB
]
OLLAMA_MODELS = [
    "qwen2.5vl:3b",   # default, matches the native model family
    "qwen2.5vl:7b",   # more accurate, slower
    "llava:7b",       # alternative vision model
    "moondream",      # tiny & fast, lower quality
]

OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")

_infer_lock = threading.Lock()   # serialize generate() calls


def available_models() -> list[str]:
    if BACKEND == "ollama":
        env_default = os.environ.get("DEFAULT_OLLAMA_MODEL")
        models = list(OLLAMA_MODELS)
        if env_default and env_default in models:
            models.remove(env_default)
            models.insert(0, env_default)
        return models
    return MLX_MODELS


def default_model() -> str:
    return available_models()[0]


# ----------------------------- montage + prompts -----------------------------

def even_indices(total: int, n: int) -> list[int]:
    """Indices for a uniform, ordered sample, including safe one-item sampling."""
    if total <= 0 or n <= 0:
        return []
    if total <= n:
        return list(range(total))
    if n == 1:
        return [total // 2]
    step = (total - 1) / (n - 1)
    return [round(i * step) for i in range(n)]


def sample_even(items: list, n: int) -> list:
    """Uniformly pick up to n items across the list, preserving order."""
    return [items[i] for i in even_indices(len(items), n)]


_PIXEL_DELTA = 18   # per-pixel change (0..255) that counts as "moved"


def motion_score(frames: list[Image.Image], samples: int = 8) -> float:
    """Motion metric = max %% of pixels that changed between consecutive frames.

    Counting *changed pixels* (not the frame-wide average) catches localized
    motion — a person in one corner — that a mean-diff metric washes out.
    Cheap: 96x96 grayscale, negligible next to a VLM inference.
    """
    fr = sample_even(frames, samples)
    if len(fr) < 2:
        return 0.0
    small = [f.convert("L").resize((96, 96)) for f in fr]
    total = 96 * 96
    best = 0.0
    for a, b in zip(small, small[1:]):
        diff = ImageChops.difference(a, b)
        changed = diff.point(lambda p: 255 if p > _PIXEL_DELTA else 0).histogram()[255]
        best = max(best, 100.0 * changed / total)
    return round(best, 2)


def build_montage(frames: list[Image.Image]) -> Image.Image:
    """Tile frames into one time-ordered grid, kept ~16:9 at CANVAS_W x CANVAS_H."""
    n = max(1, len(frames))
    cols = math.ceil(math.sqrt(n))
    rows = math.ceil(n / cols)
    tw, th = CANVAS_W // cols, CANVAS_H // rows

    grid = Image.new("RGB", (cols * tw, rows * th), "black")
    draw = ImageDraw.Draw(grid)
    for i, f in enumerate(frames):
        r, c = divmod(i, cols)
        x, y = c * tw, r * th
        grid.paste(f.convert("RGB").resize((tw, th)), (x, y))
        if n > 1:
            draw.rectangle([x, y, x + 22, y + 16], fill="black")
            draw.text((x + 4, y + 3), str(i + 1), fill="yellow")
    return grid


def _instruction(guidance: str, prompts: list[str], n: int, window_seconds: float,
                 frame_times: list[float] | None = None) -> str:
    context = (
        f"The attached image is a grid of {n} frames sampled in chronological "
        f"order (left-to-right, top-to-bottom; numbered top-left) from one "
        f"{window_seconds:.1f}-second match window. Treat them as one short clip. "
        if n > 1 else
        "The attached image is one sampled frame from a football match. "
    )
    lines = []
    if guidance and guidance.strip():
        lines.append(guidance.strip())
    lines.append("You are analyzing a soccer match. " + context)
    lines.append(
        "Follow the pass-specific instructions below when deciding whether a condition matches. Do not invent visual "
        "evidence or use audio, which is not supplied. Use the full frame sequence and only the supplied visual frames."
    )
    lines.append("Check each condition independently:")
    for i, p in enumerate(prompts, 1):
        lines.append(f"{i}. {p}")
    if frame_times:
        lines.append("Montage frame number to source-video timestamp in seconds: " +
                     ", ".join(f"{i}={t:.3f}" for i, t in enumerate(frame_times, 1)))
    lines.append("")
    lines.append(
        "Reply in exactly this three-line format:\n"
        "MATCHED: <comma-separated condition numbers, or NONE>\n"
        "FRAME: <each matched condition number=montage frame number with clearest evidence, e.g. 1=6, 3=9; or NONE>\n"
        "REASON: <each matched condition number=brief event type and visible action, separated by semicolons; or NONE>\n"
        "Example: 1=Likely goal: shot appears to enter; 2=Goalkeeper saves shot. Keep each description short."
    )
    return "\n".join(lines)


def _is_degenerate(text: str) -> bool:
    """Detect the 4-bit quant collapse (!!!! / repeated special tokens / char runs)."""
    t = (text or "").strip()
    if not t:
        return True
    if "<|im_start|>" in t or "<|im_end|>" in t or "<|vision" in t:
        return True
    excl = t.count("!")
    if excl >= 15 and excl > len(t) * 0.4:
        return True
    if re.search(r"(.)\1{24,}", t):     # any character repeated 25+ times
        return True
    return False


def _parse_multi(text: str, prompts: list[str],
                 frame_times: list[float] | None = None) -> dict:
    text = (text or "").strip()
    lines = text.splitlines()
    matched, reason, timestamps, reasons = [], "", {}, {}
    matched_line = -1
    for idx, ln in enumerate(lines):
        m = re.search(r"MATCHED\s*:\s*(.*)", ln, re.I)
        if m:
            matched_line = idx
            payload = m.group(1).strip()
            if not re.match(r"\s*none", payload, re.I):
                for nstr in re.findall(r"\d+", payload):
                    k = int(nstr)
                    if 1 <= k <= len(prompts):
                        matched.append(prompts[k - 1])
        fm = re.search(r"FRAME\s*:\s*(.*)", ln, re.I)
        if fm and frame_times:
            for number, frame_number in re.findall(r"(\d+)\s*[:=]\s*(\d+)", fm.group(1)):
                k, frame_index = int(number), int(frame_number) - 1
                if 1 <= k <= len(prompts) and 0 <= frame_index < len(frame_times):
                    timestamps[prompts[k - 1]] = frame_times[frame_index]
        rm = re.search(r"REASON\s*:\s*(.*)", ln, re.I)
        if rm:
            payload = rm.group(1).strip()
            for entry in re.finditer(
                    r"(?:^|[;,]\s*)(\d+)\s*[:=]\s*(.*?)(?=(?:[;,]\s*\d+\s*[:=])|$)",
                    payload):
                k, description = int(entry.group(1)), entry.group(2).strip()
                if 1 <= k <= len(prompts) and description:
                    reasons[prompts[k - 1]] = description[:200]
            if not reasons:
                reason = payload
            break
    matched = list(dict.fromkeys(matched))   # dedupe, keep order
    if not reason:
        reason = " ".join(
            line.strip() for line in lines[matched_line + 1:]
            if line.strip() and not re.match(r"\s*(?:FRAME|REASON)\s*:", line, re.I)
        )[:200] if matched_line >= 0 else text[:200]
    if not reason and reasons:
        reason = next(iter(reasons.values()))
    return {"alert": bool(matched), "matched": matched,
            "reason": reason, "reasons": reasons,
            "timestamps": timestamps, "description": text[:300]}


# ------------------------------- MLX backend --------------------------------

_mlx_models: dict[str, tuple] = {}
_mlx_load_lock = threading.Lock()


def _mlx_get(name: str):
    with _mlx_load_lock:
        if name not in _mlx_models:
            from mlx_vlm import load
            if name == "OpenGVLab/InternVL3_5-8B-HF":
                # This upstream checkpoint omits Qwen3's tie_word_embeddings
                # field, which mlx-vlm currently requires in text_config.
                # Defaulting it to Qwen3's untied setting fixes the config in
                # memory without modifying the shared Hugging Face cache.
                import mlx_vlm.utils as mlx_utils

                original_load_config = mlx_utils.load_config

                def load_config_with_qwen3_default(*args, **kwargs):
                    config = original_load_config(*args, **kwargs)
                    text_config = config.get("text_config") if config.get("model_type") == "internvl" else None
                    if isinstance(text_config, dict):
                        text_config.setdefault("tie_word_embeddings", False)
                    return config

                mlx_utils.load_config = load_config_with_qwen3_default
                try:
                    _mlx_models[name] = load(name)
                finally:
                    mlx_utils.load_config = original_load_config
            else:
                _mlx_models[name] = load(name)
        return _mlx_models[name]


def _mlx_generate(model_name: str, frames, instruction: str, max_tokens: int) -> str:
    from mlx_vlm import generate
    from mlx_vlm.prompt_utils import apply_chat_template
    model, processor = _mlx_get(model_name)
    prompt = apply_chat_template(processor, model.config, instruction, num_images=1)
    montage = build_montage(frames)
    with tempfile.TemporaryDirectory() as tmp:
        p = str(Path(tmp) / "montage.jpg")
        montage.save(p, quality=85)
        with _infer_lock:
            res = generate(model, processor, prompt, image=[p],
                           max_tokens=max_tokens, verbose=False)
    return getattr(res, "text", res)


# ------------------------------ Ollama backend -------------------------------

_ollama_ready: set[str] = set()
_ollama_lock = threading.Lock()


def _ollama_ensure(model_name: str):
    """Pull the model into the Ollama server on first use."""
    import requests
    with _ollama_lock:
        if model_name in _ollama_ready:
            return
        tags = requests.get(f"{OLLAMA_HOST}/api/tags", timeout=10).json()
        have = {m["name"] for m in tags.get("models", [])}
        if model_name not in have and f"{model_name}:latest" not in have:
            # Streaming pull; drain the response so it completes before we return.
            with requests.post(f"{OLLAMA_HOST}/api/pull",
                               json={"name": model_name}, stream=True,
                               timeout=None) as r:
                for _ in r.iter_lines():
                    pass
        _ollama_ready.add(model_name)


def _ollama_generate(model_name: str, frames, instruction: str, max_tokens: int) -> str:
    import requests
    _ollama_ensure(model_name)
    montage = build_montage(frames)
    buf = io.BytesIO()
    montage.save(buf, format="JPEG", quality=85)
    b64 = base64.b64encode(buf.getvalue()).decode()
    with _infer_lock:
        r = requests.post(f"{OLLAMA_HOST}/api/generate", json={
            "model": model_name,
            "prompt": instruction,
            "images": [b64],
            "stream": False,
            "options": {"num_predict": max_tokens},
        }, timeout=600)
    r.raise_for_status()
    return r.json().get("response", "")


# --------------------------------- public API --------------------------------

def is_loaded(model_name: str) -> bool:
    return model_name in (_mlx_models if BACKEND == "mlx" else _ollama_ready)


def warm(model_name: str):
    """Preload / pull the model so the first real request is fast. Best-effort."""
    try:
        if BACKEND == "mlx":
            _mlx_get(model_name)
        else:
            _ollama_ensure(model_name)
    except Exception:
        pass


def analyze(model_name: str, frames: list[Image.Image], guidance: str,
            alert_prompts: list[str], max_tokens: int,
            window_seconds: float = 10,
            frame_times: list[float] | None = None) -> dict:
    """Check prompts and map matched conditions to their clearest source frame.

    Retries with a different montage if the quant degenerates (!!!! collapse).
    Blocking — call off the event loop.
    """
    prompts = [str(p).strip() for p in (alert_prompts or []) if str(p).strip()]
    if not prompts:
        return {"alert": False, "matched": [], "reason": "", "description": ""}

    gen = _ollama_generate if BACKEND == "ollama" else _mlx_generate
    raw = ""
    used_frame_times = None
    for count in (MONTAGE_MAX_FRAMES, 6, 1):     # shrink montage on retry
        indexes = even_indices(len(frames), count)
        fr = [frames[i] for i in indexes]
        used_frame_times = ([frame_times[i] for i in indexes]
                            if frame_times is not None and len(frame_times) == len(frames)
                            else None)
        instruction = _instruction(guidance, prompts, len(fr), window_seconds, used_frame_times)
        raw = gen(model_name, fr, instruction, max_tokens)
        if not _is_degenerate(raw):
            break
    if _is_degenerate(raw):
        return {"alert": False, "matched": [], "reason": "",
                "description": "", "degenerate": True}
    return _parse_multi(raw, prompts, used_frame_times)


def ask(model_name: str, frames: list[Image.Image], question: str,
        max_tokens: int = 192) -> str:
    """Ask one direct visual question without imposing the structured alert format."""
    if not frames:
        return ""
    gen = _ollama_generate if BACKEND == "ollama" else _mlx_generate
    raw = ""
    for count in (MONTAGE_MAX_FRAMES, 6, 1):
        indexes = even_indices(len(frames), count)
        raw = gen(model_name, [frames[i] for i in indexes], question, max_tokens)
        if not _is_degenerate(raw):
            break
    return str(raw or "").strip()
