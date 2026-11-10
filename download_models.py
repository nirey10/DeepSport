"""Download every model configured for the active DeepSport backend.

Run with the same Python environment and backend settings used to start app.py:
    python download_models.py
"""
import json
import sys

import vlm_engine as engine


def download_mlx_models(models: list[str]) -> int:
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print("Missing huggingface_hub. Install the app requirements first.", file=sys.stderr)
        return 1

    failures = []
    for model in models:
        print(f"\nDownloading or checking cache: {model}", flush=True)
        try:
            path = snapshot_download(repo_id=model)
            print(f"Ready: {model}\n  Cache: {path}", flush=True)
        except Exception as exc:
            failures.append((model, str(exc)))
            print(f"FAILED: {model}: {exc}", file=sys.stderr, flush=True)

    if failures:
        print("\nSome models could not be downloaded:", file=sys.stderr)
        for model, error in failures:
            print(f"- {model}: {error}", file=sys.stderr)
        return 1
    return 0


def download_ollama_models(models: list[str]) -> int:
    try:
        import requests
    except ImportError:
        print("Missing requests. Install the app requirements first.", file=sys.stderr)
        return 1

    failures = []
    host = engine.OLLAMA_HOST
    for model in models:
        print(f"\nPulling or checking cache: {model} from {host}", flush=True)
        try:
            with requests.post(
                f"{host}/api/pull",
                json={"name": model, "stream": True},
                stream=True,
                timeout=(15, None),
            ) as response:
                response.raise_for_status()
                for line in response.iter_lines(decode_unicode=True):
                    if not line:
                        continue
                    update = json.loads(line)
                    status = update.get("status", "")
                    total = update.get("total")
                    completed = update.get("completed")
                    if total and completed is not None:
                        print(f"  {status}: {completed * 100 / total:.1f}%", flush=True)
                    elif status:
                        print(f"  {status}", flush=True)
                    if update.get("error"):
                        raise RuntimeError(update["error"])
            print(f"Ready: {model}", flush=True)
        except Exception as exc:
            failures.append((model, str(exc)))
            print(f"FAILED: {model}: {exc}", file=sys.stderr, flush=True)

    if failures:
        print("\nSome models could not be downloaded:", file=sys.stderr)
        for model, error in failures:
            print(f"- {model}: {error}", file=sys.stderr)
        return 1
    return 0


def main() -> int:
    models = engine.available_models()
    if not models:
        print("No models are configured for this backend.", file=sys.stderr)
        return 1

    print(f"Backend: {engine.BACKEND}")
    print(f"Models to check/download: {len(models)}")
    if engine.BACKEND == "mlx":
        return download_mlx_models(models)
    if engine.BACKEND == "ollama":
        return download_ollama_models(models)
    print(f"Unsupported VLM_BACKEND: {engine.BACKEND}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
