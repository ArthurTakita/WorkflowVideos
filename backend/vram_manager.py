from __future__ import annotations

import shutil
import subprocess
from typing import Any

import httpx

from .config import OLLAMA_BASE_URL
from .transcriber import get_loaded_whisper_info, unload_whisper_model


def get_gpu_vram_info() -> dict[str, Any]:
    """Query local NVIDIA GPU VRAM usage via nvidia-smi (Windows 10 / Linux)."""
    smi = shutil.which("nvidia-smi")
    if not smi:
        return {"available": False, "gpus": []}
    try:
        proc = subprocess.run(
            [
                smi,
                "--query-gpu=name,memory.used,memory.total,memory.free,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=3,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return {"available": False, "gpus": []}

        gpus: list[dict[str, Any]] = []
        for line in proc.stdout.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 5:
                continue
            try:
                used_mb = float(parts[1])
                total_mb = float(parts[2])
                free_mb = float(parts[3])
                util_pct = float(parts[4]) if parts[4].replace(".", "", 1).isdigit() else 0.0
                gpus.append(
                    {
                        "name": parts[0],
                        "used_mb": round(used_mb, 1),
                        "total_mb": round(total_mb, 1),
                        "free_mb": round(free_mb, 1),
                        "used_pct": round((used_mb / total_mb) * 100.0, 1) if total_mb > 0 else 0.0,
                        "utilization_pct": round(util_pct, 1),
                    }
                )
            except ValueError:
                continue
        return {"available": len(gpus) > 0, "gpus": gpus}
    except Exception:
        return {"available": False, "gpus": []}


def get_ollama_loaded_models(base_url: str = OLLAMA_BASE_URL) -> dict[str, Any]:
    """Return models currently loaded in Ollama VRAM/RAM via GET /api/ps."""
    try:
        with httpx.Client(timeout=2.5) as client:
            resp = client.get(f"{base_url}/api/ps")
            resp.raise_for_status()
            data = resp.json()
    except Exception as exc:
        return {"available": False, "loaded_models": [], "error": str(exc)}

    models: list[dict[str, Any]] = []
    for item in data.get("models", []):
        name = item.get("name") or item.get("model") or ""
        if not name:
            continue
        size = int(item.get("size") or 0)
        size_vram = int(item.get("size_vram") or 0)
        vram_pct = round((size_vram / size) * 100.0, 1) if size > 0 else 0.0
        models.append(
            {
                "name": name,
                "size_bytes": size,
                "size_vram_bytes": size_vram,
                "vram_pct": vram_pct,
                "expires_at": item.get("expires_at", ""),
            }
        )
    return {"available": True, "loaded_models": models, "error": None}


def unload_ollama_model(model_name: str, base_url: str = OLLAMA_BASE_URL) -> dict[str, Any]:
    """Immediately evict a specific Ollama model from VRAM using keep_alive=0."""
    try:
        with httpx.Client(timeout=15.0) as client:
            resp = client.post(
                f"{base_url}/api/generate",
                json={"model": model_name, "keep_alive": 0},
            )
            resp.raise_for_status()
        return {"ok": True, "model": model_name}
    except Exception as exc:
        return {"ok": False, "model": model_name, "error": str(exc)}


def get_ai_memory_status(base_url: str = OLLAMA_BASE_URL) -> dict[str, Any]:
    """Aggregate GPU VRAM stats, active Ollama models, and loaded Whisper model."""
    gpu = get_gpu_vram_info()
    ollama = get_ollama_loaded_models(base_url=base_url)
    whisper = get_loaded_whisper_info()
    total_loaded = len(ollama.get("loaded_models", [])) + (1 if whisper else 0)
    return {
        "gpu": gpu,
        "ollama": ollama,
        "whisper": whisper,
        "total_loaded_count": total_loaded,
    }


def unload_all_models(base_url: str = OLLAMA_BASE_URL) -> dict[str, Any]:
    """Unload all active Ollama models and cached Whisper model to free VRAM."""
    ollama_results: list[dict[str, Any]] = []
    ol_status = get_ollama_loaded_models(base_url=base_url)
    if ol_status.get("available"):
        for m in ol_status.get("loaded_models", []):
            ollama_results.append(unload_ollama_model(m["name"], base_url=base_url))

    whisper_res = unload_whisper_model()
    return {
        "ok": True,
        "ollama_unloaded": ollama_results,
        "whisper_unloaded": whisper_res.get("unloaded"),
        "status": get_ai_memory_status(base_url=base_url),
    }
