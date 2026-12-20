from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
WORKSPACE_DIR = Path(os.environ.get("WORKFLOW_WORKSPACE_DIR", str(BASE_DIR / "workspace"))).resolve()
PROJECTS_DIR = WORKSPACE_DIR / "projects"
UPLOADS_DIR = WORKSPACE_DIR / "uploads"
MUSIC_DIR = WORKSPACE_DIR / "music"
FRONTEND_DIR = BASE_DIR / "frontend"

OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")

VIDEO_EXTENSIONS = {
    ".mp4",
    ".mov",
    ".mkv",
    ".avi",
    ".webm",
    ".m4v",
    ".mts",
    ".m2ts",
    ".ts",
    ".wmv",
}

AUDIO_EXTENSIONS = {
    ".mp3",
    ".wav",
    ".m4a",
    ".aac",
    ".ogg",
    ".flac",
    ".opus",
    ".wma",
}

RECOMMENDED_VISION_MODELS = [
    "qwen2.5vl:7b",
    "qwen2.5vl:3b",
    "gemma3:4b",
    "gemma3:12b",
    "llama3.2-vision:11b",
    "minicpm-v:8b",
    "llava:7b",
]

VISION_MODEL_HINTS = (
    "vl",
    "vision",
    "llava",
    "gemma3",
    "minicpm-v",
    "moondream",
    "bakllava",
    "pixtral",
    "internvl",
)


def ensure_workspace_dirs() -> None:
    """Create local workspace directories if they do not exist."""
    PROJECTS_DIR.mkdir(parents=True, exist_ok=True)
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    MUSIC_DIR.mkdir(parents=True, exist_ok=True)
