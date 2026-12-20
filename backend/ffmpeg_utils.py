from __future__ import annotations

import functools
import json
import shutil
import subprocess
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image, ImageOps

from .models import VideoMetadata


def find_ffmpeg() -> Optional[str]:
    return shutil.which("ffmpeg")


def find_ffprobe() -> Optional[str]:
    return shutil.which("ffprobe")


@functools.lru_cache(maxsize=1)
def check_nvenc_available() -> bool:
    """Verify whether h264_nvenc actually works on the local GPU (e.g., RTX 3060 Ti)."""
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        return False
    try:
        proc = subprocess.run(
            [
                ffmpeg,
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                "color=c=black:s=128x128:d=0.1",
                "-c:v",
                "h264_nvenc",
                "-preset",
                "p5",
                "-rc",
                "vbr",
                "-cq",
                "20",
                "-pix_fmt",
                "yuv420p",
                "-f",
                "null",
                "-",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=10,
            check=False,
        )
        return proc.returncode == 0
    except Exception:
        return False


def _parse_fps(rate_str: str) -> float:
    if not rate_str or rate_str == "0/0":
        return 30.0
    if "/" in rate_str:
        num, den = rate_str.split("/", 1)
        try:
            d = float(den)
            return float(num) / d if d != 0 else 30.0
        except ValueError:
            return 30.0
    try:
        return float(rate_str)
    except ValueError:
        return 30.0


def probe_video(video_path: str | Path) -> VideoMetadata:
    """Read video/audio metadata using ffprobe."""
    ffprobe = find_ffprobe()
    if not ffprobe:
        raise RuntimeError(
            "ffprobe não encontrado no PATH. Instale o FFmpeg para usar o WorkflowVideos."
        )

    p = Path(video_path).resolve()
    if not p.exists() or not p.is_file():
        raise FileNotFoundError(f"Arquivo de vídeo não encontrado: {p}")

    proc = subprocess.run(
        [
            ffprobe,
            "-v",
            "quiet",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(p),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Erro ao ler vídeo com ffprobe: {proc.stderr.strip()}")

    data = json.loads(proc.stdout or "{}")
    streams = data.get("streams", [])
    fmt = data.get("format", {})

    v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)

    if not v_stream:
        raise RuntimeError(f"Nenhuma faixa de vídeo encontrada em: {p.name}")

    duration = 0.0
    for candidate in (fmt.get("duration"), v_stream.get("duration")):
        if candidate is not None:
            try:
                duration = float(candidate)
                if duration > 0:
                    break
            except (TypeError, ValueError):
                pass

    fps = _parse_fps(v_stream.get("avg_frame_rate") or v_stream.get("r_frame_rate") or "30/1")
    if fps <= 0 or fps > 240:
        fps = 30.0

    return VideoMetadata(
        path=str(p),
        filename=p.name,
        duration=round(duration, 3),
        width=int(v_stream.get("width") or 0),
        height=int(v_stream.get("height") or 0),
        fps=round(fps, 3),
        has_audio=a_stream is not None,
        audio_sample_rate=int(a_stream.get("sample_rate") or 0) if a_stream else 0,
        video_codec=str(v_stream.get("codec_name") or ""),
        audio_codec=str(a_stream.get("codec_name") or "") if a_stream else "",
        file_size_bytes=p.stat().st_size,
    )


def extract_audio_pcm(video_path: str | Path, sample_rate: int = 16000) -> np.ndarray:
    """Extract mono float32 PCM waveform directly via FFmpeg pipe."""
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        raise RuntimeError("ffmpeg não encontrado no PATH.")

    proc = subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(video_path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(sample_rate),
            "-f",
            "s16le",
            "pipe:1",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout:
        return np.zeros(0, dtype=np.float32)

    usable_len = (len(proc.stdout) // 2) * 2
    if usable_len == 0:
        return np.zeros(0, dtype=np.float32)

    samples = np.frombuffer(proc.stdout[:usable_len], dtype=np.int16).astype(np.float32)
    return samples / 32768.0


def extract_thumbnail(
    video_path: str | Path,
    timestamp: float,
    out_path: Path,
    width: int = 480,
) -> bool:
    """Extract a fast single JPEG thumbnail using input seeking."""
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        return False

    out_path.parent.mkdir(parents=True, exist_ok=True)
    ts = max(0.0, float(timestamp))

    proc = subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-ss",
            f"{ts:.3f}",
            "-i",
            str(video_path),
            "-frames:v",
            "1",
            "-vf",
            f"scale={width}:-2",
            "-q:v",
            "4",
            str(out_path),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    return proc.returncode == 0 and out_path.exists() and out_path.stat().st_size > 0


def build_contact_sheet(
    image_paths: list[Path],
    out_path: Path,
    cols: int = 2,
    tile_w: int = 320,
    tile_h: int = 180,
) -> bool:
    """Combine up to 4 keyframes into a single compact JPEG grid for local Vision AI."""
    valid = [p for p in image_paths if p.exists()]
    if not valid:
        return False

    n = len(valid)
    cols = min(cols, n)
    rows = (n + cols - 1) // cols

    sheet = Image.new("RGB", (cols * tile_w, rows * tile_h), color=(18, 18, 22))
    for idx, img_path in enumerate(valid):
        try:
            with Image.open(img_path) as im:
                fitted = ImageOps.fit(im.convert("RGB"), (tile_w, tile_h), method=Image.Resampling.LANCZOS)
            r = idx // cols
            c = idx % cols
            sheet.paste(fitted, (c * tile_w, r * tile_h))
        except Exception:
            continue

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, format="JPEG", quality=82, optimize=True)
    return out_path.exists()
