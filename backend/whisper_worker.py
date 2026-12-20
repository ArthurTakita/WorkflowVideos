"""Isolated subprocess worker for faster-whisper transcription.

Running faster-whisper inside a dedicated child process guarantees:
1. Immediate cancellation (terminating the process reclaims 100% of CUDA VRAM via OS).
2. Automatic CUDA stall recovery without freezing or requiring a full app restart.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Any


def _emit(payload: dict[str, Any]) -> None:
    # ensure_ascii=True guarantees pure ASCII JSON (\u00e9) immune to Windows cp1252 stdout encoding
    sys.stdout.write(json.dumps(payload, ensure_ascii=True) + "\n")
    sys.stdout.flush()


def _register_nvidia_dll_dirs() -> None:
    """Register pip-installed nvidia-cublas-cu12 / nvidia-cudnn-cu12 DLL folders on Windows."""
    if sys.platform != "win32":
        return

    candidates: list[Path] = []
    for pkg in ("nvidia.cublas", "nvidia.cudnn", "nvidia.cuda_runtime"):
        try:
            spec = importlib.util.find_spec(pkg)
            if spec and spec.submodule_search_locations:
                for base in spec.submodule_search_locations:
                    for sub in ("bin", "lib", ""):
                        cand = Path(base) / sub if sub else Path(base)
                        if cand.is_dir():
                            candidates.append(cand)
        except Exception:
            pass

    for sp in sys.path:
        if not sp:
            continue
        nv_root = Path(sp) / "nvidia"
        if nv_root.is_dir():
            for bin_dir in nv_root.glob("*/bin"):
                if bin_dir.is_dir():
                    candidates.append(bin_dir)

    seen: set[str] = set()
    path_parts = os.environ.get("PATH", "").split(os.pathsep)
    for d in candidates:
        try:
            ds = str(d.resolve())
        except Exception:
            continue
        if ds in seen:
            continue
        seen.add(ds)
        try:
            os.add_dll_directory(ds)
        except Exception:
            pass
        if ds not in path_parts:
            path_parts.insert(0, ds)

    os.environ["PATH"] = os.pathsep.join(path_parts)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pcm-file", required=True)
    parser.add_argument("--model-size", required=True)
    parser.add_argument("--device", required=True, choices=["cuda", "cpu"])
    parser.add_argument("--compute-type", required=True)
    parser.add_argument("--language", default="auto")
    parser.add_argument("--duration", type=float, default=1.0)
    args = parser.parse_args()

    _register_nvidia_dll_dirs()

    try:
        import numpy as np
        from faster_whisper import WhisperModel
    except Exception as exc:
        _emit({"type": "error", "error": f"Falha ao importar faster-whisper: {exc}"})
        return 1

    try:
        pcm_bytes = Path(args.pcm_file).read_bytes()
        audio_pcm = np.frombuffer(pcm_bytes, dtype=np.float32)
        if audio_pcm.size == 0:
            _emit({"type": "error", "error": "Áudio vazio para transcrição."})
            return 1

        _emit(
            {
                "type": "progress",
                "pct": 0.12,
                "stage": "Carregando Whisper",
                "message": f"Carregando modelo '{args.model_size}' em {args.device} ({args.compute_type})...",
            }
        )

        model = WhisperModel(
            args.model_size,
            device=args.device,
            compute_type=args.compute_type,
        )

        lang_arg = None if args.language in ("", "auto") else args.language
        _emit(
            {
                "type": "inference_start",
                "pct": 0.16,
                "stage": "Transcrevendo áudio",
                "message": f"Rodando em {args.device} ({args.compute_type}) · {'Automático' if not lang_arg else lang_arg}...",
            }
        )

        seg_iter, info = model.transcribe(
            audio_pcm,
            language=lang_arg,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 350, "max_speech_duration_s": 10.0},
            beam_size=5,
            word_timestamps=True,
            condition_on_previous_text=False,
            hallucination_silence_threshold=1.5,
        )

        raw_segments: list[dict[str, Any]] = []
        duration = max(args.duration, audio_pcm.size / 16000.0, 0.1)

        for s in seg_iter:
            text = (s.text or "").strip()
            words_payload: list[dict[str, Any]] = []
            for w in getattr(s, "words", None) or []:
                wt = (getattr(w, "word", "") or "").strip()
                if wt:
                    words_payload.append(
                        {
                            "start": round(max(0.0, float(w.start)), 3),
                            "end": round(max(float(w.start) + 0.05, float(w.end)), 3),
                            "word": wt,
                        }
                    )
            if text or words_payload:
                raw_segments.append(
                    {
                        "start": round(max(0.0, float(s.start)), 3),
                        "end": round(max(float(s.start) + 0.1, float(s.end)), 3),
                        "text": text,
                        "words": words_payload,
                    }
                )
            pct = 0.18 + min(0.78, (float(s.end) / duration) * 0.78)
            _emit(
                {
                    "type": "progress",
                    "pct": round(pct, 3),
                    "stage": "Transcrevendo áudio",
                    "message": f"Transcrito até {int(s.end)}s / {int(duration)}s ({len(raw_segments)} blocos)...",
                }
            )

        det_lang = str(getattr(info, "language", "") or lang_arg or "pt")
        prob = round(float(getattr(info, "language_probability", 0.0) or 0.0), 3)
        _emit(
            {
                "type": "done",
                "detected_language": det_lang,
                "language_probability": prob,
                "device_used": f"{args.device} ({args.compute_type})",
                "raw_segments": raw_segments,
            }
        )
        return 0
    except Exception as exc:
        _emit({"type": "error", "error": str(exc)})
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
