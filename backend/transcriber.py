from __future__ import annotations

import gc
import threading
from pathlib import Path
from typing import Any, Callable, Optional

from .ffmpeg_utils import extract_audio_pcm
from .models import TranscribeRequest, TranscriptResult, TranscriptSegment
from .storage import get_project, save_transcript, transcript_srt_path, utc_now_iso

SUPPORTED_LANGUAGES: list[dict[str, str]] = [
    {"code": "pt", "label": "Português (Padrão)"},
    {"code": "auto", "label": "Automático (Detectar idioma)"},
    {"code": "en", "label": "Inglês"},
    {"code": "es", "label": "Espanhol"},
    {"code": "fr", "label": "Francês"},
    {"code": "de", "label": "Alemão"},
    {"code": "it", "label": "Italiano"},
    {"code": "ja", "label": "Japonês"},
]

WHISPER_MODELS: list[dict[str, str]] = [
    {"id": "tiny", "label": "Tiny (~75 MB · Ultrarrápido)"},
    {"id": "base", "label": "Base (~145 MB · Muito rápido)"},
    {"id": "small", "label": "Small (~480 MB · Recomendado para Português)"},
    {"id": "medium", "label": "Medium (~1.5 GB · Alta precisão na RTX 3060 Ti)"},
    {"id": "large-v3-turbo", "label": "Large v3 Turbo (~1.6 GB · Máxima precisão)"},
]

_WHISPER_LOCK = threading.RLock()
_LOADED_MODEL: Any = None
_LOADED_INFO: Optional[dict[str, Any]] = None


def is_faster_whisper_installed() -> bool:
    try:
        import faster_whisper  # noqa: F401
        return True
    except ImportError:
        return False


def get_loaded_whisper_info() -> Optional[dict[str, Any]]:
    with _WHISPER_LOCK:
        return dict(_LOADED_INFO) if _LOADED_INFO else None


def unload_whisper_model() -> dict[str, Any]:
    """Unload any cached faster-whisper model from RAM/VRAM immediately."""
    global _LOADED_MODEL, _LOADED_INFO
    with _WHISPER_LOCK:
        prev = dict(_LOADED_INFO) if _LOADED_INFO else None
        _LOADED_MODEL = None
        _LOADED_INFO = None

    gc.collect()
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass

    return {"ok": True, "unloaded": prev}


def _load_whisper_model(model_size: str, requested_device: str) -> tuple[Any, str]:
    """Load (or reuse cached) WhisperModel with automatic CUDA -> CPU int8 fallback."""
    global _LOADED_MODEL, _LOADED_INFO
    from faster_whisper import WhisperModel

    with _WHISPER_LOCK:
        if (
            _LOADED_MODEL is not None
            and _LOADED_INFO is not None
            and _LOADED_INFO.get("model_size") == model_size
            and (
                requested_device == "auto"
                or _LOADED_INFO.get("device") == requested_device
            )
        ):
            return _LOADED_MODEL, str(_LOADED_INFO["device_label"])

        # Release previous model before loading a new one to avoid VRAM spikes on 8GB GPUs
        _LOADED_MODEL = None
        _LOADED_INFO = None
        gc.collect()

        # Try CUDA first when requested or auto
        if requested_device in ("auto", "cuda"):
            try:
                model = WhisperModel(model_size, device="cuda", compute_type="float16")
                _LOADED_MODEL = model
                _LOADED_INFO = {
                    "model_size": model_size,
                    "device": "cuda",
                    "compute_type": "float16",
                    "device_label": "cuda (float16)",
                    "loaded_at": utc_now_iso(),
                }
                return model, "cuda (float16)"
            except Exception:
                if requested_device == "cuda":
                    # Still fall back cleanly so Windows users without cuDNN DLLs don't crash
                    pass

        model = WhisperModel(model_size, device="cpu", compute_type="int8")
        label = "cpu (int8)" if requested_device == "cpu" else "cpu (int8 · fallback)"
        _LOADED_MODEL = model
        _LOADED_INFO = {
            "model_size": model_size,
            "device": "cpu",
            "compute_type": "int8",
            "device_label": label,
            "loaded_at": utc_now_iso(),
        }
        return model, label


def format_srt_timestamp(seconds: float) -> str:
    ms_total = max(0, int(round(seconds * 1000)))
    ms = ms_total % 1000
    s_total = ms_total // 1000
    sec = s_total % 60
    m_total = s_total // 60
    mins = m_total % 60
    hrs = m_total // 60
    return f"{hrs:02d}:{mins:02d}:{sec:02d},{ms:03d}"


def format_ass_timestamp(seconds: float) -> str:
    cs_total = max(0, int(round(seconds * 100)))
    cs = cs_total % 100
    s_total = cs_total // 100
    sec = s_total % 60
    m_total = s_total // 60
    mins = m_total % 60
    hrs = m_total // 60
    return f"{hrs:d}:{mins:02d}:{sec:02d}.{cs:02d}"


def entries_to_srt(segments: list[TranscriptSegment]) -> str:
    blocks: list[str] = []
    idx = 1
    for seg in segments:
        text = seg.text.strip()
        if not text:
            continue
        blocks.append(
            f"{idx}\n"
            f"{format_srt_timestamp(seg.start)} --> {format_srt_timestamp(seg.end)}\n"
            f"{text}\n"
        )
        idx += 1
    return "\n".join(blocks).strip() + ("\n" if blocks else "")


def entries_to_ass(segments: list[TranscriptSegment], font_size: int = 44) -> str:
    """
    Generate a clean UTF-8 ASS subtitle file normalized to 1280x720 PlayRes so
    burned-in subtitles have consistent legible sizing across 360p, 1080p, and 4K videos.
    """
    fs = max(22, min(80, int(font_size)))
    header = (
        "[Script Info]\n"
        "ScriptType: v4.00+\n"
        "PlayResX: 1280\n"
        "PlayResY: 720\n"
        "WrapStyle: 0\n"
        "ScaledBorderAndShadow: yes\n\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding\n"
        f"Style: Default,Arial,{fs},&H00FFFFFF,&H000000FF,&H00121212,&H78000000,"
        "1,0,0,0,100,100,0,0,1,2.6,1.2,2,48,48,38,1\n\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )
    lines = [header]
    for seg in segments:
        raw = seg.text.strip().replace("\r\n", "\n")
        if not raw:
            continue
        # Escape ASS control characters and convert line breaks
        clean = raw.replace("{", "(").replace("}", ")").replace("\n", "\\N")
        lines.append(
            f"Dialogue: 0,{format_ass_timestamp(seg.start)},{format_ass_timestamp(seg.end)},Default,,0,0,0,,{clean}\n"
        )
    return "".join(lines)


def slice_transcript_for_interval(
    segments: list[TranscriptSegment],
    clip_start: float,
    clip_end: float,
    target_offset: float = 0.0,
) -> list[TranscriptSegment]:
    """Extract and shift transcript cues overlapping [clip_start, clip_end] into a new timeline offset."""
    sliced: list[TranscriptSegment] = []
    for seg in segments:
        if seg.end <= clip_start or seg.start >= clip_end:
            continue
        new_start = max(seg.start, clip_start) - clip_start + target_offset
        new_end = min(seg.end, clip_end) - clip_start + target_offset
        if new_end - new_start < 0.12:
            continue
        text = seg.text.strip()
        if not text:
            continue
        sliced.append(
            TranscriptSegment(
                id=len(sliced) + 1,
                start=round(max(0.0, new_start), 3),
                end=round(max(0.12, new_end), 3),
                text=text,
            )
        )
    return sliced


def run_transcription(
    project_id: str,
    req: TranscribeRequest,
    progress_cb: Optional[Callable[[float, str, str], None]] = None,
) -> TranscriptResult:
    """Run local faster-whisper transcription on the project's video and save transcript.json + .srt."""
    def emit(pct: float, stage: str, msg: str) -> None:
        if progress_cb:
            progress_cb(round(min(max(pct, 0.0), 1.0), 3), stage, msg)

    if not is_faster_whisper_installed():
        raise RuntimeError(
            "faster-whisper não está instalado. Execute setup_windows.bat ou 'pip install faster-whisper'."
        )

    project = get_project(project_id)
    if not project:
        raise ValueError(f"Projeto não encontrado: {project_id}")

    if not project.video.has_audio:
        raise ValueError("Este vídeo não possui faixa de áudio para transcrever.")

    video_path = Path(project.video.path)
    if not video_path.exists():
        raise FileNotFoundError(f"Vídeo original não encontrado: {video_path}")

    emit(0.05, "Extraindo áudio", "Decodificando faixa de áudio (16 kHz) via FFmpeg...")
    audio_pcm = extract_audio_pcm(video_path, sample_rate=16000)
    if audio_pcm.size == 0:
        raise ValueError("Não foi possível extrair áudio válido deste vídeo.")

    emit(0.10, "Carregando Whisper", f"Preparando modelo local '{req.model_size}' (pode baixar na 1ª vez)...")
    model, device_used = _load_whisper_model(req.model_size, req.device)

    lang_arg = None if req.language in ("", "auto") else req.language
    duration = max(project.video.duration, audio_pcm.size / 16000.0, 0.1)

    emit(0.15, "Transcrevendo áudio", f"Rodando em {device_used} ({'Automático' if not lang_arg else lang_arg})...")

    def _execute_transcribe(mdl: Any) -> tuple[list[TranscriptSegment], str, float]:
        # Pass pre-decoded float32 numpy array so faster-whisper skips PyAV (av.open metadata_errors bug on PyAV 16+)
        seg_iter, info = mdl.transcribe(
            audio_pcm,
            language=lang_arg,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 400},
            beam_size=5,
        )
        items: list[TranscriptSegment] = []
        for idx, s in enumerate(seg_iter, start=1):
            text = (s.text or "").strip()
            if text:
                items.append(
                    TranscriptSegment(
                        id=idx,
                        start=round(max(0.0, float(s.start)), 3),
                        end=round(max(float(s.start) + 0.1, float(s.end)), 3),
                        text=text,
                    )
                )
            pct = 0.15 + min(0.80, (float(s.end) / duration) * 0.80)
            emit(pct, "Transcrevendo áudio", f"Transcrito até {int(s.end)}s / {int(duration)}s ({len(items)} falas)")
        det_lang = str(getattr(info, "language", "") or lang_arg or "pt")
        prob = round(float(getattr(info, "language_probability", 0.0) or 0.0), 3)
        return items, det_lang, prob

    try:
        items, detected_lang, lang_prob = _execute_transcribe(model)
    except Exception as exc:
        # Runtime CUDA DLL error on Windows 10 (e.g. missing cublas64_12/cudnn) -> retry safely on CPU int8
        if "cuda" in device_used.lower():
            emit(0.14, "Fallback para CPU", f"CUDA indisponível ({exc}). Continuando em CPU int8...")
            unload_whisper_model()
            model, device_used = _load_whisper_model(req.model_size, "cpu")
            device_used = "cpu (int8 · fallback)"
            items, detected_lang, lang_prob = _execute_transcribe(model)
        else:
            raise

    result = TranscriptResult(
        project_id=project_id,
        created_at=utc_now_iso(),
        requested_language=req.language or "auto",
        detected_language=detected_lang,
        language_probability=lang_prob,
        model_size=req.model_size,
        device_used=device_used,
        segments=items,
    )
    save_transcript(project_id, result)
    transcript_srt_path(project_id).write_text(entries_to_srt(items), encoding="utf-8")

    if req.unload_after:
        unload_whisper_model()

    emit(1.0, "Transcrição concluída", f"{len(items)} falas transcritas (idioma: {detected_lang}).")
    return result
