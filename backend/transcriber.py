from __future__ import annotations

import gc
import json
import queue
import re
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional

from .config import BASE_DIR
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

CUDA_INFERENCE_STALL_TIMEOUT_SEC = 45.0
MODEL_LOAD_TIMEOUT_SEC = 180.0

_WHISPER_LOCK = threading.RLock()
_ACTIVE_WORKER_PROC: Optional[subprocess.Popen[str]] = None
_LOADED_INFO: Optional[dict[str, Any]] = None


class TranscriptionCancelledError(RuntimeError):
    """Raised when the user cancels a running transcription job."""


class _CudaStallError(RuntimeError):
    """Raised when a CUDA worker stalls without producing output."""


def is_faster_whisper_installed() -> bool:
    try:
        import faster_whisper  # noqa: F401
        return True
    except ImportError:
        return False


def get_loaded_whisper_info() -> Optional[dict[str, Any]]:
    with _WHISPER_LOCK:
        return dict(_LOADED_INFO) if _LOADED_INFO else None


def _terminate_proc(proc: Optional[subprocess.Popen[str]]) -> None:
    if proc is None:
        return
    try:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=3.0)
    except Exception:
        pass


def unload_whisper_model() -> dict[str, Any]:
    """Terminate any active Whisper worker subprocess and clear status so OS reclaims 100% of VRAM."""
    global _ACTIVE_WORKER_PROC, _LOADED_INFO
    with _WHISPER_LOCK:
        prev = dict(_LOADED_INFO) if _LOADED_INFO else None
        proc = _ACTIVE_WORKER_PROC
        _ACTIVE_WORKER_PROC = None
        _LOADED_INFO = None

    _terminate_proc(proc)
    gc.collect()
    return {"ok": True, "unloaded": prev}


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


def _wrap_two_lines(text: str, max_line_chars: int = 38) -> str:
    """Wrap a cue cleanly into at most 2 balanced lines for legible subtitles."""
    clean = " ".join(text.split())
    if len(clean) <= max_line_chars:
        return clean
    words = clean.split(" ")
    if len(words) < 2:
        return clean
    best_split = len(words) // 2
    best_diff = 10**9
    for i in range(1, len(words)):
        left = " ".join(words[:i])
        right = " ".join(words[i:])
        diff = abs(len(left) - len(right))
        if max(len(left), len(right)) <= max_line_chars + 4 and diff < best_diff:
            best_diff = diff
            best_split = i
    return " ".join(words[:best_split]) + "\n" + " ".join(words[best_split:])


def split_into_readable_subtitles(
    raw_segments: list[dict[str, Any]],
    max_duration: float = 4.0,
    max_chars: int = 68,
    max_words: int = 12,
    pause_gap_sec: float = 0.65,
) -> list[TranscriptSegment]:
    """
    Guarantee every subtitle cue is short, snappy, and readable:
    - Uses word-level timestamps when available to split cleanly at max_duration, max_chars,
      speech pauses, or sentence punctuation.
    - Falls back to proportional word-chunk splitting if a raw segment lacks word timestamps
      so a single giant subtitle can NEVER span the entire video.
    """
    max_dur = max(1.5, float(max_duration))
    max_ch = max(24, int(max_chars))
    result: list[TranscriptSegment] = []

    def _append_cue(start: float, end: float, text: str) -> None:
        clean = " ".join(text.split()).strip()
        if not clean:
            return
        s = round(max(0.0, float(start)), 3)
        e = round(max(s + 0.25, float(end)), 3)
        # Ensure non-overlapping with previous cue
        if result and s < result[-1].end:
            s = result[-1].end
            if e <= s + 0.12:
                e = round(s + 0.25, 3)
        result.append(TranscriptSegment(id=len(result) + 1, start=s, end=e, text=clean))

    for seg in raw_segments:
        words = seg.get("words") or []
        seg_start = float(seg.get("start", 0.0))
        seg_end = float(seg.get("end", seg_start + 0.5))
        seg_text = " ".join(str(seg.get("text", "")).split()).strip()

        if words:
            buf_words: list[str] = []
            cue_start: Optional[float] = None
            prev_end: float = seg_start

            def _flush() -> None:
                nonlocal buf_words, cue_start
                if buf_words and cue_start is not None:
                    _append_cue(cue_start, prev_end, " ".join(buf_words))
                buf_words = []
                cue_start = None

            for w in words:
                wt = str(w.get("word", "")).strip()
                if not wt:
                    continue
                ws = float(w.get("start", prev_end))
                we = max(ws + 0.05, float(w.get("end", ws + 0.2)))

                if cue_start is None:
                    cue_start = ws
                    buf_words = [wt]
                    prev_end = we
                    continue

                gap = ws - prev_end
                candidate_text = " ".join(buf_words + [wt])
                candidate_dur = we - cue_start
                prev_word = buf_words[-1]
                ends_sentence = prev_word.endswith((".", "!", "?"))
                ends_clause = prev_word.endswith((",", ";", ":"))

                should_split = (
                    gap >= pause_gap_sec
                    or candidate_dur > max_dur
                    or len(candidate_text) > max_ch
                    or len(buf_words) >= max_words
                    or (ends_sentence and (prev_end - cue_start >= 1.1 or len(" ".join(buf_words)) >= 22))
                    or (ends_clause and (prev_end - cue_start >= max_dur * 0.65 or len(" ".join(buf_words)) >= max_ch * 0.65))
                )

                if should_split:
                    _flush()
                    cue_start = ws
                    buf_words = [wt]
                    prev_end = we
                else:
                    buf_words.append(wt)
                    prev_end = we

            _flush()
            continue

        # Fallback path without word timestamps: split long text/duration proportionally
        if not seg_text:
            continue

        total_dur = max(0.25, seg_end - seg_start)
        if total_dur <= max_dur and len(seg_text) <= max_ch:
            _append_cue(seg_start, seg_end, seg_text)
            continue

        # Split by sentence punctuation first, then chunk by max_ch and max_dur
        tokens = seg_text.split(" ")
        n_chunks_by_dur = max(1, int((total_dur + max_dur - 0.01) // max_dur))
        n_chunks_by_chars = max(1, int((len(seg_text) + max_ch - 1) // max_ch))
        target_chunks = max(n_chunks_by_dur, n_chunks_by_chars)
        target_chars = max(18, min(max_ch, int(len(seg_text) / target_chunks) + 6))

        chunks: list[str] = []
        cur: list[str] = []
        for tok in tokens:
            cand = " ".join(cur + [tok])
            if cur and (len(cand) > target_chars or len(cur) >= max_words):
                chunks.append(" ".join(cur))
                cur = [tok]
            else:
                cur.append(tok)
                if tok.endswith((".", "!", "?")) and len(" ".join(cur)) >= target_chars * 0.55:
                    chunks.append(" ".join(cur))
                    cur = []
        if cur:
            chunks.append(" ".join(cur))

        total_weight = sum(max(1, len(c)) for c in chunks)
        cursor = seg_start
        for idx, ch_text in enumerate(chunks):
            if idx == len(chunks) - 1:
                ch_end = seg_end
            else:
                ch_dur = total_dur * (max(1, len(ch_text)) / total_weight)
                ch_end = min(seg_end, cursor + ch_dur)
            # Hard-cap absurdly long sparse cues (e.g., 1 word across 20s)
            capped_end = min(ch_end, cursor + max_dur)
            _append_cue(cursor, max(cursor + 0.35, capped_end), ch_text)
            cursor = ch_end

    # Re-index cleanly
    for idx, seg in enumerate(result, start=1):
        seg.id = idx
    return result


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
            f"{_wrap_two_lines(text)}\n"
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
        raw = _wrap_two_lines(seg.text.strip()).replace("\r\n", "\n")
        if not raw:
            continue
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


def _run_whisper_subprocess(
    pcm_path: Path,
    model_size: str,
    device: str,
    compute_type: str,
    language: str,
    duration: float,
    emit: Callable[[float, str, str], None],
    cancel_event: Optional[threading.Event] = None,
) -> dict[str, Any]:
    """Launch backend.whisper_worker in an isolated subprocess with cancel + CUDA stall watchdog."""
    global _ACTIVE_WORKER_PROC, _LOADED_INFO

    cmd = [
        sys.executable,
        "-m",
        "backend.whisper_worker",
        "--pcm-file",
        str(pcm_path),
        "--model-size",
        model_size,
        "--device",
        device,
        "--compute-type",
        compute_type,
        "--language",
        language or "auto",
        "--duration",
        f"{duration:.3f}",
    ]

    import os

    worker_env = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}

    proc = subprocess.Popen(
        cmd,
        cwd=str(BASE_DIR),
        env=worker_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )

    with _WHISPER_LOCK:
        _ACTIVE_WORKER_PROC = proc
        _LOADED_INFO = {
            "model_size": model_size,
            "device": device,
            "compute_type": compute_type,
            "device_label": f"{device} ({compute_type})",
            "pid": proc.pid,
            "loaded_at": utc_now_iso(),
        }

    line_q: queue.Queue[Optional[str]] = queue.Queue()

    def _reader() -> None:
        assert proc.stdout is not None
        try:
            for line in proc.stdout:
                line_q.put(line)
        finally:
            line_q.put(None)

    reader_t = threading.Thread(target=_reader, daemon=True)
    reader_t.start()

    done_payload: Optional[dict[str, Any]] = None
    error_msg: Optional[str] = None
    in_inference = False
    last_activity = time.monotonic()

    try:
        while True:
            if cancel_event and cancel_event.is_set():
                _terminate_proc(proc)
                raise TranscriptionCancelledError("Transcrição cancelada pelo usuário.")

            try:
                line = line_q.get(timeout=0.25)
            except queue.Empty:
                idle_sec = time.monotonic() - last_activity
                if device == "cuda" and in_inference and idle_sec > CUDA_INFERENCE_STALL_TIMEOUT_SEC:
                    _terminate_proc(proc)
                    raise _CudaStallError(
                        f"CUDA sem resposta por {int(idle_sec)}s (possível travamento de driver/cuDNN)."
                    )
                if not in_inference and idle_sec > MODEL_LOAD_TIMEOUT_SEC and proc.poll() is None:
                    _terminate_proc(proc)
                    raise RuntimeError("Tempo esgotado carregando modelo Whisper.")
                if proc.poll() is not None and line_q.empty():
                    break
                continue

            if line is None:
                break

            last_activity = time.monotonic()
            stripped = line.strip()
            if not stripped:
                continue

            try:
                msg = json.loads(stripped)
            except json.JSONDecodeError:
                continue

            mtype = msg.get("type")
            if mtype == "inference_start":
                in_inference = True
                emit(float(msg.get("pct", 0.16)), str(msg.get("stage", "Transcrevendo áudio")), str(msg.get("message", "")))
            elif mtype == "progress":
                emit(float(msg.get("pct", 0.2)), str(msg.get("stage", "Transcrevendo áudio")), str(msg.get("message", "")))
            elif mtype == "done":
                done_payload = msg
            elif mtype == "error":
                error_msg = str(msg.get("error", "Erro desconhecido no Whisper."))

        proc.wait(timeout=5.0)
        if cancel_event and cancel_event.is_set():
            raise TranscriptionCancelledError("Transcrição cancelada pelo usuário.")

        if error_msg:
            raise RuntimeError(error_msg)

        if done_payload is None:
            stderr_tail = ""
            if proc.stderr:
                try:
                    stderr_tail = "\n".join(proc.stderr.read().strip().splitlines()[-8:])
                except Exception:
                    pass
            raise RuntimeError(
                f"Processo Whisper encerrou inesperadamente (código {proc.returncode})."
                + (f"\n{stderr_tail}" if stderr_tail else "")
            )

        return done_payload
    finally:
        _terminate_proc(proc)
        with _WHISPER_LOCK:
            if _ACTIVE_WORKER_PROC is proc:
                _ACTIVE_WORKER_PROC = None
                _LOADED_INFO = None


def _try_free_ollama_vram_before_cuda(emit: Callable[[float, str, str], None]) -> None:
    """Unload any resident Ollama models before running Whisper on CUDA so 8GB GPUs don't deadlock."""
    try:
        from .vram_manager import get_ollama_loaded_models, unload_ollama_model

        ol = get_ollama_loaded_models()
        loaded = ol.get("loaded_models", []) if ol.get("available") else []
        if loaded:
            emit(0.08, "Liberando VRAM", f"Descarregando {len(loaded)} modelo(s) Ollama para evitar travamento na GPU...")
            for m in loaded:
                unload_ollama_model(m["name"])
    except Exception:
        pass


def run_transcription(
    project_id: str,
    req: TranscribeRequest,
    progress_cb: Optional[Callable[[float, str, str], None]] = None,
    cancel_event: Optional[threading.Event] = None,
) -> TranscriptResult:
    """Run local faster-whisper transcription in an isolated cancellable subprocess and split into short cues."""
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

    emit(0.04, "Extraindo áudio", "Decodificando faixa de áudio (16 kHz) via FFmpeg...")
    audio_pcm = extract_audio_pcm(video_path, sample_rate=16000)
    if audio_pcm.size == 0:
        raise ValueError("Não foi possível extrair áudio válido deste vídeo.")

    if cancel_event and cancel_event.is_set():
        raise TranscriptionCancelledError("Transcrição cancelada pelo usuário.")

    duration = max(project.video.duration, audio_pcm.size / 16000.0, 0.1)

    # Write float32 PCM to temp file for isolated worker subprocess
    with tempfile.NamedTemporaryFile(prefix="wf_pcm_", suffix=".f32", delete=False) as tf:
        pcm_path = Path(tf.name)
        tf.write(audio_pcm.tobytes())

    try:
        worker_result: Optional[dict[str, Any]] = None
        device_used = ""

        if req.device in ("auto", "cuda"):
            _try_free_ollama_vram_before_cuda(emit)
            try:
                # int8_float16 uses much less VRAM and avoids FP16 hangs on RTX 30-series
                worker_result = _run_whisper_subprocess(
                    pcm_path=pcm_path,
                    model_size=req.model_size,
                    device="cuda",
                    compute_type="int8_float16",
                    language=req.language,
                    duration=duration,
                    emit=emit,
                    cancel_event=cancel_event,
                )
                device_used = str(worker_result.get("device_used") or "cuda (int8_float16)")
            except TranscriptionCancelledError:
                raise
            except Exception as exc:
                emit(
                    0.14,
                    "Fallback para CPU",
                    f"GPU CUDA indisponível ou travou ({exc}). Alternando automaticamente para CPU (int8)...",
                )
                worker_result = _run_whisper_subprocess(
                    pcm_path=pcm_path,
                    model_size=req.model_size,
                    device="cpu",
                    compute_type="int8",
                    language=req.language,
                    duration=duration,
                    emit=emit,
                    cancel_event=cancel_event,
                )
                device_used = "cpu (int8 · fallback)"
        else:
            worker_result = _run_whisper_subprocess(
                pcm_path=pcm_path,
                model_size=req.model_size,
                device="cpu",
                compute_type="int8",
                language=req.language,
                duration=duration,
                emit=emit,
                cancel_event=cancel_event,
            )
            device_used = str(worker_result.get("device_used") or "cpu (int8)")

        raw_segments = worker_result.get("raw_segments", [])
        segments = split_into_readable_subtitles(
            raw_segments,
            max_duration=req.max_cue_duration_sec,
            max_chars=req.max_cue_chars,
        )

        detected_lang = str(worker_result.get("detected_language") or req.language or "pt")
        lang_prob = round(float(worker_result.get("language_probability") or 0.0), 3)

        result = TranscriptResult(
            project_id=project_id,
            created_at=utc_now_iso(),
            requested_language=req.language or "auto",
            detected_language=detected_lang,
            language_probability=lang_prob,
            model_size=req.model_size,
            device_used=device_used,
            segments=segments,
        )
        save_transcript(project_id, result)
        transcript_srt_path(project_id).write_text(entries_to_srt(segments), encoding="utf-8")

        emit(1.0, "Transcrição concluída", f"{len(segments)} legendas curtas geradas (idioma: {detected_lang}).")
        return result
    finally:
        pcm_path.unlink(missing_ok=True)
