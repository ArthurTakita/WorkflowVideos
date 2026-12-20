from __future__ import annotations

import mimetypes
import os
import platform
import shutil
import string
import subprocess
import threading
import uuid
from pathlib import Path
from typing import Any, Callable, Optional

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from .config import (
    AUDIO_EXTENSIONS,
    FRONTEND_DIR,
    MUSIC_DIR,
    UPLOADS_DIR,
    VIDEO_EXTENSIONS,
    WORKSPACE_DIR,
    ensure_workspace_dirs,
)
from .ffmpeg_utils import check_nvenc_available, find_ffmpeg, find_ffprobe, probe_video
from .flow1_pipeline import run_flow1
from .flow2_exporter import run_flow2
from .models import (
    Flow1Config,
    Flow2Request,
    JobKind,
    JobStatus,
    MusicDownloadRequest,
    MusicLocalAddRequest,
    ProjectCreateLocalRequest,
    SegmentUpdatePayload,
    SelectionPayload,
    SoundtrackApplyRequest,
    TranscribeRequest,
    TranscriptUpdatePayload,
)
from .music_library import (
    EXTERNAL_REPOSITORIES,
    delete_local_track,
    download_track_from_url,
    get_curated_suggestions,
    get_local_track,
    list_local_tracks,
    register_local_audio_file,
    save_uploaded_audio,
    search_incompetech,
    search_internet_archive,
)
from .ollama_classifier import get_ollama_status
from .presets import list_presets_payload
from .soundtrack_mixer import apply_soundtrack
from .storage import (
    create_project,
    delete_project,
    exports_dir,
    get_project,
    list_projects,
    load_analysis,
    load_selection,
    load_transcript,
    save_analysis,
    save_selection,
    save_transcript,
    thumbs_dir,
    transcript_srt_path,
    utc_now_iso,
)
from .transcriber import (
    SUPPORTED_LANGUAGES,
    WHISPER_MODELS,
    TranscriptionCancelledError,
    entries_to_srt,
    is_faster_whisper_installed,
    run_transcription,
    unload_whisper_model,
)
from .vram_manager import (
    get_ai_memory_status,
    unload_all_models,
    unload_ollama_model,
)

ensure_workspace_dirs()

app = FastAPI(
    title="WorkflowVideos — CutFlow Studio",
    version="0.1.0",
    description="Workflow local com IA em 2 fluxos para curadoria de trechos (A/B/C) e montagem de videoclipes.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_JOBS_LOCK = threading.RLock()
_JOBS: dict[str, JobStatus] = {}
_JOB_CANCEL_EVENTS: dict[str, threading.Event] = {}


def _create_job(project_id: str, kind: JobKind) -> tuple[JobStatus, threading.Event]:
    now = utc_now_iso()
    job = JobStatus(
        job_id=uuid.uuid4().hex[:12],
        project_id=project_id,
        kind=kind,
        status="queued",
        progress=0.0,
        stage="Na fila",
        message="Iniciando tarefa...",
        created_at=now,
        updated_at=now,
    )
    cancel_ev = threading.Event()
    with _JOBS_LOCK:
        _JOBS[job.job_id] = job
        _JOB_CANCEL_EVENTS[job.job_id] = cancel_ev
    return job, cancel_ev


def _update_job(job_id: str, **fields: Any) -> None:
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
        if not job:
            return
        for k, v in fields.items():
            setattr(job, k, v)
        job.updated_at = utc_now_iso()


def _launch_background_job(
    project_id: str,
    kind: JobKind,
    target_fn: Callable[[Callable[[float, str, str], None], threading.Event], dict[str, Any]],
) -> JobStatus:
    job, cancel_ev = _create_job(project_id, kind)

    def _runner() -> None:
        _update_job(job.job_id, status="running", progress=0.02, stage="Iniciando")
        try:
            def _progress(pct: float, stage: str, msg: str) -> None:
                _update_job(job.job_id, progress=pct, stage=stage, message=msg)

            res = target_fn(_progress, cancel_ev)
            if cancel_ev.is_set():
                _update_job(
                    job.job_id,
                    status="cancelled",
                    stage="Cancelado",
                    message="Tarefa cancelada pelo usuário.",
                )
            else:
                _update_job(
                    job.job_id,
                    status="completed",
                    progress=1.0,
                    stage="Concluído",
                    result=res,
                )
        except TranscriptionCancelledError as exc:
            _update_job(
                job.job_id,
                status="cancelled",
                stage="Cancelado",
                message=str(exc),
            )
        except Exception as exc:
            _update_job(
                job.job_id,
                status="failed",
                stage="Erro",
                message=str(exc),
                error=str(exc),
            )

    t = threading.Thread(target=_runner, daemon=True)
    t.start()
    return job


# ---------------------------------------------------------------------------
# System & Local Filesystem Endpoints
# ---------------------------------------------------------------------------


@app.get("/api/system/status")
def system_status() -> dict[str, Any]:
    ffmpeg_path = find_ffmpeg()
    ffprobe_path = find_ffprobe()
    nvenc = check_nvenc_available() if ffmpeg_path else False
    ollama = get_ollama_status()
    ai_memory = get_ai_memory_status()
    return {
        "os": platform.system(),
        "os_release": platform.release(),
        "workspace_dir": str(WORKSPACE_DIR),
        "ffmpeg_available": bool(ffmpeg_path and ffprobe_path),
        "ffmpeg_path": ffmpeg_path,
        "nvenc_available": nvenc,
        "whisper_available": is_faster_whisper_installed(),
        "languages": SUPPORTED_LANGUAGES,
        "whisper_models": WHISPER_MODELS,
        "ollama": ollama,
        "ai_memory": ai_memory,
        "presets": list_presets_payload(),
    }


@app.get("/api/system/ai-memory")
def api_get_ai_memory() -> dict[str, Any]:
    return get_ai_memory_status()


@app.post("/api/system/ai-memory/unload")
def api_unload_ai_memory(payload: dict[str, Any]) -> dict[str, Any]:
    target = str(payload.get("target", "all")).strip().lower()
    if target == "all":
        return unload_all_models()
    if target == "whisper":
        res = unload_whisper_model()
        return {"ok": True, "unloaded": res.get("unloaded"), "status": get_ai_memory_status()}
    if target == "ollama":
        model = str(payload.get("model", "")).strip()
        if not model:
            raise HTTPException(status_code=400, detail="Informe o nome do modelo Ollama para descarregar.")
        res = unload_ollama_model(model)
        if not res.get("ok"):
            raise HTTPException(status_code=502, detail=res.get("error") or "Falha ao descarregar modelo Ollama.")
        return {"ok": True, "model": model, "status": get_ai_memory_status()}
    raise HTTPException(status_code=400, detail=f"Alvo inválido para descarga: {target}")


@app.get("/api/fs/browse")
def browse_filesystem(path: str = "", kind: str = "video") -> dict[str, Any]:
    """
    Safe local file browser for selecting videos or audio tracks directly on disk without duplicating.
    Supports Windows drive letters and standard user directories.
    """
    is_win = platform.system().lower() == "windows"
    is_audio = kind.strip().lower() == "audio"
    allowed_exts = AUDIO_EXTENSIONS if is_audio else VIDEO_EXTENSIONS
    home = Path.home()

    quick_paths: list[dict[str, str]] = []
    candidates = [
        ("Pasta do Usuário", home),
        ("Músicas", home / "Music") if is_audio else ("Vídeos", home / "Videos"),
        ("Downloads", home / "Downloads"),
        ("Área de Trabalho", home / "Desktop"),
        ("Biblioteca de Músicas", MUSIC_DIR) if is_audio else ("Workspace", WORKSPACE_DIR),
    ]
    for label, candidate in candidates:
        if candidate.exists() and candidate.is_dir():
            quick_paths.append({"label": label, "path": str(candidate)})

    if is_win:
        for letter in string.ascii_uppercase:
            drive = Path(f"{letter}:\\")
            if drive.exists():
                quick_paths.append({"label": f"Disco ({letter}:)", "path": str(drive)})

    if not path.strip():
        preferred = (home / "Music") if is_audio else (home / "Videos")
        target = preferred if preferred.exists() else home
    else:
        target = Path(path).expanduser()

    if not target.exists() or not target.is_dir():
        raise HTTPException(status_code=404, detail=f"Pasta não encontrada: {target}")

    parent = str(target.parent) if target.parent != target else ""
    dirs: list[dict[str, Any]] = []
    files: list[dict[str, Any]] = []

    try:
        entries = list(target.iterdir())
    except PermissionError:
        raise HTTPException(status_code=403, detail=f"Sem permissão para ler a pasta: {target}")

    for entry in entries:
        try:
            if entry.name.startswith("."):
                continue
            if entry.is_dir():
                dirs.append({"name": entry.name, "path": str(entry)})
            elif entry.is_file() and entry.suffix.lower() in allowed_exts:
                files.append(
                    {
                        "name": entry.name,
                        "path": str(entry),
                        "size_bytes": entry.stat().st_size,
                    }
                )
        except OSError:
            continue

    dirs.sort(key=lambda d: d["name"].lower())
    files.sort(key=lambda f: f["name"].lower())

    return {
        "kind": "audio" if is_audio else "video",
        "current_path": str(target.resolve()),
        "parent_path": parent,
        "quick_paths": quick_paths,
        "directories": dirs[:200],
        "videos": files[:200],
        "files": files[:200],
    }


@app.post("/api/system/open-folder")
def open_local_folder(payload: dict[str, str]) -> dict[str, Any]:
    folder = Path(payload.get("path", ""))
    if not folder.exists():
        raise HTTPException(status_code=404, detail="Pasta não encontrada.")
    target = folder if folder.is_dir() else folder.parent
    try:
        if platform.system().lower() == "windows":
            os.startfile(str(target))  # type: ignore[attr-defined]
        elif platform.system().lower() == "darwin":
            subprocess.Popen(["open", str(target)])
        else:
            subprocess.Popen(["xdg-open", str(target)])
        return {"ok": True, "path": str(target)}
    except Exception as exc:
        return {"ok": False, "path": str(target), "error": str(exc)}


# ---------------------------------------------------------------------------
# Projects Endpoints
# ---------------------------------------------------------------------------


@app.get("/api/projects")
def api_list_projects() -> list[dict[str, Any]]:
    return [p.model_dump() for p in list_projects()]


@app.post("/api/projects/local")
def api_create_local_project(req: ProjectCreateLocalRequest) -> dict[str, Any]:
    raw_path = req.video_path.strip().strip('"').strip("'")
    if not raw_path:
        raise HTTPException(status_code=400, detail="Informe o caminho do arquivo de vídeo.")
    try:
        meta = probe_video(raw_path)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    rec = create_project(meta, name=req.name)
    return rec.model_dump()


@app.post("/api/projects/upload")
async def api_upload_project(
    file: UploadFile = File(...),
    name: Optional[str] = Form(default=None),
) -> dict[str, Any]:
    ensure_workspace_dirs()
    orig_name = file.filename or "video.mp4"
    ext = Path(orig_name).suffix.lower() or ".mp4"
    if ext not in VIDEO_EXTENSIONS:
        raise HTTPException(status_code=400, detail=f"Extensão de vídeo não suportada: {ext}")

    safe_stem = "".join(c if c.isalnum() or c in "-_" else "_" for c in Path(orig_name).stem)[:48] or "video"
    dest = UPLOADS_DIR / f"{safe_stem}_{uuid.uuid4().hex[:6]}{ext}"

    with dest.open("wb") as out:
        while True:
            chunk = await file.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)

    try:
        meta = probe_video(dest)
    except Exception as exc:
        dest.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=str(exc))

    rec = create_project(meta, name=name or Path(orig_name).stem)
    return rec.model_dump()


@app.get("/api/projects/{project_id}")
def api_get_project(project_id: str) -> dict[str, Any]:
    rec = get_project(project_id)
    if not rec:
        raise HTTPException(status_code=404, detail="Projeto não encontrado.")
    analysis = load_analysis(project_id)
    selection = load_selection(project_id)
    transcript = load_transcript(project_id)
    return {
        "project": rec.model_dump(),
        "analysis": analysis.model_dump() if analysis else None,
        "selection": selection.model_dump(),
        "transcript": transcript.model_dump() if transcript else None,
    }


@app.delete("/api/projects/{project_id}")
def api_delete_project(project_id: str) -> dict[str, Any]:
    if not delete_project(project_id):
        raise HTTPException(status_code=404, detail="Projeto não encontrado.")
    return {"ok": True}


# ---------------------------------------------------------------------------
# Media Streaming & Artifacts
# ---------------------------------------------------------------------------


@app.get("/api/projects/{project_id}/video")
def stream_project_video(project_id: str, request: Request):
    """Stream local video with HTTP Range support for instant browser scrubbing."""
    rec = get_project(project_id)
    if not rec:
        raise HTTPException(status_code=404, detail="Projeto não encontrado.")

    video_path = Path(rec.video.path)
    if not video_path.exists():
        raise HTTPException(status_code=404, detail="Vídeo original não encontrado no disco.")

    file_size = video_path.stat().st_size
    content_type = mimetypes.guess_type(str(video_path))[0] or "video/mp4"
    range_header = request.headers.get("range")

    if not range_header:
        return FileResponse(str(video_path), media_type=content_type)

    # Parse "bytes=start-end"
    try:
        unit, rng = range_header.strip().split("=", 1)
        if unit != "bytes":
            raise ValueError("Unsupported range unit")
        start_s, end_s = rng.split("-", 1)
        start = int(start_s) if start_s else 0
        end = int(end_s) if end_s else min(start + 2 * 1024 * 1024 - 1, file_size - 1)
        end = min(end, file_size - 1)
        if start > end or start >= file_size:
            raise ValueError("Invalid byte range")
    except Exception:
        return JSONResponse(status_code=416, content={"detail": "Range inválido"})

    chunk_len = end - start + 1

    def _iter_range():
        with video_path.open("rb") as fh:
            fh.seek(start)
            remaining = chunk_len
            while remaining > 0:
                data = fh.read(min(65536, remaining))
                if not data:
                    break
                remaining -= len(data)
                yield data

    headers = {
        "Content-Range": f"bytes {start}-{end}/{file_size}",
        "Accept-Ranges": "bytes",
        "Content-Length": str(chunk_len),
    }
    return StreamingResponse(_iter_range(), status_code=206, media_type=content_type, headers=headers)


@app.get("/api/projects/{project_id}/thumbs/{filename}")
def get_thumbnail(project_id: str, filename: str):
    safe_name = Path(filename).name
    target = thumbs_dir(project_id) / safe_name
    if not target.exists():
        raise HTTPException(status_code=404, detail="Thumbnail não encontrada.")
    return FileResponse(str(target), media_type="image/jpeg")


@app.get("/api/projects/{project_id}/exports/{export_id}/{filename}")
def get_export_artifact(project_id: str, export_id: str, filename: str):
    safe_exp = Path(export_id).name
    safe_name = Path(filename).name
    target = exports_dir(project_id) / safe_exp / safe_name
    if not target.exists():
        raise HTTPException(status_code=404, detail="Arquivo exportado não encontrado.")
    media_type = mimetypes.guess_type(str(target))[0] or "application/octet-stream"
    return FileResponse(str(target), media_type=media_type, filename=safe_name)


# ---------------------------------------------------------------------------
# Flow 1, Curation & Flow 2 Endpoints
# ---------------------------------------------------------------------------


@app.post("/api/projects/{project_id}/flow1")
def api_start_flow1(project_id: str, config: Flow1Config) -> dict[str, Any]:
    if not get_project(project_id):
        raise HTTPException(status_code=404, detail="Projeto não encontrado.")

    def _work(cb: Callable[[float, str, str], None], _cancel: threading.Event) -> dict[str, Any]:
        res = run_flow1(project_id=project_id, config=config, progress_cb=cb)
        return {
            "detected_style": res.detected_style,
            "counts": res.counts,
            "segment_count": len(res.segments),
            "used_cached_signals": res.used_cached_signals,
        }

    job = _launch_background_job(project_id, "flow1", _work)
    return job.model_dump()


@app.patch("/api/projects/{project_id}/segments/{segment_id}")
def api_update_segment(
    project_id: str,
    segment_id: str,
    payload: SegmentUpdatePayload,
) -> dict[str, Any]:
    analysis = load_analysis(project_id)
    if not analysis:
        raise HTTPException(status_code=404, detail="Análise do Fluxo 1 ainda não foi executada.")

    target = next((s for s in analysis.segments if s.id == segment_id), None)
    if not target:
        raise HTTPException(status_code=404, detail="Trecho não encontrado.")

    if payload.grade is not None:
        target.grade = payload.grade
        target.user_modified = True
    if payload.start is not None:
        target.start = round(max(0.0, payload.start), 3)
        target.user_modified = True
    if payload.end is not None:
        target.end = round(max(target.start + 0.3, payload.end), 3)
        target.user_modified = True
    if payload.reason is not None:
        target.reason = payload.reason.strip()
        target.user_modified = True

    target.duration = round(max(0.3, target.end - target.start), 3)
    analysis.counts = {
        "A": sum(1 for s in analysis.segments if s.grade == "A"),
        "B": sum(1 for s in analysis.segments if s.grade == "B"),
        "C": sum(1 for s in analysis.segments if s.grade == "C"),
    }
    save_analysis(project_id, analysis)

    # Keep selection synchronized if this segment is currently selected
    sel = load_selection(project_id)
    changed = False
    for it in sel.items:
        if it.segment_id == segment_id:
            it.start = target.start
            it.end = target.end
            it.grade = target.grade
            changed = True
    if changed:
        save_selection(project_id, sel)

    return {"segment": target.model_dump(), "counts": analysis.counts}


@app.put("/api/projects/{project_id}/selection")
def api_save_selection(project_id: str, payload: SelectionPayload) -> dict[str, Any]:
    if not get_project(project_id):
        raise HTTPException(status_code=404, detail="Projeto não encontrado.")
    saved = save_selection(project_id, payload)
    return saved.model_dump()


# ---------------------------------------------------------------------------
# Transcription & Subtitles Endpoints
# ---------------------------------------------------------------------------


@app.get("/api/projects/{project_id}/transcript")
def api_get_transcript(project_id: str) -> dict[str, Any]:
    if not get_project(project_id):
        raise HTTPException(status_code=404, detail="Projeto não encontrado.")
    tr = load_transcript(project_id)
    return {"transcript": tr.model_dump() if tr else None}


@app.post("/api/projects/{project_id}/transcribe")
def api_start_transcription(project_id: str, req: TranscribeRequest) -> dict[str, Any]:
    rec = get_project(project_id)
    if not rec:
        raise HTTPException(status_code=404, detail="Projeto não encontrado.")
    if not rec.video.has_audio:
        raise HTTPException(status_code=400, detail="Este vídeo não possui faixa de áudio para transcrever.")

    def _work(cb: Callable[[float, str, str], None], cancel_ev: threading.Event) -> dict[str, Any]:
        res = run_transcription(project_id=project_id, req=req, progress_cb=cb, cancel_event=cancel_ev)
        return {
            "detected_language": res.detected_language,
            "segment_count": len(res.segments),
            "device_used": res.device_used,
            "model_size": res.model_size,
        }

    job = _launch_background_job(project_id, "transcribe", _work)
    return job.model_dump()


@app.put("/api/projects/{project_id}/transcript")
def api_update_transcript(project_id: str, payload: TranscriptUpdatePayload) -> dict[str, Any]:
    tr = load_transcript(project_id)
    if not tr:
        raise HTTPException(status_code=404, detail="Transcrição ainda não foi gerada para este projeto.")

    cleaned = []
    for idx, seg in enumerate(payload.segments, start=1):
        text = seg.text.strip()
        if not text:
            continue
        start = round(max(0.0, seg.start), 3)
        end = round(max(start + 0.12, seg.end), 3)
        cleaned.append(seg.model_copy(update={"id": idx, "start": start, "end": end, "text": text}))

    tr.segments = cleaned
    save_transcript(project_id, tr)
    transcript_srt_path(project_id).write_text(entries_to_srt(cleaned), encoding="utf-8")
    return {"transcript": tr.model_dump()}


@app.get("/api/projects/{project_id}/transcript.srt")
def api_download_transcript_srt(project_id: str):
    rec = get_project(project_id)
    if not rec:
        raise HTTPException(status_code=404, detail="Projeto não encontrado.")
    srt_path = transcript_srt_path(project_id)
    if not srt_path.exists():
        tr = load_transcript(project_id)
        if not tr:
            raise HTTPException(status_code=404, detail="Transcrição não encontrada.")
        srt_path.write_text(entries_to_srt(tr.segments), encoding="utf-8")
    safe_stem = "".join(c if c.isalnum() or c in "-_" else "_" for c in rec.name)[:48] or "legenda"
    return FileResponse(str(srt_path), media_type="application/x-subrip", filename=f"{safe_stem}.srt")


@app.post("/api/projects/{project_id}/flow2")
def api_start_flow2(project_id: str, req: Flow2Request) -> dict[str, Any]:
    if not get_project(project_id):
        raise HTTPException(status_code=404, detail="Projeto não encontrado.")

    items = req.items if req.items is not None else load_selection(project_id).items
    if req.mode != "full_video" and not items:
        raise HTTPException(
            status_code=400,
            detail="Nenhum trecho selecionado. Marque ao menos um trecho antes de rodar o Fluxo 2.",
        )

    def _work(cb: Callable[[float, str, str], None], _cancel: threading.Event) -> dict[str, Any]:
        rec = run_flow2(project_id=project_id, req=req, progress_cb=cb)
        return rec.model_dump()

    job = _launch_background_job(project_id, "flow2", _work)
    return job.model_dump()


# ---------------------------------------------------------------------------
# Stage 5 — Music Library, Online Royalty-Free Repositories & Soundtrack Mix
# ---------------------------------------------------------------------------


@app.get("/api/music/catalog")
def api_music_catalog(style: str = "all") -> dict[str, Any]:
    return {
        "curated": get_curated_suggestions(style=style),
        "local": list_local_tracks(),
        "repositories": EXTERNAL_REPOSITORIES,
    }


@app.get("/api/music/search")
def api_music_search(source: str = "incompetech", q: str = "", style: str = "") -> dict[str, Any]:
    src = source.strip().lower()
    try:
        if src == "archive":
            items = search_internet_archive(query=q, style=style)
        else:
            items = search_incompetech(query=q, style=style)
        return {"source": src, "items": items}
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Não foi possível consultar o repositório online ({src}): {exc}",
        )


@app.post("/api/music/download")
def api_music_download(req: MusicDownloadRequest) -> dict[str, Any]:
    try:
        item = download_track_from_url(
            url=req.url,
            title=req.title,
            artist=req.artist,
            license_str=req.license,
            source=req.source,
            attribution=req.attribution,
        )
        return {"track": item}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Falha ao baixar áudio da URL: {exc}")


@app.post("/api/music/local")
def api_music_add_local(req: MusicLocalAddRequest) -> dict[str, Any]:
    try:
        item = register_local_audio_file(req.audio_path, title=req.title)
        return {"track": item}
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/music/upload")
async def api_music_upload(
    file: UploadFile = File(...),
    title: str = Form(default=""),
) -> dict[str, Any]:
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Arquivo de áudio vazio.")
    if len(content) > 60 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="Arquivo de áudio excede o limite de 60 MB.")
    try:
        item = save_uploaded_audio(file.filename or "trilha.mp3", content, title=title)
        return {"track": item}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/music/file/{track_id}")
def api_music_stream(track_id: str):
    track = get_local_track(track_id)
    if not track:
        raise HTTPException(status_code=404, detail="Música não encontrada.")
    target = Path(track["path"])
    if not target.exists():
        raise HTTPException(status_code=404, detail="Arquivo de áudio não encontrado no disco.")
    media_type = mimetypes.guess_type(str(target))[0] or "audio/mpeg"
    return FileResponse(str(target), media_type=media_type)


@app.delete("/api/music/{track_id}")
def api_music_delete(track_id: str) -> dict[str, Any]:
    if not delete_local_track(track_id):
        raise HTTPException(status_code=404, detail="Música não encontrada.")
    return {"ok": True}


@app.post("/api/projects/{project_id}/soundtrack")
def api_apply_soundtrack(project_id: str, req: SoundtrackApplyRequest) -> dict[str, Any]:
    if not get_project(project_id):
        raise HTTPException(status_code=404, detail="Projeto não encontrado.")

    def _work(cb: Callable[[float, str, str], None], _cancel: threading.Event) -> dict[str, Any]:
        rec = apply_soundtrack(project_id=project_id, req=req, progress_cb=cb)
        return rec.model_dump()

    job = _launch_background_job(project_id, "soundtrack", _work)
    return job.model_dump()


@app.get("/api/jobs/{job_id}")
def api_get_job(job_id: str) -> dict[str, Any]:
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Tarefa não encontrada.")
    return job.model_dump()


@app.post("/api/jobs/{job_id}/cancel")
def api_cancel_job(job_id: str) -> dict[str, Any]:
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
        cancel_ev = _JOB_CANCEL_EVENTS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Tarefa não encontrada.")
    if cancel_ev:
        cancel_ev.set()
    if job.kind == "transcribe":
        unload_whisper_model()
    if job.status in ("queued", "running"):
        _update_job(job_id, status="cancelled", stage="Cancelado", message="Cancelando tarefa e liberando VRAM...")
    with _JOBS_LOCK:
        updated = _JOBS[job_id]
    return updated.model_dump()


# ---------------------------------------------------------------------------
# Static Frontend Serving
# ---------------------------------------------------------------------------

if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/")
def serve_index():
    index_path = FRONTEND_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend não encontrado.")
    return FileResponse(str(index_path), media_type="text/html")
