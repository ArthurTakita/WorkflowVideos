from __future__ import annotations

import json
import re
import subprocess
import uuid
from pathlib import Path
from typing import Callable, Optional

from .ffmpeg_utils import find_ffmpeg, probe_video
from .models import ExportArtifact, ExportRecord, SoundtrackApplyRequest
from .music_library import download_track_from_url, get_local_track
from .storage import append_export_record, exports_dir, get_project, utc_now_iso


def _safe_name(raw: str, fallback: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "_", raw.strip()).strip("._")
    return cleaned[:64] or fallback


def _resolve_target_video(project_id: str, requested_path: str) -> Path:
    project = get_project(project_id)
    if not project:
        raise ValueError(f"Projeto não encontrado: {project_id}")

    if requested_path.strip():
        p = Path(requested_path.strip()).resolve()
        if p.exists() and p.is_file():
            return p
        raise FileNotFoundError(f"Vídeo selecionado não foi encontrado no disco: {p}")

    # Default to the most recent video exported in Flow 2
    for exp in project.exports:
        if exp.mode in ("montage", "full_video", "clips"):
            for art in exp.artifacts:
                if art.kind == "video":
                    p = Path(art.path)
                    if p.exists():
                        return p

    # Fallback to original project video
    orig = Path(project.video.path)
    if orig.exists():
        return orig
    raise FileNotFoundError("Nenhum vídeo encontrado para aplicar a trilha sonora.")


def _resolve_music_source(
    req: SoundtrackApplyRequest,
    emit: Callable[[float, str, str], None],
) -> tuple[Path, str, str]:
    """Return (music_path, track_title, attribution)."""
    if req.music_id:
        track = get_local_track(req.music_id)
        if not track:
            raise FileNotFoundError(f"Música não encontrada na biblioteca local: {req.music_id}")
        return Path(track["path"]), str(track.get("title") or "Trilha"), str(track.get("attribution") or "")

    if req.music_path and req.music_path.strip():
        p = Path(req.music_path.strip().strip('"').strip("'")).expanduser().resolve()
        if not p.exists() or not p.is_file():
            raise FileNotFoundError(f"Arquivo de música não encontrado: {p}")
        return p, req.music_title.strip() or p.stem, ""

    if req.music_url and req.music_url.strip():
        emit(0.10, "Baixando trilha", f"Baixando música '{req.music_title or 'online'}' para biblioteca local...")
        downloaded = download_track_from_url(
            url=req.music_url.strip(),
            title=req.music_title.strip(),
            source="url",
        )
        return Path(downloaded["path"]), str(downloaded["title"]), str(downloaded.get("attribution") or "")

    raise ValueError("Selecione uma música (sugestão, busca online, URL ou arquivo local) antes de aplicar.")


def apply_soundtrack(
    project_id: str,
    req: SoundtrackApplyRequest,
    progress_cb: Optional[Callable[[float, str, str], None]] = None,
) -> ExportRecord:
    """
    Stage 5 — Mix or replace soundtrack on a video with smooth Fade In & Fade Out.
    Uses `-c:v copy -c:s copy` so video quality and subtitles remain 100% lossless and processing is ultra-fast!
    """
    def emit(pct: float, stage: str, msg: str) -> None:
        if progress_cb:
            progress_cb(round(min(max(pct, 0.0), 1.0), 3), stage, msg)

    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        raise RuntimeError("FFmpeg não encontrado no PATH.")

    project = get_project(project_id)
    if not project:
        raise ValueError(f"Projeto não encontrado: {project_id}")

    target_video = _resolve_target_video(project_id, req.target_video_path)
    video_meta = probe_video(target_video)
    video_dur = max(0.3, float(video_meta.duration))

    music_path, track_title, attribution = _resolve_music_source(req, emit)

    export_id = f"soundtrack_{uuid.uuid4().hex[:8]}"
    out_dir = exports_dir(project_id) / export_id
    out_dir.mkdir(parents=True, exist_ok=True)

    base_name = _safe_name(req.output_name, fallback=_safe_name(target_video.stem, project.name))
    if not base_name.endswith("_trilha"):
        final_fname = f"{base_name}_trilha.mp4"
    else:
        final_fname = f"{base_name}.mp4"
    final_path = out_dir / final_fname

    # Clamp fades cleanly so fade_in + fade_out never exceed video duration
    fade_in = round(min(max(0.0, req.fade_in_sec), video_dur * 0.45), 3)
    fade_out = round(min(max(0.0, req.fade_out_sec), video_dur * 0.45), 3)
    fade_out_start = round(max(0.0, video_dur - fade_out), 3)

    emit(
        0.35,
        "Mixando trilha sonora",
        f"Aplicando '{track_title}' (Fade In {fade_in:.1f}s · Fade Out {fade_out:.1f}s)...",
    )

    cmd = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(target_video),
    ]

    if req.loop_music:
        cmd += ["-stream_loop", "-1"]
    cmd += ["-i", str(music_path)]

    # Build music audio filter chain
    mus_filters = [
        f"atrim=start={max(0.0, req.music_start_sec):.3f}:duration={video_dur:.3f}",
        "asetpts=PTS-STARTPTS",
        "aformat=sample_rates=48000:channel_layouts=stereo",
        f"volume={req.music_volume:.3f}",
    ]
    if fade_in >= 0.05:
        mus_filters.append(f"afade=t=in:st=0:d={fade_in:.3f}:curve=tri")
    if fade_out >= 0.05:
        mus_filters.append(f"afade=t=out:st={fade_out_start:.3f}:d={fade_out:.3f}:curve=tri")

    if req.mix_mode == "mix" and video_meta.has_audio:
        orig_filters = [
            "aformat=sample_rates=48000:channel_layouts=stereo",
            f"volume={req.original_volume:.3f}",
        ]
        if req.fade_original_out and fade_out >= 0.05:
            orig_filters.append(f"afade=t=out:st={fade_out_start:.3f}:d={fade_out:.3f}:curve=tri")

        filter_complex = (
            f"[0:a]{','.join(orig_filters)}[orig];"
            f"[1:a]{','.join(mus_filters)}[mus];"
            "[orig][mus]amix=inputs=2:duration=first:dropout_transition=2:normalize=0,"
            "alimiter=limit=0.95[aout]"
        )
    else:
        filter_complex = f"[1:a]{','.join(mus_filters)},alimiter=limit=0.95[aout]"

    cmd += [
        "-filter_complex",
        filter_complex,
        "-map",
        "0:v:0",
        "-map",
        "[aout]",
        "-map",
        "0:s?",
        "-c:v",
        "copy",
        "-c:s",
        "copy",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-t",
        f"{video_dur:.3f}",
        "-movflags",
        "+faststart",
        str(final_path),
    ]

    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False)
    if proc.returncode != 0:
        tail = "\n".join(proc.stderr.strip().splitlines()[-12:])
        raise RuntimeError(f"FFmpeg falhou ao mixar trilha sonora:\n{tail}")

    final_dur = video_dur
    try:
        final_dur = probe_video(final_path).duration or video_dur
    except Exception:
        pass

    artifact = ExportArtifact(
        filename=final_fname,
        path=str(final_path),
        url=f"/api/projects/{project_id}/exports/{export_id}/{final_fname}",
        size_bytes=final_path.stat().st_size,
        duration=round(final_dur, 3),
        kind="video",
    )

    manifest_path = out_dir / "export_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "export_id": export_id,
                "project_id": project_id,
                "created_at": utc_now_iso(),
                "mode": "soundtrack",
                "target_video": str(target_video),
                "music_path": str(music_path),
                "music_title": track_title,
                "attribution": attribution,
                "mix_mode": req.mix_mode,
                "original_volume": req.original_volume,
                "music_volume": req.music_volume,
                "fade_in_sec": fade_in,
                "fade_out_sec": fade_out,
                "artifacts": [artifact.model_dump()],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    record = ExportRecord(
        export_id=export_id,
        created_at=utc_now_iso(),
        mode="soundtrack",
        encoder_used="copy + aac",
        transition="cut",
        clip_count=1,
        total_duration=round(final_dur, 3),
        output_dir=str(out_dir),
        artifacts=[artifact],
    )
    append_export_record(project_id, record)
    emit(1.0, "Trilha aplicada", f"Vídeo final com trilha salvo em {final_fname}")
    return record
