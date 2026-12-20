from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
import uuid
from pathlib import Path
from typing import Callable, Optional

from .ffmpeg_utils import check_nvenc_available, find_ffmpeg, probe_video
from .models import (
    ExportArtifact,
    ExportRecord,
    Flow2Request,
    SelectionItem,
)
from .storage import (
    append_export_record,
    exports_dir,
    get_project,
    load_selection,
    utc_now_iso,
)


def _format_ts_slug(seconds: float) -> str:
    s = max(0, int(round(seconds)))
    m, sec = divmod(s, 60)
    h, m = divmod(m, 60)
    if h > 0:
        return f"{h:02d}h{m:02d}m{sec:02d}s"
    return f"{m:02d}m{sec:02d}s"


def _format_edl_tc(seconds: float, fps: float) -> str:
    fps_i = max(1, int(round(fps or 30.0)))
    total_frames = max(0, int(round(seconds * fps_i)))
    frames = total_frames % fps_i
    total_secs = total_frames // fps_i
    sec = total_secs % 60
    total_mins = total_secs // 60
    mins = total_mins % 60
    hours = total_mins // 60
    return f"{hours:02d}:{mins:02d}:{sec:02d}:{frames:02d}"


def _write_edl(
    edl_path: Path,
    title: str,
    source_name: str,
    items: list[SelectionItem],
    fps: float,
) -> None:
    lines = [
        f"TITLE: {title}",
        "FCM: NON-DROP FRAME",
        "",
    ]
    rec_cursor = 0.0
    reel = re.sub(r"[^A-Z0-9]", "", Path(source_name).stem.upper())[:8] or "AX"
    for idx, item in enumerate(items, start=1):
        dur = max(0.1, item.end - item.start)
        src_in = _format_edl_tc(item.start, fps)
        src_out = _format_edl_tc(item.end, fps)
        rec_in = _format_edl_tc(rec_cursor, fps)
        rec_out = _format_edl_tc(rec_cursor + dur, fps)
        lines.append(f"{idx:03d}  {reel:<8} V     C        {src_in} {src_out} {rec_in} {rec_out}")
        lines.append(f"* FROM CLIP NAME: {source_name}")
        lines.append(f"* COMMENT: {item.segment_id} | Grade {item.grade}")
        lines.append("")
        rec_cursor += dur

    edl_path.write_text("\n".join(lines), encoding="utf-8")


def _safe_filename(name: str, fallback: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "_", name.strip()).strip("._")
    return cleaned[:64] or fallback


def _resolve_video_encoder(requested: str, requires_reencode: bool) -> tuple[str, list[str]]:
    """Return (encoder_label, ffmpeg video codec args)."""
    if requested == "copy" and not requires_reencode:
        return "copy", ["-c:v", "copy"]

    if requested in ("auto", "nvenc"):
        if check_nvenc_available():
            return "h264_nvenc", [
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
            ]

    return "libx264", [
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "20",
        "-pix_fmt",
        "yuv420p",
    ]


def _run_ffmpeg(cmd: list[str]) -> None:
    proc = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        tail = "\n".join(proc.stderr.strip().splitlines()[-12:])
        raise RuntimeError(f"FFmpeg falhou ao processar vídeo:\n{tail}")


def _cut_single_clip(
    ffmpeg: str,
    video_path: Path,
    start: float,
    end: float,
    out_path: Path,
    encoder_label: str,
    v_args: list[str],
    has_audio: bool,
    normalize_audio: bool,
) -> str:
    """Cut a single clip and return the actual encoder label used (falls back from NVENC to libx264 on error)."""
    dur = max(0.15, end - start)

    def _build_cmd(enc_label: str, enc_v_args: list[str]) -> list[str]:
        cmd = [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-ss",
            f"{max(0.0, start):.3f}",
            "-i",
            str(video_path),
            "-t",
            f"{dur:.3f}",
        ]
        if enc_label == "copy":
            cmd += ["-c", "copy", "-avoid_negative_ts", "make_zero", "-movflags", "+faststart", str(out_path)]
        else:
            cmd += enc_v_args
            if has_audio:
                if normalize_audio:
                    cmd += ["-af", "loudnorm=I=-14:TP=-1.5:LRA=11"]
                cmd += ["-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2"]
            else:
                cmd += ["-an"]
            cmd += ["-movflags", "+faststart", str(out_path)]
        return cmd

    try:
        _run_ffmpeg(_build_cmd(encoder_label, v_args))
        return encoder_label
    except RuntimeError:
        if encoder_label == "h264_nvenc":
            fb_label, fb_args = _resolve_video_encoder("cpu", requires_reencode=True)
            _run_ffmpeg(_build_cmd(fb_label, fb_args))
            return fb_label
        raise


def run_flow2(
    project_id: str,
    req: Flow2Request,
    progress_cb: Optional[Callable[[float, str, str], None]] = None,
) -> ExportRecord:
    """
    Execute Flow 2:
    - mode == "clips": export each selected segment as an individual mini-video.
    - mode == "montage": cut and assemble all selected segments into a single videoclip
      (supports hard cuts or smooth crossfade transitions + optional audio normalization).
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

    video_path = Path(project.video.path)
    if not video_path.exists():
        raise FileNotFoundError(f"Arquivo de vídeo original não encontrado: {video_path}")

    items = req.items if req.items is not None else load_selection(project_id).items
    valid_items = [it for it in items if it.end - it.start >= 0.2]
    if not valid_items:
        raise ValueError("Nenhum trecho selecionado para exportar. Selecione ao menos um trecho.")

    export_id = f"{req.mode}_{uuid.uuid4().hex[:8]}"
    out_dir = exports_dir(project_id) / export_id
    out_dir.mkdir(parents=True, exist_ok=True)

    requires_reencode = (
        req.normalize_audio
        or (req.mode == "montage" and req.transition == "crossfade" and len(valid_items) > 1)
    )
    encoder_label, v_args = _resolve_video_encoder(req.encoder, requires_reencode=requires_reencode)

    artifacts: list[ExportArtifact] = []
    base_name = _safe_filename(req.output_name, fallback=_safe_filename(project.name, "videoclipe"))
    total = len(valid_items)

    def _artifact_url(fname: str) -> str:
        return f"/api/projects/{project_id}/exports/{export_id}/{fname}"

    if req.mode == "clips":
        emit(0.05, "Exportando mini-vídeos", f"Cortando {total} trechos ({encoder_label})...")
        total_dur = 0.0
        for idx, item in enumerate(valid_items, start=1):
            fname = (
                f"{idx:02d}_{item.segment_id}_{item.grade}_"
                f"{_format_ts_slug(item.start)}-{_format_ts_slug(item.end)}.mp4"
            )
            out_file = out_dir / fname
            encoder_label = _cut_single_clip(
                ffmpeg=ffmpeg,
                video_path=video_path,
                start=item.start,
                end=item.end,
                out_path=out_file,
                encoder_label=encoder_label,
                v_args=v_args,
                has_audio=project.video.has_audio,
                normalize_audio=req.normalize_audio,
            )
            clip_dur = round(item.end - item.start, 3)
            try:
                clip_dur = probe_video(out_file).duration or clip_dur
            except Exception:
                pass
            total_dur += clip_dur
            artifacts.append(
                ExportArtifact(
                    filename=fname,
                    path=str(out_file),
                    url=_artifact_url(fname),
                    size_bytes=out_file.stat().st_size,
                    duration=round(clip_dur, 3),
                    kind="video",
                )
            )
            emit(0.05 + (idx / total) * 0.85, "Exportando mini-vídeos", f"Mini-vídeo {idx}/{total} pronto.")
    else:
        # Montage mode (single videoclip)
        final_fname = f"{base_name}_videoclipe.mp4"
        final_path = out_dir / final_fname

        tmp_dir = Path(tempfile.mkdtemp(prefix="wf_montage_", dir=str(out_dir)))
        try:
            part_files: list[Path] = []
            part_durations: list[float] = []

            # For montage, re-encode parts cleanly unless pure copy+cut was explicitly requested
            part_enc_label = encoder_label
            part_v_args = v_args
            if req.transition == "crossfade" and len(valid_items) > 1:
                # Cut intermediate clips cleanly with uniform encoding before xfade
                part_enc_label, part_v_args = _resolve_video_encoder(req.encoder, requires_reencode=True)

            emit(0.05, "Cortando trechos", f"Extraindo {total} trechos para montagem ({part_enc_label})...")
            for idx, item in enumerate(valid_items, start=1):
                part_path = tmp_dir / f"part_{idx:03d}.mp4"
                used_enc = _cut_single_clip(
                    ffmpeg=ffmpeg,
                    video_path=video_path,
                    start=item.start,
                    end=item.end,
                    out_path=part_path,
                    encoder_label=part_enc_label,
                    v_args=part_v_args,
                    has_audio=project.video.has_audio,
                    normalize_audio=req.normalize_audio,
                )
                if used_enc != part_enc_label:
                    part_enc_label, part_v_args = _resolve_video_encoder("cpu", requires_reencode=True)
                    encoder_label = used_enc
                part_files.append(part_path)
                actual_dur = max(0.2, item.end - item.start)
                try:
                    probed = probe_video(part_path).duration
                    if probed > 0.15:
                        actual_dur = probed
                except Exception:
                    pass
                part_durations.append(actual_dur)
                emit(0.05 + (idx / total) * 0.55, "Cortando trechos", f"Trecho {idx}/{total} preparado.")

            if len(part_files) == 1:
                shutil.move(str(part_files[0]), str(final_path))
            elif req.transition == "crossfade":
                emit(0.68, "Montando videoclipe", "Aplicando transições suaves (crossfade) entre trechos...")
                min_part = min(part_durations)
                fade_d = round(min(req.crossfade_sec, max(0.1, min_part * 0.4)), 3)
                target_fps = max(24, min(60, int(round(project.video.fps or 30.0))))

                base_cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y"]
                for pf in part_files:
                    base_cmd += ["-i", str(pf)]

                filter_parts: list[str] = []
                # Normalize FPS, timebase (AVTB) and PTS per input so xfade never fails on VFR/iPhone videos
                for i in range(len(part_files)):
                    filter_parts.append(
                        f"[{i}:v]fps={target_fps},settb=AVTB,setpts=PTS-STARTPTS,format=yuv420p[v{i}]"
                    )
                    if project.video.has_audio:
                        filter_parts.append(
                            f"[{i}:a]aformat=sample_rates=48000:channel_layouts=stereo,asetpts=PTS-STARTPTS[a{i}]"
                        )

                cur_v = "[v0]"
                cur_a = "[a0]"
                acc_dur = part_durations[0]

                for i in range(1, len(part_files)):
                    offset = max(0.05, round(acc_dur - fade_d, 3))
                    next_v = f"[vx{i}]" if i < len(part_files) - 1 else "[vout]"
                    filter_parts.append(
                        f"{cur_v}[v{i}]xfade=transition=fade:duration={fade_d:.3f}:offset={offset:.3f}{next_v}"
                    )
                    cur_v = next_v

                    if project.video.has_audio:
                        next_a = f"[ax{i}]" if i < len(part_files) - 1 else "[aout]"
                        filter_parts.append(
                            f"{cur_a}[a{i}]acrossfade=d={fade_d:.3f}:c1=tri:c2=tri{next_a}"
                        )
                        cur_a = next_a

                    acc_dur = acc_dur + part_durations[i] - fade_d

                base_cmd += ["-filter_complex", ";".join(filter_parts), "-map", "[vout]"]
                if project.video.has_audio:
                    base_cmd += ["-map", "[aout]"]

                final_enc_label, final_v_args = _resolve_video_encoder(req.encoder, requires_reencode=True)
                encoder_label = final_enc_label

                def _finish_cmd(v_codec_args: list[str]) -> list[str]:
                    c = list(base_cmd) + v_codec_args
                    if project.video.has_audio:
                        c += ["-c:a", "aac", "-b:a", "192k"]
                    c += ["-movflags", "+faststart", str(final_path)]
                    return c

                try:
                    _run_ffmpeg(_finish_cmd(final_v_args))
                except RuntimeError:
                    if final_enc_label == "h264_nvenc":
                        encoder_label, fb_args = _resolve_video_encoder("cpu", requires_reencode=True)
                        _run_ffmpeg(_finish_cmd(fb_args))
                    else:
                        raise
            else:
                emit(0.68, "Montando videoclipe", "Concatenando trechos em corte seco...")
                concat_file = tmp_dir / "concat.txt"
                # Relative filenames avoid Windows backslash escaping issues in FFmpeg concat demuxer
                concat_lines = [f"file '{pf.name}'" for pf in part_files]
                concat_file.write_text("\n".join(concat_lines), encoding="utf-8")

                cmd = [
                    ffmpeg,
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-y",
                    "-f",
                    "concat",
                    "-safe",
                    "0",
                    "-i",
                    str(concat_file),
                    "-c",
                    "copy",
                    "-movflags",
                    "+faststart",
                    str(final_path),
                ]
                _run_ffmpeg(cmd)
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

        total_dur = round(sum(it.end - it.start for it in valid_items), 3)
        try:
            total_dur = probe_video(final_path).duration or total_dur
        except Exception:
            pass

        artifacts.append(
            ExportArtifact(
                filename=final_fname,
                path=str(final_path),
                url=_artifact_url(final_fname),
                size_bytes=final_path.stat().st_size,
                duration=round(total_dur, 3),
                kind="video",
            )
        )

    # Save EDL timeline if requested
    if req.export_edl:
        edl_fname = f"{base_name}_timeline.edl"
        edl_path = out_dir / edl_fname
        _write_edl(
            edl_path=edl_path,
            title=base_name.upper(),
            source_name=project.video.filename,
            items=valid_items,
            fps=project.video.fps,
        )
        artifacts.append(
            ExportArtifact(
                filename=edl_fname,
                path=str(edl_path),
                url=_artifact_url(edl_fname),
                size_bytes=edl_path.stat().st_size,
                kind="edl",
            )
        )

    # Save export manifest JSON
    manifest_fname = "export_manifest.json"
    manifest_path = out_dir / manifest_fname
    manifest_data = {
        "export_id": export_id,
        "project_id": project_id,
        "created_at": utc_now_iso(),
        "source_video": project.video.path,
        "mode": req.mode,
        "encoder_used": encoder_label,
        "transition": req.transition,
        "selected_items": [it.model_dump() for it in valid_items],
        "artifacts": [a.model_dump() for a in artifacts],
    }
    manifest_path.write_text(json.dumps(manifest_data, ensure_ascii=False, indent=2), encoding="utf-8")

    record = ExportRecord(
        export_id=export_id,
        created_at=utc_now_iso(),
        mode=req.mode,
        encoder_used=encoder_label,
        transition=req.transition,
        clip_count=len(valid_items),
        total_duration=round(total_dur, 3),
        output_dir=str(out_dir),
        artifacts=artifacts,
    )
    append_export_record(project_id, record)
    emit(1.0, "Exportação concluída", f"Pronto! Salvo em {out_dir}")
    return record
