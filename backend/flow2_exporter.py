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
    load_transcript,
    utc_now_iso,
)
from .transcriber import (
    entries_to_ass,
    entries_to_srt,
    slice_transcript_for_interval,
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


def _run_ffmpeg(cmd: list[str], cwd: Optional[Path] = None) -> None:
    proc = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        cwd=str(cwd) if cwd else None,
        check=False,
    )
    if proc.returncode != 0:
        tail = "\n".join(proc.stderr.strip().splitlines()[-12:])
        raise RuntimeError(f"FFmpeg falhou ao processar vídeo:\n{tail}")


def _mux_soft_subtitles(
    ffmpeg: str,
    video_in: Path,
    srt_in: Path,
    video_out: Path,
    has_audio: bool,
    lang_code: str = "por",
) -> None:
    """Mux an .srt file as a selectable mov_text subtitle stream without re-encoding video/audio."""
    iso_map = {
        "pt": "por",
        "en": "eng",
        "es": "spa",
        "fr": "fre",
        "de": "ger",
        "it": "ita",
        "ja": "jpn",
    }
    iso_lang = iso_map.get(lang_code.lower()[:2], "und")
    cmd = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(video_in),
        "-i",
        str(srt_in),
        "-map",
        "0:v:0",
    ]
    if has_audio:
        cmd += ["-map", "0:a:0?"]
    cmd += [
        "-map",
        "1:0",
        "-c:v",
        "copy",
    ]
    if has_audio:
        cmd += ["-c:a", "copy"]
    cmd += [
        "-c:s",
        "mov_text",
        "-metadata:s:s:0",
        f"language={iso_lang}",
        "-movflags",
        "+faststart",
        str(video_out),
    ]
    _run_ffmpeg(cmd)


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
    burn_ass_name: Optional[str] = None,
    burn_cwd: Optional[Path] = None,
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
        if enc_label == "copy" and not burn_ass_name:
            cmd += ["-c", "copy", "-avoid_negative_ts", "make_zero", "-movflags", "+faststart", str(out_path)]
        else:
            if burn_ass_name:
                cmd += ["-vf", f"ass={burn_ass_name}"]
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
        _run_ffmpeg(_build_cmd(encoder_label, v_args), cwd=burn_cwd)
        return encoder_label
    except RuntimeError:
        if encoder_label == "h264_nvenc":
            fb_label, fb_args = _resolve_video_encoder("cpu", requires_reencode=True)
            _run_ffmpeg(_build_cmd(fb_label, fb_args), cwd=burn_cwd)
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
      (supports hard cuts or smooth crossfade transitions + optional audio normalization + subtitles).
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
    if req.mode != "full_video" and not valid_items:
        raise ValueError("Nenhum trecho selecionado para exportar. Selecione ao menos um trecho.")

    transcript = load_transcript(project_id) if (req.subtitle_mode != "none" or req.export_srt) else None
    if req.subtitle_mode in ("burn", "soft") and (not transcript or not transcript.segments):
        raise ValueError(
            "Nenhuma transcrição disponível para este vídeo. Gere a transcrição na aba Legendas primeiro."
        )
    transcript_lang = transcript.detected_language if transcript else "pt"

    export_id = f"{req.mode}_{uuid.uuid4().hex[:8]}"
    out_dir = exports_dir(project_id) / export_id
    out_dir.mkdir(parents=True, exist_ok=True)

    requires_reencode = (
        req.normalize_audio
        or req.subtitle_mode == "burn"
        or (req.mode == "montage" and req.transition == "crossfade" and len(valid_items) > 1)
    )
    encoder_label, v_args = _resolve_video_encoder(req.encoder, requires_reencode=requires_reencode)

    artifacts: list[ExportArtifact] = []
    base_name = _safe_filename(req.output_name, fallback=_safe_filename(project.name, "videoclipe"))
    total = len(valid_items)

    def _artifact_url(fname: str) -> str:
        return f"/api/projects/{project_id}/exports/{export_id}/{fname}"

    if req.mode == "full_video":
        suffix = "_legendado" if req.subtitle_mode != "none" else "_completo"
        final_fname = f"{base_name}{suffix}.mp4"
        final_path = out_dir / final_fname
        full_subs = list(transcript.segments) if transcript else []

        srt_file: Optional[Path] = None
        if full_subs and (req.subtitle_mode == "soft" or req.export_srt):
            srt_fname = f"{base_name}{suffix}.srt"
            srt_file = out_dir / srt_fname
            srt_file.write_text(entries_to_srt(full_subs), encoding="utf-8")
            artifacts.append(
                ExportArtifact(
                    filename=srt_fname,
                    path=str(srt_file),
                    url=_artifact_url(srt_fname),
                    size_bytes=srt_file.stat().st_size,
                    kind="srt",
                )
            )

        if req.subtitle_mode == "burn" and full_subs:
            emit(0.15, "Queimando legendas", f"Aplicando legendas no vídeo inteiro ({encoder_label})...")
            ass_temp = out_dir / "_full_subs.ass"
            ass_temp.write_text(entries_to_ass(full_subs, req.subtitle_font_size), encoding="utf-8")
            try:
                def _build_full_burn_cmd(enc_v_args: list[str]) -> list[str]:
                    c = [
                        ffmpeg,
                        "-hide_banner",
                        "-loglevel",
                        "error",
                        "-y",
                        "-i",
                        str(video_path),
                        "-vf",
                        f"ass={ass_temp.name}",
                    ] + enc_v_args
                    if project.video.has_audio:
                        if req.normalize_audio:
                            c += ["-af", "loudnorm=I=-14:TP=-1.5:LRA=11", "-c:a", "aac", "-b:a", "192k"]
                        else:
                            c += ["-c:a", "copy"]
                    else:
                        c += ["-an"]
                    c += ["-movflags", "+faststart", str(final_path)]
                    return c

                try:
                    _run_ffmpeg(_build_full_burn_cmd(v_args), cwd=out_dir)
                except RuntimeError:
                    if encoder_label == "h264_nvenc":
                        encoder_label, fb_args = _resolve_video_encoder("cpu", requires_reencode=True)
                        _run_ffmpeg(_build_full_burn_cmd(fb_args), cwd=out_dir)
                    else:
                        raise
            finally:
                ass_temp.unlink(missing_ok=True)
        elif req.subtitle_mode == "soft" and srt_file:
            emit(0.25, "Embutindo legenda", "Adicionando faixa de legenda selecionável (.srt) ao vídeo inteiro...")
            if req.normalize_audio and project.video.has_audio:
                norm_temp = out_dir / "_full_norm.mp4"
                try:
                    _run_ffmpeg(
                        [
                            ffmpeg,
                            "-hide_banner",
                            "-loglevel",
                            "error",
                            "-y",
                            "-i",
                            str(video_path),
                            "-c:v",
                            "copy",
                            "-af",
                            "loudnorm=I=-14:TP=-1.5:LRA=11",
                            "-c:a",
                            "aac",
                            "-b:a",
                            "192k",
                            str(norm_temp),
                        ]
                    )
                    _mux_soft_subtitles(
                        ffmpeg=ffmpeg,
                        video_in=norm_temp,
                        srt_in=srt_file,
                        video_out=final_path,
                        has_audio=project.video.has_audio,
                        lang_code=transcript_lang,
                    )
                finally:
                    norm_temp.unlink(missing_ok=True)
            else:
                encoder_label = "copy"
                _mux_soft_subtitles(
                    ffmpeg=ffmpeg,
                    video_in=video_path,
                    srt_in=srt_file,
                    video_out=final_path,
                    has_audio=project.video.has_audio,
                    lang_code=transcript_lang,
                )
        else:
            emit(0.25, "Exportando vídeo inteiro", f"Processando vídeo completo ({encoder_label})...")
            cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-i", str(video_path)]
            if encoder_label == "copy" and not req.normalize_audio:
                cmd += ["-c", "copy", "-movflags", "+faststart", str(final_path)]
                _run_ffmpeg(cmd)
            else:
                def _build_full_cmd(enc_v_args: list[str]) -> list[str]:
                    c = list(cmd) + enc_v_args
                    if project.video.has_audio:
                        if req.normalize_audio:
                            c += ["-af", "loudnorm=I=-14:TP=-1.5:LRA=11", "-c:a", "aac", "-b:a", "192k"]
                        else:
                            c += ["-c:a", "copy"]
                    else:
                        c += ["-an"]
                    c += ["-movflags", "+faststart", str(final_path)]
                    return c

                try:
                    _run_ffmpeg(_build_full_cmd(v_args))
                except RuntimeError:
                    if encoder_label == "h264_nvenc":
                        encoder_label, fb_args = _resolve_video_encoder("cpu", requires_reencode=True)
                        _run_ffmpeg(_build_full_cmd(fb_args))
                    else:
                        raise

        total_dur = project.video.duration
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
    elif req.mode == "clips":
        emit(0.05, "Exportando mini-vídeos", f"Cortando {total} trechos ({encoder_label})...")
        total_dur = 0.0
        for idx, item in enumerate(valid_items, start=1):
            stem = (
                f"{idx:02d}_{item.segment_id}_{item.grade}_"
                f"{_format_ts_slug(item.start)}-{_format_ts_slug(item.end)}"
            )
            fname = f"{stem}.mp4"
            out_file = out_dir / fname

            clip_subs = (
                slice_transcript_for_interval(transcript.segments, item.start, item.end, target_offset=0.0)
                if transcript
                else []
            )
            ass_temp: Optional[Path] = None
            if req.subtitle_mode == "burn" and clip_subs:
                ass_temp = out_dir / f"_sub_{idx:03d}.ass"
                ass_temp.write_text(entries_to_ass(clip_subs, req.subtitle_font_size), encoding="utf-8")

            try:
                raw_target = (out_dir / f"_raw_{fname}") if (req.subtitle_mode == "soft" and clip_subs) else out_file
                encoder_label = _cut_single_clip(
                    ffmpeg=ffmpeg,
                    video_path=video_path,
                    start=item.start,
                    end=item.end,
                    out_path=raw_target,
                    encoder_label=encoder_label,
                    v_args=v_args,
                    has_audio=project.video.has_audio,
                    normalize_audio=req.normalize_audio,
                    burn_ass_name=ass_temp.name if ass_temp else None,
                    burn_cwd=out_dir if ass_temp else None,
                )
            finally:
                if ass_temp and ass_temp.exists():
                    ass_temp.unlink(missing_ok=True)

            srt_file: Optional[Path] = None
            if clip_subs and (req.subtitle_mode == "soft" or req.export_srt):
                srt_fname = f"{stem}.srt"
                srt_file = out_dir / srt_fname
                srt_file.write_text(entries_to_srt(clip_subs), encoding="utf-8")
                artifacts.append(
                    ExportArtifact(
                        filename=srt_fname,
                        path=str(srt_file),
                        url=_artifact_url(srt_fname),
                        size_bytes=srt_file.stat().st_size,
                        kind="srt",
                    )
                )

            if req.subtitle_mode == "soft" and clip_subs and srt_file:
                _mux_soft_subtitles(
                    ffmpeg=ffmpeg,
                    video_in=raw_target,
                    srt_in=srt_file,
                    video_out=out_file,
                    has_audio=project.video.has_audio,
                    lang_code=transcript_lang,
                )
                raw_target.unlink(missing_ok=True)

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

            # For montage, cut clean parts first (subtitles are applied on the assembled timeline!)
            part_enc_label, part_v_args = _resolve_video_encoder(
                req.encoder,
                requires_reencode=(
                    req.normalize_audio
                    or (req.transition == "crossfade" and len(valid_items) > 1)
                ),
            )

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
                emit(0.05 + (idx / total) * 0.50, "Cortando trechos", f"Trecho {idx}/{total} preparado.")

            # Compute synchronized subtitles for the assembled montage timeline
            fade_d = 0.0
            if req.transition == "crossfade" and len(part_files) > 1:
                min_part = min(part_durations)
                fade_d = round(min(req.crossfade_sec, max(0.1, min_part * 0.4)), 3)

            montage_subs = []
            if transcript and transcript.segments:
                timeline_cursor = 0.0
                for idx, item in enumerate(valid_items):
                    sliced = slice_transcript_for_interval(
                        transcript.segments,
                        item.start,
                        item.end,
                        target_offset=timeline_cursor,
                    )
                    montage_subs.extend(sliced)
                    step = part_durations[idx] - (fade_d if idx < len(valid_items) - 1 else 0.0)
                    timeline_cursor += max(0.05, step)
                for new_i, seg in enumerate(montage_subs, start=1):
                    seg.id = new_i

            burn_ass_file: Optional[Path] = None
            if req.subtitle_mode == "burn" and montage_subs:
                burn_ass_file = tmp_dir / "montage_subs.ass"
                burn_ass_file.write_text(entries_to_ass(montage_subs, req.subtitle_font_size), encoding="utf-8")

            montage_srt_file: Optional[Path] = None
            if montage_subs and (req.subtitle_mode == "soft" or req.export_srt):
                srt_fname = f"{base_name}_videoclipe.srt"
                montage_srt_file = out_dir / srt_fname
                montage_srt_file.write_text(entries_to_srt(montage_subs), encoding="utf-8")
                artifacts.append(
                    ExportArtifact(
                        filename=srt_fname,
                        path=str(montage_srt_file),
                        url=_artifact_url(srt_fname),
                        size_bytes=montage_srt_file.stat().st_size,
                        kind="srt",
                    )
                )

            assembled_video = (
                tmp_dir / "assembled_pre_soft.mp4"
                if (req.subtitle_mode == "soft" and montage_srt_file)
                else final_path
            )

            if len(part_files) == 1:
                if burn_ass_file:
                    emit(0.72, "Queimando legendas", "Aplicando legendas no vídeo...")
                    final_enc_label, final_v_args = _resolve_video_encoder(req.encoder, requires_reencode=True)
                    encoder_label = final_enc_label

                    def _burn_one_cmd(vc_args: list[str]) -> list[str]:
                        c = [
                            ffmpeg,
                            "-hide_banner",
                            "-loglevel",
                            "error",
                            "-y",
                            "-i",
                            part_files[0].name,
                            "-vf",
                            f"ass={burn_ass_file.name}",
                        ] + vc_args
                        if project.video.has_audio:
                            c += ["-c:a", "copy"]
                        else:
                            c += ["-an"]
                        c += ["-movflags", "+faststart", str(assembled_video)]
                        return c

                    try:
                        _run_ffmpeg(_burn_one_cmd(final_v_args), cwd=tmp_dir)
                    except RuntimeError:
                        if final_enc_label == "h264_nvenc":
                            encoder_label, fb_args = _resolve_video_encoder("cpu", requires_reencode=True)
                            _run_ffmpeg(_burn_one_cmd(fb_args), cwd=tmp_dir)
                        else:
                            raise
                else:
                    shutil.move(str(part_files[0]), str(assembled_video))
            elif req.transition == "crossfade":
                emit(0.66, "Montando videoclipe", "Aplicando transições suaves (crossfade) entre trechos...")
                target_fps = max(24, min(60, int(round(project.video.fps or 30.0))))

                base_cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y"]
                for pf in part_files:
                    base_cmd += ["-i", pf.name]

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
                    is_last = i == len(part_files) - 1
                    next_v = f"[vx{i}]" if (not is_last or burn_ass_file) else "[vout]"
                    filter_parts.append(
                        f"{cur_v}[v{i}]xfade=transition=fade:duration={fade_d:.3f}:offset={offset:.3f}{next_v}"
                    )
                    cur_v = next_v

                    if project.video.has_audio:
                        next_a = f"[ax{i}]" if not is_last else "[aout]"
                        filter_parts.append(
                            f"{cur_a}[a{i}]acrossfade=d={fade_d:.3f}:c1=tri:c2=tri{next_a}"
                        )
                        cur_a = next_a

                    acc_dur = acc_dur + part_durations[i] - fade_d

                if burn_ass_file:
                    filter_parts.append(f"{cur_v}ass={burn_ass_file.name}[vout]")

                base_cmd += ["-filter_complex", ";".join(filter_parts), "-map", "[vout]"]
                if project.video.has_audio:
                    base_cmd += ["-map", "[aout]"]

                final_enc_label, final_v_args = _resolve_video_encoder(req.encoder, requires_reencode=True)
                encoder_label = final_enc_label

                def _finish_cmd(v_codec_args: list[str]) -> list[str]:
                    c = list(base_cmd) + v_codec_args
                    if project.video.has_audio:
                        c += ["-c:a", "aac", "-b:a", "192k"]
                    c += ["-movflags", "+faststart", str(assembled_video)]
                    return c

                try:
                    _run_ffmpeg(_finish_cmd(final_v_args), cwd=tmp_dir)
                except RuntimeError:
                    if final_enc_label == "h264_nvenc":
                        encoder_label, fb_args = _resolve_video_encoder("cpu", requires_reencode=True)
                        _run_ffmpeg(_finish_cmd(fb_args), cwd=tmp_dir)
                    else:
                        raise
            else:
                emit(0.66, "Montando videoclipe", "Concatenando trechos em corte seco...")
                concat_file = tmp_dir / "concat.txt"
                # Relative filenames avoid Windows backslash escaping issues in FFmpeg concat demuxer
                concat_lines = [f"file '{pf.name}'" for pf in part_files]
                concat_file.write_text("\n".join(concat_lines), encoding="utf-8")

                concat_target = (tmp_dir / "concat_raw.mp4") if burn_ass_file else assembled_video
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
                    concat_file.name,
                    "-c",
                    "copy",
                    "-movflags",
                    "+faststart",
                    str(concat_target),
                ]
                _run_ffmpeg(cmd, cwd=tmp_dir)

                if burn_ass_file:
                    emit(0.80, "Queimando legendas", "Aplicando legendas sincronizadas no videoclipe...")
                    final_enc_label, final_v_args = _resolve_video_encoder(req.encoder, requires_reencode=True)
                    encoder_label = final_enc_label

                    def _burn_concat_cmd(vc_args: list[str]) -> list[str]:
                        c = [
                            ffmpeg,
                            "-hide_banner",
                            "-loglevel",
                            "error",
                            "-y",
                            "-i",
                            concat_target.name,
                            "-vf",
                            f"ass={burn_ass_file.name}",
                        ] + vc_args
                        if project.video.has_audio:
                            c += ["-c:a", "copy"]
                        else:
                            c += ["-an"]
                        c += ["-movflags", "+faststart", str(assembled_video)]
                        return c

                    try:
                        _run_ffmpeg(_burn_concat_cmd(final_v_args), cwd=tmp_dir)
                    except RuntimeError:
                        if final_enc_label == "h264_nvenc":
                            encoder_label, fb_args = _resolve_video_encoder("cpu", requires_reencode=True)
                            _run_ffmpeg(_burn_concat_cmd(fb_args), cwd=tmp_dir)
                        else:
                            raise

            if req.subtitle_mode == "soft" and montage_srt_file:
                emit(0.90, "Embutindo legenda", "Adicionando faixa de legenda selecionável (.srt)...")
                _mux_soft_subtitles(
                    ffmpeg=ffmpeg,
                    video_in=assembled_video,
                    srt_in=montage_srt_file,
                    video_out=final_path,
                    has_audio=project.video.has_audio,
                    lang_code=transcript_lang,
                )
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

    # Save EDL timeline if requested (only applicable when cutting segments)
    if req.export_edl and req.mode != "full_video" and valid_items:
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
        "selected_items": [] if req.mode == "full_video" else [it.model_dump() for it in valid_items],
        "artifacts": [a.model_dump() for a in artifacts],
    }
    manifest_path.write_text(json.dumps(manifest_data, ensure_ascii=False, indent=2), encoding="utf-8")

    record = ExportRecord(
        export_id=export_id,
        created_at=utc_now_iso(),
        mode=req.mode,
        encoder_used=encoder_label,
        transition=req.transition,
        clip_count=1 if req.mode == "full_video" else len(valid_items),
        total_duration=round(total_dur, 3),
        output_dir=str(out_dir),
        artifacts=artifacts,
    )
    append_export_record(project_id, record)
    emit(1.0, "Exportação concluída", f"Pronto! Salvo em {out_dir}")
    return record
