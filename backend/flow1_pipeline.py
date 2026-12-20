from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from .audio_analyzer import analyze_audio
from .ffmpeg_utils import build_contact_sheet, extract_thumbnail
from .models import (
    AnalysisResult,
    ConcreteStyle,
    Flow1Config,
    Segment,
    SegmentMetrics,
    SelectionItem,
    SelectionPayload,
)
from .ollama_classifier import (
    classify_segment_with_ollama,
    detect_style_with_ollama,
    get_ollama_status,
)
from .presets import PRESETS, detect_video_style, score_segment_heuristic
from .storage import (
    get_project,
    load_selection,
    load_signals,
    save_analysis,
    save_selection,
    save_signals,
    thumbs_dir,
    utc_now_iso,
)
from .visual_analyzer import analyze_visual


def _slice_indices(times: list[float], start: float, end: float) -> list[int]:
    if not times:
        return []
    arr = np.asarray(times, dtype=np.float64)
    lo = int(np.searchsorted(arr, start, side="left"))
    hi = int(np.searchsorted(arr, end, side="right"))
    if hi <= lo:
        nearest = min(max(lo, 0), len(times) - 1)
        return [nearest]
    return list(range(lo, min(hi, len(times))))


def _build_segments_from_signals(
    duration: float,
    audio: dict[str, Any],
    visual: dict[str, Any],
    min_sec: float,
    max_sec: float,
    sensitivity: float,
) -> list[tuple[float, float, float]]:
    """
    Segment the timeline using visual scene-cut peaks + audio silence valleys,
    strictly respecting [min_sec, max_sec] so clips stay practical for montage.
    Returns list of (start, end, scene_change_strength).
    """
    if duration <= 0.2:
        return [(0.0, max(duration, 0.2), 0.0)]

    if duration <= min_sec * 1.4:
        return [(0.0, round(duration, 3), 0.0)]

    v_times = visual.get("times", [])
    v_diff = visual.get("scene_diff", [])

    # Sensitivity [0.1..1.0] maps to cut threshold [0.58..0.22]
    cut_threshold = 0.62 - 0.40 * float(np.clip(sensitivity, 0.1, 1.0))

    raw_cuts: list[tuple[float, float]] = [(0.0, 0.0)]
    for i in range(1, len(v_times)):
        strength = float(v_diff[i])
        t = float(v_times[i])
        if strength >= cut_threshold and t - raw_cuts[-1][0] >= min_sec:
            # Local peak check against neighbors
            prev_s = float(v_diff[i - 1])
            next_s = float(v_diff[i + 1]) if i + 1 < len(v_diff) else 0.0
            if strength >= prev_s and strength >= next_s * 0.9:
                raw_cuts.append((t, strength))

    a_times = audio.get("times", [])
    a_rms = audio.get("rms", [])
    a_silence = audio.get("silence", [])

    def _find_best_split_point(seg_start: float, seg_end: float) -> float:
        """Pick an ideal split point inside [seg_start+min_sec, seg_start+max_sec] using quietest audio or visual change."""
        search_lo = seg_start + min_sec
        search_hi = min(seg_start + max_sec, seg_end - min_sec * 0.65)
        if search_hi <= search_lo:
            return (seg_start + seg_end) / 2.0

        # Prefer splitting on silence/low-RMS valley in audio
        a_idx = _slice_indices(a_times, search_lo, search_hi)
        if a_idx and a_rms:
            best_i = min(
                a_idx,
                key=lambda k: (
                    float(a_rms[k]) - (0.15 if k < len(a_silence) and a_silence[k] > 0.5 else 0.0)
                ),
            )
            return float(a_times[best_i])

        # Fallback: strongest visual transition in the window
        v_idx = _slice_indices(v_times, search_lo, search_hi)
        if v_idx and v_diff:
            best_v = max(v_idx, key=lambda k: float(v_diff[k]))
            return float(v_times[best_v])

        return round((search_lo + search_hi) / 2.0, 3)

    # Subdivide any long intervals > max_sec
    boundaries: list[tuple[float, float]] = [raw_cuts[0]]
    all_points = raw_cuts[1:] + [(duration, 0.0)]

    for next_t, strength in all_points:
        cur_t = boundaries[-1][0]
        while next_t - cur_t > max_sec * 1.08:
            split_t = _find_best_split_point(cur_t, next_t)
            if split_t <= cur_t + 0.5 or split_t >= next_t - 0.5:
                split_t = min(cur_t + max_sec, next_t)
            boundaries.append((round(split_t, 3), 0.2))
            cur_t = split_t
        if next_t - cur_t >= min_sec * 0.7 or len(boundaries) == 1:
            boundaries.append((round(next_t, 3), strength))
        else:
            # Merge tiny tail into the previous boundary
            boundaries[-1] = (round(next_t, 3), boundaries[-1][1])

    segments: list[tuple[float, float, float]] = []
    for i in range(len(boundaries) - 1):
        s_t = round(boundaries[i][0], 3)
        e_t = round(min(duration, boundaries[i + 1][0]), 3)
        if e_t - s_t >= 0.4:
            segments.append((s_t, e_t, round(boundaries[i][1], 4)))

    return segments or [(0.0, round(duration, 3), 0.0)]


def _compute_segment_metrics(
    start: float,
    end: float,
    scene_strength: float,
    audio: dict[str, Any],
    visual: dict[str, Any],
) -> SegmentMetrics:
    a_idx = _slice_indices(audio.get("times", []), start, end)
    v_idx = _slice_indices(visual.get("times", []), start, end)

    def _mean(arr: list[float], idx: list[int], default: float = 0.0) -> float:
        if not arr or not idx:
            return default
        vals = [arr[i] for i in idx if i < len(arr)]
        return float(np.mean(vals)) if vals else default

    def _p90(arr: list[float], idx: list[int], default: float = 0.0) -> float:
        if not arr or not idx:
            return default
        vals = [arr[i] for i in idx if i < len(arr)]
        return float(np.percentile(vals, 90)) if vals else default

    return SegmentMetrics(
        audio_energy=round(_mean(audio.get("rms", []), a_idx), 4),
        audio_peak=round(_p90(audio.get("rms", []), a_idx), 4),
        audio_onset=round(_p90(audio.get("onset", []), a_idx), 4),
        speech_ratio=round(_mean(audio.get("speech", []), a_idx), 4),
        silence_ratio=round(_mean(audio.get("silence", []), a_idx, default=1.0), 4),
        sharpness=round(_mean(visual.get("sharpness", []), v_idx, default=0.5), 4),
        motion=round(_mean(visual.get("motion", []), v_idx, default=0.2), 4),
        exposure=round(_mean(visual.get("exposure", []), v_idx, default=0.5), 4),
        colorfulness=round(_mean(visual.get("colorfulness", []), v_idx, default=0.5), 4),
        face_ratio=round(_mean(visual.get("face", []), v_idx, default=0.0), 4),
        scene_change_strength=round(scene_strength, 4),
    )


def _normalize_metrics_across_segments(metrics_list: list[SegmentMetrics]) -> list[dict[str, float]]:
    """
    Blend relative (percentile across video) + absolute score so scoring adapts to camera/mic
    while preserving absolute floor/ceiling behavior.
    """
    keys = ["sharpness", "exposure", "colorfulness", "motion", "audio_energy", "audio_peak", "audio_onset"]
    if not metrics_list:
        return []

    bounds: dict[str, tuple[float, float]] = {}
    for k in keys:
        vals = np.array([getattr(m, k) for m in metrics_list], dtype=np.float32)
        lo = float(np.percentile(vals, 10))
        hi = float(np.percentile(vals, 90))
        bounds[k] = (lo, hi)

    result: list[dict[str, float]] = []
    for m in metrics_list:
        row: dict[str, float] = {}
        for k in keys:
            raw = float(getattr(m, k))
            lo, hi = bounds[k]
            if hi - lo > 0.06:
                rel = float(np.clip((raw - lo) / (hi - lo), 0.0, 1.0))
            else:
                rel = raw
            # 55% relative ranking + 45% absolute quality
            row[k] = round(0.55 * rel + 0.45 * raw, 4)
        result.append(row)
    return result


def _thumb_name(ts: float) -> str:
    return f"frame_{int(round(ts * 1000)):08d}.jpg"


def _sheet_name(start: float, end: float) -> str:
    return f"sheet_{int(round(start * 1000)):08d}_{int(round(end * 1000)):08d}.jpg"


def run_flow1(
    project_id: str,
    config: Flow1Config,
    progress_cb: Optional[Callable[[float, str, str], None]] = None,
) -> AnalysisResult:
    """
    Execute Flow 1:
    1. Load cached signals.json or extract audio + visual signals.
    2. Segment timeline by scene cuts + audio dynamics.
    3. Generate (or reuse cached) thumbnails & contact sheets.
    4. Resolve video style (auto or user-chosen).
    5. Classify every segment A/B/C (heuristic fast mode or local Ollama Vision refinement).
    6. Save analysis.json and seed selection.json on first run.
    """
    def emit(pct: float, stage: str, msg: str) -> None:
        if progress_cb:
            progress_cb(round(min(max(pct, 0.0), 1.0), 3), stage, msg)

    project = get_project(project_id)
    if not project:
        raise ValueError(f"Projeto não encontrado: {project_id}")

    video_path = Path(project.video.path)
    if not video_path.exists():
        raise FileNotFoundError(
            f"O arquivo de vídeo original não foi encontrado em: {video_path}"
        )

    # Ensure min <= max
    min_sec = min(config.min_segment_sec, config.max_segment_sec - 0.5)
    max_sec = max(config.max_segment_sec, min_sec + 0.5)

    # 1. Signals cache check
    cached = None if config.force_reextract else load_signals(project_id)
    used_cache = False
    if (
        cached
        and cached.get("file_size_bytes") == project.video.file_size_bytes
        and abs(float(cached.get("duration", 0.0)) - project.video.duration) < 0.5
        and "audio" in cached
        and "visual" in cached
    ):
        signals = cached
        used_cache = True
        emit(0.38, "Cache reutilizado", "Sinais de áudio e imagem carregados do cache instantaneamente.")
    else:
        emit(0.05, "Analisando áudio", "Extraindo onda de áudio, picos, silêncios e detecção de fala...")
        audio_sig = analyze_audio(
            video_path=video_path,
            duration=project.video.duration,
            has_audio=project.video.has_audio,
        )

        emit(0.20, "Analisando imagem", "Detectando cortes de cena, nitidez, movimento e rostos...")

        def _vis_cb(pct: float, msg: str) -> None:
            emit(0.20 + pct * 0.25, "Analisando imagem", msg)

        visual_sig = analyze_visual(
            video_path=video_path,
            duration=project.video.duration,
            progress_cb=_vis_cb,
        )
        signals = {
            "video_path": str(video_path),
            "file_size_bytes": project.video.file_size_bytes,
            "duration": project.video.duration,
            "audio": audio_sig,
            "visual": visual_sig,
        }
        save_signals(project_id, signals)
        emit(0.46, "Sinais salvos", "Cache de sinais salvo para re-execuções rápidas.")

    audio_sig = signals["audio"]
    visual_sig = signals["visual"]

    # 2. Segment timeline
    emit(0.48, "Segmentando trechos", "Dividindo vídeo por cortes de cena e dinâmica de áudio...")
    raw_segments = _build_segments_from_signals(
        duration=project.video.duration,
        audio=audio_sig,
        visual=visual_sig,
        min_sec=min_sec,
        max_sec=max_sec,
        sensitivity=config.scene_sensitivity,
    )

    # 3. Compute metrics per segment
    metrics_list = [
        _compute_segment_metrics(s, e, sc, audio_sig, visual_sig)
        for (s, e, sc) in raw_segments
    ]
    norm_list = _normalize_metrics_across_segments(metrics_list)

    # 4. Generate thumbnails & contact sheets (cached by timestamp)
    tdir = thumbs_dir(project_id)
    tdir.mkdir(parents=True, exist_ok=True)
    seg_thumbs: list[list[str]] = []
    seg_sheets: list[Optional[str]] = []

    total_segs = max(1, len(raw_segments))
    for idx, (s, e, _) in enumerate(raw_segments):
        dur = max(0.2, e - s)
        # 4 timestamps inside segment (15%, 38%, 62%, 85%) -> 3 shown in UI, 4 used in 2x2 contact sheet
        sample_ts = [
            round(s + dur * 0.15, 3),
            round(s + dur * 0.40, 3),
            round(s + dur * 0.65, 3),
            round(s + dur * 0.85, 3),
        ]
        paths: list[Path] = []
        for ts in sample_ts:
            fname = _thumb_name(ts)
            out_p = tdir / fname
            if not out_p.exists():
                extract_thumbnail(video_path, ts, out_p, width=420)
            if out_p.exists():
                paths.append(out_p)

        # Keep start, mid, end for gallery preview
        display_names = []
        if paths:
            chosen = [paths[0]]
            if len(paths) >= 3:
                chosen.append(paths[len(paths) // 2])
                chosen.append(paths[-1])
            elif len(paths) == 2:
                chosen.append(paths[-1])
            display_names = [p.name for p in chosen]
        seg_thumbs.append(display_names)

        sheet_fname = _sheet_name(s, e)
        sheet_path = tdir / sheet_fname
        if paths and not sheet_path.exists():
            build_contact_sheet(paths[:4], sheet_path)
        seg_sheets.append(sheet_fname if sheet_path.exists() else None)

        if idx % 3 == 0 or idx == total_segs - 1:
            pct = 0.50 + ((idx + 1) / total_segs) * 0.22
            emit(pct, "Gerando imagens", f"Thumbnails prontas: {idx + 1}/{total_segs}")

    # 5. Determine video style (auto or explicit)
    ollama_model_to_use: Optional[str] = None
    if config.mode == "ollama":
        status = get_ollama_status()
        if status["available"]:
            if config.ollama_model and config.ollama_model in status["models"]:
                ollama_model_to_use = config.ollama_model
            elif status["vision_models"]:
                ollama_model_to_use = status["recommended_model"]

    global_stats = {
        **audio_sig.get("global", {}),
        **visual_sig.get("global", {}),
    }

    if config.style == "auto":
        detected_style, style_reason = detect_video_style(global_stats)
        # If Ollama Vision is active, also refine style detection using 4 overview frames
        if ollama_model_to_use and project.video.duration > 1.0:
            emit(0.73, "Identificando estilo", f"Consultando IA local ({ollama_model_to_use}) para confirmar o estilo...")
            ov_ts = [project.video.duration * f for f in (0.15, 0.38, 0.62, 0.85)]
            ov_paths: list[Path] = []
            for ts in ov_ts:
                p = tdir / _thumb_name(ts)
                if not p.exists():
                    extract_thumbnail(video_path, ts, p, width=420)
                if p.exists():
                    ov_paths.append(p)
            ov_sheet = tdir / "overview_sheet.jpg"
            if ov_paths:
                build_contact_sheet(ov_paths, ov_sheet)
                ai_style = detect_style_with_ollama(ov_sheet, model=ollama_model_to_use)
                if ai_style:
                    detected_style, style_reason = ai_style
    else:
        detected_style = config.style  # type: ignore[assignment]
        style_reason = f"Estilo selecionado manualmente: {PRESETS[detected_style].label}."

    # 6. Heuristic classification (always runs cleanly)
    emit(0.75, "Classificando trechos", f"Avaliando {total_segs} trechos no perfil {PRESETS[detected_style].label}...")
    segments: list[Segment] = []
    for idx, (s, e, _) in enumerate(raw_segments):
        m = metrics_list[idx]
        nm = norm_list[idx]
        score, grade, reason, tags = score_segment_heuristic(
            metrics=m,
            norm_metrics=nm,
            style=detected_style,
            grade_a_threshold=config.grade_a_threshold,
            grade_b_threshold=config.grade_b_threshold,
        )
        segments.append(
            Segment(
                id=f"seg_{idx + 1:03d}",
                index=idx + 1,
                start=round(s, 3),
                end=round(e, 3),
                duration=round(e - s, 3),
                grade=grade,
                auto_grade=grade,
                score=score,
                reason=reason,
                tags=tags,
                thumbnails=seg_thumbs[idx],
                contact_sheet=seg_sheets[idx],
                metrics=m,
                ai_used=False,
            )
        )

    # 7. Optional local Ollama Vision refinement
    if config.mode == "ollama" and ollama_model_to_use:
        # Rank candidates by heuristic score if there are more segments than ollama_max_segments
        target_indices = list(range(len(segments)))
        if len(target_indices) > config.ollama_max_segments:
            target_indices = sorted(
                target_indices,
                key=lambda i: segments[i].score,
                reverse=True,
            )[: config.ollama_max_segments]

        total_ai = max(1, len(target_indices))
        for step_i, seg_i in enumerate(target_indices):
            seg = segments[seg_i]
            if not seg.contact_sheet:
                continue
            emit(
                0.76 + (step_i / total_ai) * 0.22,
                f"IA Local ({ollama_model_to_use})",
                f"Refinando trecho {step_i + 1}/{total_ai} ({seg.id})...",
            )
            ai_res = classify_segment_with_ollama(
                contact_sheet_path=tdir / seg.contact_sheet,
                style=detected_style,
                start=seg.start,
                end=seg.end,
                metrics=seg.metrics,
                heuristic_score=seg.score,
                model=ollama_model_to_use,
                custom_instructions=config.custom_instructions,
            )
            if ai_res:
                seg.grade = ai_res["grade"]
                seg.auto_grade = ai_res["grade"]
                # Blend AI score (70%) + objective signal score (30%) for consistency
                seg.score = round(0.70 * ai_res["score"] + 0.30 * seg.score, 1)
                seg.reason = ai_res["reason"]
                merged_tags = list(dict.fromkeys(ai_res["tags"] + seg.tags))[:5]
                seg.tags = merged_tags
                seg.ai_used = True
                seg.ai_model = ollama_model_to_use

    counts = {
        "A": sum(1 for s in segments if s.grade == "A"),
        "B": sum(1 for s in segments if s.grade == "B"),
        "C": sum(1 for s in segments if s.grade == "C"),
    }

    analysis = AnalysisResult(
        project_id=project_id,
        analyzed_at=utc_now_iso(),
        requested_style=config.style,
        detected_style=detected_style,
        style_detection_reason=style_reason,
        config=config,
        used_cached_signals=used_cache,
        waveform=audio_sig.get("waveform", []),
        waveform_duration=float(audio_sig.get("duration", project.video.duration)),
        segments=segments,
        counts=counts,
    )
    save_analysis(project_id, analysis)

    # Seed selection.json with Grade A clips only if user has no saved selection yet
    existing_sel = load_selection(project_id)
    if not existing_sel.items:
        seed_items = [
            SelectionItem(
                segment_id=s.id,
                start=s.start,
                end=s.end,
                grade=s.grade,
            )
            for s in segments
            if s.grade == "A"
        ]
        # If no Grade A clips, seed top 3 highest-scoring clips so the queue isn't empty
        if not seed_items and segments:
            top = sorted(segments, key=lambda s: s.score, reverse=True)[:3]
            top.sort(key=lambda s: s.start)
            seed_items = [
                SelectionItem(segment_id=s.id, start=s.start, end=s.end, grade=s.grade)
                for s in top
            ]
        save_selection(project_id, SelectionPayload(items=seed_items))

    if ollama_model_to_use and config.unload_ollama_after:
        emit(0.99, "Liberando VRAM", f"Descarregando modelo {ollama_model_to_use} da VRAM...")
        try:
            from .vram_manager import unload_ollama_model

            unload_ollama_model(ollama_model_to_use)
        except Exception:
            pass

    emit(1.0, "Concluído", f"{len(segments)} trechos classificados (A: {counts['A']}, B: {counts['B']}, C: {counts['C']}).")
    return analysis
