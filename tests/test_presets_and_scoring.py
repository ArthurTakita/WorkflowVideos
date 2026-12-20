from __future__ import annotations

from backend.models import SegmentMetrics
from backend.ollama_classifier import _extract_json_object
from backend.presets import detect_video_style, score_segment_heuristic


def test_detect_video_style_branches():
    style, _ = detect_video_style({"speech_ratio": 0.65, "face_ratio": 0.30, "motion_mean": 0.12})
    assert style == "vlog"

    style, _ = detect_video_style(
        {"speech_ratio": 0.10, "motion_p90": 0.55, "motion_mean": 0.35, "hud_edge_stability": 0.62, "colorfulness_mean": 0.5}
    )
    assert style == "gameplay"

    style, _ = detect_video_style(
        {"speech_ratio": 0.08, "motion_p90": 0.52, "motion_mean": 0.30, "hud_edge_stability": 0.15, "colorfulness_mean": 0.4}
    )
    assert style == "sports_action"

    style, _ = detect_video_style(
        {"speech_ratio": 0.10, "motion_p90": 0.18, "motion_mean": 0.10, "colorfulness_mean": 0.6}
    )
    assert style == "travel"


def test_heuristic_scoring_distinguishes_good_and_bad_clips():
    good = SegmentMetrics(
        audio_energy=0.75,
        audio_peak=0.82,
        audio_onset=0.60,
        speech_ratio=0.30,
        silence_ratio=0.10,
        sharpness=0.88,
        motion=0.22,
        exposure=0.92,
        colorfulness=0.85,
        face_ratio=0.40,
    )
    good_norm = {
        "sharpness": 0.90,
        "exposure": 0.92,
        "colorfulness": 0.88,
        "motion": 0.25,
        "audio_energy": 0.78,
        "audio_peak": 0.82,
        "audio_onset": 0.65,
    }
    score_good, grade_good, _, tags_good = score_segment_heuristic(good, good_norm, "travel", 70.0, 45.0)
    assert grade_good == "A"
    assert score_good >= 70.0
    assert len(tags_good) >= 1

    bad = SegmentMetrics(
        audio_energy=0.02,
        audio_peak=0.04,
        audio_onset=0.01,
        speech_ratio=0.0,
        silence_ratio=0.98,
        sharpness=0.08,
        motion=0.90,
        exposure=0.10,
        colorfulness=0.05,
        face_ratio=0.0,
    )
    bad_norm = {
        "sharpness": 0.08,
        "exposure": 0.10,
        "colorfulness": 0.05,
        "motion": 0.90,
        "audio_energy": 0.02,
        "audio_peak": 0.04,
        "audio_onset": 0.01,
    }
    score_bad, grade_bad, reason_bad, _ = score_segment_heuristic(bad, bad_norm, "travel", 70.0, 45.0)
    assert grade_bad == "C"
    assert score_bad < 45.0
    assert "Penalizado" in reason_bad


def test_ollama_json_extractor():
    assert _extract_json_object('{"grade":"A","score":91}') == {"grade": "A", "score": 91}
    wrapped = '```json\n{"grade": "B", "score": 64, "reason": "Bom", "tags": ["paisagem"]}\n```'
    parsed = _extract_json_object(wrapped)
    assert parsed is not None
    assert parsed["grade"] == "B"


def test_flow2_form_has_no_hidden_step_mismatch():
    from pathlib import Path
    html = (Path(__file__).resolve().parent.parent / "frontend" / "index.html").read_text(encoding="utf-8")
    assert 'id="flow2-form" class="form-stack" novalidate' in html
    assert 'id="f2-crossfade-sec" type="number" step="0.05" min="0.1" max="1.5" value="0.35"' in html

