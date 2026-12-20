from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .models import ConcreteStyle, Grade, SegmentMetrics, VideoStyle


@dataclass(frozen=True)
class StylePreset:
    id: ConcreteStyle
    label: str
    short_description: str
    ideal_motion_min: float
    ideal_motion_max: float
    weights: dict[str, float]
    ai_criteria: str


PRESETS: dict[ConcreteStyle, StylePreset] = {
    "travel": StylePreset(
        id="travel",
        label="Viagem & Paisagens",
        short_description="Prioriza nitidez, cor vibrante, boa exposição e planos estáveis ou panorâmicas suaves.",
        ideal_motion_min=0.05,
        ideal_motion_max=0.45,
        weights={
            "sharpness": 0.28,
            "exposure": 0.20,
            "colorfulness": 0.22,
            "motion_fit": 0.14,
            "audio_energy": 0.05,
            "audio_onset": 0.03,
            "speech_ratio": 0.02,
            "face_ratio": 0.06,
        },
        ai_criteria=(
            "Estilo VIAGEM: valorize paisagens bonitas, boa composição, nitidez, iluminação agradável, "
            "câmera estável ou panorâmica suave, e momentos memoráveis. Penalize câmera apontando para o chão, "
            "borrão forte, dedos na lente ou trechos monótonos/repetitivos."
        ),
    ),
    "vlog": StylePreset(
        id="vlog",
        label="Vlog & Fala",
        short_description="Prioriza voz clara, presença de rosto/expressão, boa luz e elimina silêncios mortos.",
        ideal_motion_min=0.03,
        ideal_motion_max=0.35,
        weights={
            "speech_ratio": 0.30,
            "audio_energy": 0.16,
            "face_ratio": 0.18,
            "sharpness": 0.14,
            "exposure": 0.12,
            "motion_fit": 0.06,
            "colorfulness": 0.02,
            "audio_onset": 0.02,
        },
        ai_criteria=(
            "Estilo VLOG: valorize trechos com pessoa bem enquadrada e expressiva falando para a câmera, "
            "boa iluminação no rosto, boa nitidez e áudio com fala ativa. Penalize pausas longas/silêncios, "
            "ajustes de câmera, olhando para baixo ou desfoque."
        ),
    ),
    "gameplay": StylePreset(
        id="gameplay",
        label="Gameplay",
        short_description="Prioriza picos de áudio (reações/efeitos), ação intensa na tela e alto dinamismo visual.",
        ideal_motion_min=0.35,
        ideal_motion_max=1.0,
        weights={
            "audio_peak": 0.24,
            "audio_onset": 0.18,
            "motion_fit": 0.24,
            "audio_energy": 0.14,
            "colorfulness": 0.08,
            "sharpness": 0.06,
            "exposure": 0.04,
            "speech_ratio": 0.02,
        },
        ai_criteria=(
            "Estilo GAMEPLAY: valorize jogadas de impacto, combate/ação intensa, efeitos visuais marcantes, "
            "picos de áudio ou reações animadas. Penalize telas de loading, menus parados, inventário ou "
            "caminhada longa sem ação."
        ),
    ),
    "sports_action": StylePreset(
        id="sports_action",
        label="Esportes & Ação",
        short_description="Prioriza picos de movimento, impacto sonoro, boa nitidez durante a ação e ritmo alto.",
        ideal_motion_min=0.30,
        ideal_motion_max=0.95,
        weights={
            "motion_fit": 0.28,
            "audio_peak": 0.20,
            "audio_onset": 0.16,
            "sharpness": 0.14,
            "exposure": 0.08,
            "audio_energy": 0.08,
            "colorfulness": 0.06,
        },
        ai_criteria=(
            "Estilo ESPORTES/AÇÃO: valorize manobras, velocidade, impacto, lances decisivos, reação da torcida "
            "ou picos sonoros com o assunto visível. Penalize momentos parados, espera entre jogadas, "
            "câmera totalmente tremida/borrada sem sujeito identificável."
        ),
    ),
}


def list_presets_payload() -> list[dict[str, Any]]:
    """Return frontend-friendly metadata for all presets including Auto."""
    items: list[dict[str, Any]] = [
        {
            "id": "auto",
            "label": "Automático (Detectar estilo)",
            "short_description": "Analisa fala, movimento, cortes e dinâmica de áudio para escolher o melhor perfil.",
        }
    ]
    for preset in PRESETS.values():
        items.append(
            {
                "id": preset.id,
                "label": preset.label,
                "short_description": preset.short_description,
            }
        )
    return items


def detect_video_style(global_stats: dict[str, float]) -> tuple[ConcreteStyle, str]:
    """Infer the most likely video style from aggregate audio/visual statistics."""
    speech = global_stats.get("speech_ratio", 0.0)
    face = global_stats.get("face_ratio", 0.0)
    motion = global_stats.get("motion_mean", 0.0)
    motion_p90 = global_stats.get("motion_p90", 0.0)
    audio_peak_rate = global_stats.get("audio_peak_rate", 0.0)
    colorfulness = global_stats.get("colorfulness_mean", 0.0)
    edge_density = global_stats.get("hud_edge_stability", 0.0)

    # Strong voice + face presence -> Vlog
    if speech >= 0.42 and (face >= 0.12 or motion < 0.25):
        return (
            "vlog",
            f"Alta presença de fala ({int(speech * 100)}%) e enquadramento estável/rosto detectado.",
        )

    # High motion or intense audio bursts -> Gameplay vs Sports/Action
    if motion_p90 >= 0.35 or (motion >= 0.20 and audio_peak_rate >= 0.25):
        if edge_density >= 0.48 and colorfulness >= 0.35:
            return (
                "gameplay",
                "Alto dinamismo visual com elementos gráficos/HUD consistentes e picos de áudio.",
            )
        return (
            "sports_action",
            "Alta intensidade de movimento e picos de energia no áudio.",
        )

    # Moderate speech without heavy action -> Vlog
    if speech >= 0.55:
        return (
            "vlog",
            f"Fala contínua predominante ({int(speech * 100)}% do vídeo).",
        )

    # Default scenic/balanced -> Travel
    return (
        "travel",
        "Ritmo visual equilibrado, baixa fala contínua e variação de cenas típica de viagem/paisagem.",
    )


def _motion_fit(motion_norm: float, preset: StylePreset) -> float:
    """Return how well normalized motion [0..1] matches the preset's sweet spot."""
    lo, hi = preset.ideal_motion_min, preset.ideal_motion_max
    if lo <= motion_norm <= hi:
        return 1.0
    if motion_norm < lo:
        return max(0.0, 1.0 - (lo - motion_norm) / max(lo, 0.25))
    return max(0.0, 1.0 - (motion_norm - hi) / max(1.0 - hi, 0.25))


def score_segment_heuristic(
    metrics: SegmentMetrics,
    norm_metrics: dict[str, float],
    style: ConcreteStyle,
    grade_a_threshold: float,
    grade_b_threshold: float,
) -> tuple[float, Grade, str, list[str]]:
    """Compute a 0-100 score, A/B/C grade, Portuguese explanation, and tags."""
    preset = PRESETS[style]
    motion_fit = _motion_fit(norm_metrics.get("motion", 0.5), preset)

    feature_values = {
        "sharpness": norm_metrics.get("sharpness", 0.5),
        "exposure": norm_metrics.get("exposure", 0.5),
        "colorfulness": norm_metrics.get("colorfulness", 0.5),
        "motion_fit": motion_fit,
        "audio_energy": norm_metrics.get("audio_energy", 0.5),
        "audio_peak": norm_metrics.get("audio_peak", 0.5),
        "audio_onset": norm_metrics.get("audio_onset", 0.5),
        "speech_ratio": metrics.speech_ratio,
        "face_ratio": metrics.face_ratio,
    }

    weighted_sum = 0.0
    total_w = 0.0
    for key, w in preset.weights.items():
        weighted_sum += feature_values.get(key, 0.5) * w
        total_w += w

    base_score = (weighted_sum / max(total_w, 1e-6)) * 100.0

    # Absolute sanity penalties so truly unusable clips stay C
    penalties: list[str] = []
    if metrics.exposure < 0.22:
        base_score -= 22.0
        penalties.append("imagem muito escura ou estourada")
    if metrics.sharpness < 0.14:
        base_score -= 18.0
        penalties.append("forte desfoque/tremor")
    if style == "vlog" and metrics.silence_ratio > 0.72:
        base_score -= 22.0
        penalties.append("muito silêncio")
    elif metrics.silence_ratio > 0.90 and style in ("gameplay", "sports_action"):
        base_score -= 10.0
        penalties.append("áudio quase mudo")

    score = round(max(0.0, min(100.0, base_score)), 1)

    if score >= grade_a_threshold:
        grade: Grade = "A"
    elif score >= grade_b_threshold:
        grade = "B"
    else:
        grade = "C"

    # Build human-readable Portuguese tags and reason
    tags: list[str] = []
    highlights: list[str] = []

    if norm_metrics.get("sharpness", 0.0) >= 0.72 and metrics.sharpness >= 0.35:
        tags.append("nítido")
        highlights.append("ótima nitidez")
    if norm_metrics.get("colorfulness", 0.0) >= 0.72:
        tags.append("cores vivas")
        highlights.append("cores vibrantes")
    if norm_metrics.get("audio_peak", 0.0) >= 0.75:
        tags.append("pico de áudio")
        highlights.append("pico de energia no áudio")
    if metrics.speech_ratio >= 0.55:
        tags.append("fala ativa")
        highlights.append("fala clara/ativa")
    if metrics.face_ratio >= 0.25:
        tags.append("rosto")
        highlights.append("rosto bem visível")
    if norm_metrics.get("motion", 0.0) >= 0.72:
        tags.append("muita ação")
        highlights.append("alto movimento")
    elif norm_metrics.get("motion", 0.0) <= 0.25 and style in ("travel", "vlog"):
        tags.append("estável")
        highlights.append("enquadramento estável")
    if metrics.silence_ratio >= 0.65:
        tags.append("silencioso")
    if metrics.exposure < 0.25:
        tags.append("luz ruim")
    if metrics.sharpness < 0.18:
        tags.append("borrado")

    if penalties:
        reason = f"Penalizado por {', '.join(penalties)}"
        if highlights:
            reason += f"; pontos positivos: {', '.join(highlights[:2])}."
        else:
            reason += "."
    elif highlights:
        reason = f"Destaque em {', '.join(highlights[:3])} ({preset.label})."
    else:
        reason = f"Trecho regular para o perfil {preset.label}."

    return score, grade, reason, tags[:4]
