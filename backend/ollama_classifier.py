from __future__ import annotations

import base64
import json
import re
from pathlib import Path
from typing import Any, Optional

import httpx

from .config import OLLAMA_BASE_URL, RECOMMENDED_VISION_MODELS, VISION_MODEL_HINTS
from .models import ConcreteStyle, Grade, SegmentMetrics
from .presets import PRESETS


def _is_vision_model(name: str) -> bool:
    low = name.lower()
    return any(hint in low for hint in VISION_MODEL_HINTS)


def get_ollama_status(base_url: str = OLLAMA_BASE_URL) -> dict[str, Any]:
    """Check if local Ollama server is reachable and list installed models."""
    try:
        with httpx.Client(timeout=2.5) as client:
            resp = client.get(f"{base_url}/api/tags")
            resp.raise_for_status()
            data = resp.json()
    except Exception as exc:
        return {
            "available": False,
            "base_url": base_url,
            "models": [],
            "vision_models": [],
            "recommended_model": RECOMMENDED_VISION_MODELS[0],
            "error": str(exc),
        }

    models = [m.get("name", "") for m in data.get("models", []) if m.get("name")]
    vision_models = [m for m in models if _is_vision_model(m)]

    # Prefer recommended ordering when multiple vision models exist
    selected_default = None
    for rec in RECOMMENDED_VISION_MODELS:
        for vm in vision_models:
            if vm.startswith(rec.split(":")[0]):
                selected_default = vm
                break
        if selected_default:
            break
    if not selected_default and vision_models:
        selected_default = vision_models[0]

    return {
        "available": True,
        "base_url": base_url,
        "models": models,
        "vision_models": vision_models,
        "recommended_model": selected_default or RECOMMENDED_VISION_MODELS[0],
        "error": None,
    }


def _extract_json_object(raw_text: str) -> Optional[dict[str, Any]]:
    text = raw_text.strip()
    if not text:
        return None
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if match:
        try:
            parsed = json.loads(match.group(0))
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            return None
    return None


def classify_segment_with_ollama(
    contact_sheet_path: Path,
    style: ConcreteStyle,
    start: float,
    end: float,
    metrics: SegmentMetrics,
    heuristic_score: float,
    model: str,
    custom_instructions: str = "",
    base_url: str = OLLAMA_BASE_URL,
) -> Optional[dict[str, Any]]:
    """
    Send a compact 2x2 contact sheet + audio/visual metrics to local Ollama Vision.
    Returns dict with grade, score, reason, tags (or None on error).
    """
    if not contact_sheet_path.exists():
        return None

    img_b64 = base64.b64encode(contact_sheet_path.read_bytes()).decode("ascii")
    preset = PRESETS[style]

    extra = (
        f"\nInstruções adicionais do usuário: {custom_instructions.strip()}"
        if custom_instructions.strip()
        else ""
    )

    prompt = (
        f"Você é um editor de vídeo experiente selecionando os melhores trechos para um videoclipe.\n"
        f"A imagem mostra 4 frames em ordem cronológica (esquerda->direita, cima->baixo) "
        f"do trecho de {start:.1f}s até {end:.1f}s (duração {end - start:.1f}s).\n"
        f"{preset.ai_criteria}{extra}\n\n"
        f"Sinais medidos automaticamente neste trecho:\n"
        f"- Energia de áudio (0-1): {metrics.audio_energy:.2f} | Pico áudio: {metrics.audio_peak:.2f}\n"
        f"- Fala detectada (0-1): {metrics.speech_ratio:.2f} | Silêncio (0-1): {metrics.silence_ratio:.2f}\n"
        f"- Nitidez (0-1): {metrics.sharpness:.2f} | Movimento (0-1): {metrics.motion:.2f} | Exposição (0-1): {metrics.exposure:.2f}\n"
        f"- Pontuação técnica inicial: {heuristic_score:.0f}/100\n\n"
        f"Classifique este trecho como:\n"
        f'- "A": Excelente, trecho destaque obrigatório no videoclipe.\n'
        f'- "B": Bom, útil como apoio ou transição.\n'
        f'- "C": Fraco, desfocado, parado/vazio ou descartável.\n\n'
        f"Responda EXCLUSIVAMENTE em JSON válido com este formato:\n"
        f'{{"grade": "A"|"B"|"C", "score": 0-100, "reason": "justificativa curta em português (máx 18 palavras)", "tags": ["tag1", "tag2"]}}'
    )

    payload = {
        "model": model,
        "stream": False,
        "format": "json",
        "options": {"temperature": 0.2},
        "messages": [
            {
                "role": "user",
                "content": prompt,
                "images": [img_b64],
            }
        ],
    }

    try:
        with httpx.Client(timeout=90.0) as client:
            resp = client.post(f"{base_url}/api/chat", json=payload)
            resp.raise_for_status()
            data = resp.json()
    except Exception:
        return None

    content = data.get("message", {}).get("content", "")
    parsed = _extract_json_object(content)
    if not parsed:
        return None

    raw_grade = str(parsed.get("grade", "")).strip().upper()
    if raw_grade not in ("A", "B", "C"):
        return None
    grade: Grade = raw_grade  # type: ignore[assignment]

    try:
        score = float(parsed.get("score", heuristic_score))
    except (TypeError, ValueError):
        score = heuristic_score
    score = round(max(0.0, min(100.0, score)), 1)

    reason = str(parsed.get("reason", "")).strip() or f"Classificado como {grade} pela IA local."
    raw_tags = parsed.get("tags", [])
    tags = [str(t).strip().lower()[:24] for t in raw_tags if str(t).strip()][:4] if isinstance(raw_tags, list) else []

    return {
        "grade": grade,
        "score": score,
        "reason": reason,
        "tags": tags,
    }


def detect_style_with_ollama(
    overview_sheet_path: Path,
    model: str,
    base_url: str = OLLAMA_BASE_URL,
) -> Optional[tuple[ConcreteStyle, str]]:
    """Ask local Vision AI to identify the video style from 4 overview frames."""
    if not overview_sheet_path.exists():
        return None

    img_b64 = base64.b64encode(overview_sheet_path.read_bytes()).decode("ascii")
    prompt = (
        "Olhe estes 4 frames espalhados ao longo de um vídeo e classifique o estilo principal em UMA das opções:\n"
        '- "travel" (viagem, paisagens, passeios, turismo)\n'
        '- "vlog" (pessoa falando para a câmera, dia a dia, entrevista)\n'
        '- "gameplay" (jogo de videogame/PC na tela)\n'
        '- "sports_action" (esportes, manobras, corrida, ação física intensa)\n\n'
        'Responda exclusivamente em JSON: {"style": "travel"|"vlog"|"gameplay"|"sports_action", "reason": "motivo curto em português"}'
    )
    payload = {
        "model": model,
        "stream": False,
        "format": "json",
        "options": {"temperature": 0.1},
        "messages": [{"role": "user", "content": prompt, "images": [img_b64]}],
    }

    try:
        with httpx.Client(timeout=45.0) as client:
            resp = client.post(f"{base_url}/api/chat", json=payload)
            resp.raise_for_status()
            content = resp.json().get("message", {}).get("content", "")
    except Exception:
        return None

    parsed = _extract_json_object(content)
    if not parsed:
        return None

    st = str(parsed.get("style", "")).strip().lower()
    if st in ("travel", "vlog", "gameplay", "sports_action"):
        reason = str(parsed.get("reason", "Estilo identificado visualmente pela IA local.")).strip()
        return st, reason  # type: ignore[return-value]
    return None
