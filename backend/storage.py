from __future__ import annotations

import json
import re
import shutil
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from .config import PROJECTS_DIR, ensure_workspace_dirs
from .models import (
    AnalysisResult,
    ExportRecord,
    ProjectRecord,
    SelectionPayload,
    TranscriptResult,
    VideoMetadata,
)

_LOCK = threading.RLock()


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _slugify(name: str) -> str:
    clean = re.sub(r"[^a-zA-Z0-9_-]+", "_", name.strip()).strip("_").lower()
    return clean[:40] or "video"


def project_dir(project_id: str) -> Path:
    return PROJECTS_DIR / project_id


def thumbs_dir(project_id: str) -> Path:
    return project_dir(project_id) / "thumbs"


def exports_dir(project_id: str) -> Path:
    return project_dir(project_id) / "exports"


def transcript_srt_path(project_id: str) -> Path:
    return project_dir(project_id) / "transcript.srt"


def _atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def create_project(video: VideoMetadata, name: Optional[str] = None) -> ProjectRecord:
    ensure_workspace_dirs()
    display_name = (name or Path(video.filename).stem).strip() or "Projeto"
    project_id = f"{_slugify(display_name)}_{uuid.uuid4().hex[:6]}"
    now = utc_now_iso()

    record = ProjectRecord(
        id=project_id,
        name=display_name,
        created_at=now,
        updated_at=now,
        video=video,
    )
    with _LOCK:
        pdir = project_dir(project_id)
        pdir.mkdir(parents=True, exist_ok=True)
        thumbs_dir(project_id).mkdir(parents=True, exist_ok=True)
        exports_dir(project_id).mkdir(parents=True, exist_ok=True)
        _atomic_write_json(pdir / "project.json", record.model_dump())
    return record


def get_project(project_id: str) -> Optional[ProjectRecord]:
    pfile = project_dir(project_id) / "project.json"
    if not pfile.exists():
        return None
    with _LOCK:
        try:
            data = json.loads(pfile.read_text(encoding="utf-8"))
            record = ProjectRecord.model_validate(data)
        except Exception:
            return None
        record.has_signals_cache = (project_dir(project_id) / "signals.json").exists()
        record.has_analysis = (project_dir(project_id) / "analysis.json").exists()
        record.has_transcript = (project_dir(project_id) / "transcript.json").exists()
        sel = load_selection(project_id)
        record.selected_count = len(sel.items)
        return record


def save_project(record: ProjectRecord) -> ProjectRecord:
    record.updated_at = utc_now_iso()
    with _LOCK:
        _atomic_write_json(project_dir(record.id) / "project.json", record.model_dump())
    return record


def list_projects() -> list[ProjectRecord]:
    ensure_workspace_dirs()
    projects: list[ProjectRecord] = []
    with _LOCK:
        if not PROJECTS_DIR.exists():
            return []
        for entry in PROJECTS_DIR.iterdir():
            if entry.is_dir() and (entry / "project.json").exists():
                rec = get_project(entry.name)
                if rec:
                    projects.append(rec)
    projects.sort(key=lambda r: r.updated_at, reverse=True)
    return projects


def delete_project(project_id: str) -> bool:
    pdir = project_dir(project_id)
    if not pdir.exists():
        return False
    with _LOCK:
        shutil.rmtree(pdir, ignore_errors=True)
    return True


def load_signals(project_id: str) -> Optional[dict[str, Any]]:
    sfile = project_dir(project_id) / "signals.json"
    if not sfile.exists():
        return None
    with _LOCK:
        try:
            return json.loads(sfile.read_text(encoding="utf-8"))
        except Exception:
            return None


def save_signals(project_id: str, signals: dict[str, Any]) -> None:
    with _LOCK:
        _atomic_write_json(project_dir(project_id) / "signals.json", signals)


def load_analysis(project_id: str) -> Optional[AnalysisResult]:
    afile = project_dir(project_id) / "analysis.json"
    if not afile.exists():
        return None
    with _LOCK:
        try:
            data = json.loads(afile.read_text(encoding="utf-8"))
            return AnalysisResult.model_validate(data)
        except Exception:
            return None


def save_analysis(project_id: str, analysis: AnalysisResult) -> None:
    with _LOCK:
        _atomic_write_json(project_dir(project_id) / "analysis.json", analysis.model_dump())
        rec = get_project(project_id)
        if rec:
            rec.has_analysis = True
            rec.has_signals_cache = (project_dir(project_id) / "signals.json").exists()
            rec.detected_style = analysis.detected_style
            rec.grade_counts = analysis.counts
            save_project(rec)


def load_selection(project_id: str) -> SelectionPayload:
    sfile = project_dir(project_id) / "selection.json"
    if not sfile.exists():
        return SelectionPayload(items=[])
    with _LOCK:
        try:
            data = json.loads(sfile.read_text(encoding="utf-8"))
            return SelectionPayload.model_validate(data)
        except Exception:
            return SelectionPayload(items=[])


def save_selection(project_id: str, payload: SelectionPayload) -> SelectionPayload:
    with _LOCK:
        _atomic_write_json(project_dir(project_id) / "selection.json", payload.model_dump())
        rec = get_project(project_id)
        if rec:
            rec.selected_count = len(payload.items)
            save_project(rec)
    return payload


def append_export_record(project_id: str, export_record: ExportRecord) -> None:
    with _LOCK:
        rec = get_project(project_id)
        if not rec:
            return
        rec.exports.insert(0, export_record)
        rec.exports = rec.exports[:30]
        save_project(rec)


def load_transcript(project_id: str) -> Optional[TranscriptResult]:
    tfile = project_dir(project_id) / "transcript.json"
    if not tfile.exists():
        return None
    with _LOCK:
        try:
            data = json.loads(tfile.read_text(encoding="utf-8"))
            return TranscriptResult.model_validate(data)
        except Exception:
            return None


def save_transcript(project_id: str, transcript: TranscriptResult) -> TranscriptResult:
    with _LOCK:
        _atomic_write_json(project_dir(project_id) / "transcript.json", transcript.model_dump())
        rec = get_project(project_id)
        if rec:
            rec.has_transcript = True
            rec.transcript_language = transcript.detected_language
            save_project(rec)
    return transcript

