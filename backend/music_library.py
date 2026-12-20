from __future__ import annotations

import json
import re
import threading
import time
import urllib.parse
import uuid
from pathlib import Path
from typing import Any, Optional

import httpx

from .config import AUDIO_EXTENSIONS, MUSIC_DIR, ensure_workspace_dirs
from .ffmpeg_utils import find_ffprobe
from .storage import utc_now_iso

import subprocess

_LIB_LOCK = threading.RLock()
_INCOMPETECH_CACHE_TTL = 24 * 3600

# Curated verified royalty-free tracks (Kevin MacLeod / Incompetech CC BY 4.0 + Internet Archive)
CURATED_TRACKS: list[dict[str, Any]] = [
    {
        "id": "cur_carefree",
        "title": "Carefree",
        "artist": "Kevin MacLeod",
        "styles": ["travel", "vlog"],
        "mood": "Alegre · Leve · Viagem",
        "bpm": 122,
        "duration_label": "03:25",
        "license": "CC BY 4.0 (Royalty-Free)",
        "source": "incompetech",
        "url": "https://incompetech.com/music/royalty-free/mp3-royaltyfree/Carefree.mp3",
        "attribution": 'Music: "Carefree" by Kevin MacLeod (incompetech.com) — Licensed under CC BY 4.0',
    },
    {
        "id": "cur_local_forecast",
        "title": "Local Forecast - Elevator",
        "artist": "Kevin MacLeod",
        "styles": ["travel", "vlog"],
        "mood": "Suave · Bossa · Paisagem",
        "bpm": 110,
        "duration_label": "03:09",
        "license": "CC BY 4.0 (Royalty-Free)",
        "source": "incompetech",
        "url": "https://incompetech.com/music/royalty-free/mp3-royaltyfree/Local%20Forecast%20-%20Elevator.mp3",
        "attribution": 'Music: "Local Forecast - Elevator" by Kevin MacLeod (incompetech.com) — Licensed under CC BY 4.0',
    },
    {
        "id": "cur_inspired",
        "title": "Inspired",
        "artist": "Kevin MacLeod",
        "styles": ["travel", "vlog"],
        "mood": "Inspirador · Cinemático · Positivo",
        "bpm": 120,
        "duration_label": "03:54",
        "license": "CC BY 4.0 (Royalty-Free)",
        "source": "incompetech",
        "url": "https://incompetech.com/music/royalty-free/mp3-royaltyfree/Inspired.mp3",
        "attribution": 'Music: "Inspired" by Kevin MacLeod (incompetech.com) — Licensed under CC BY 4.0',
    },
    {
        "id": "cur_wallpaper",
        "title": "Wallpaper",
        "artist": "Kevin MacLeod",
        "styles": ["vlog", "travel"],
        "mood": "Vlog · Fundo suave · Dinâmico",
        "bpm": 128,
        "duration_label": "03:39",
        "license": "CC BY 4.0 (Royalty-Free)",
        "source": "incompetech",
        "url": "https://incompetech.com/music/royalty-free/mp3-royaltyfree/Wallpaper.mp3",
        "attribution": 'Music: "Wallpaper" by Kevin MacLeod (incompetech.com) — Licensed under CC BY 4.0',
    },
    {
        "id": "cur_acid_trumpet",
        "title": "Acid Trumpet",
        "artist": "Kevin MacLeod",
        "styles": ["vlog", "travel"],
        "mood": "Groove · Urbano · Descontraído",
        "bpm": 116,
        "duration_label": "03:17",
        "license": "CC BY 4.0 (Royalty-Free)",
        "source": "incompetech",
        "url": "https://incompetech.com/music/royalty-free/mp3-royaltyfree/Acid%20Trumpet.mp3",
        "attribution": 'Music: "Acid Trumpet" by Kevin MacLeod (incompetech.com) — Licensed under CC BY 4.0',
    },
    {
        "id": "cur_cloud_dancer",
        "title": "Cloud Dancer",
        "artist": "Kevin MacLeod",
        "styles": ["gameplay", "sports_action"],
        "mood": "EDM · Energético · Moderno",
        "bpm": 130,
        "duration_label": "04:08",
        "license": "CC BY 4.0 (Royalty-Free)",
        "source": "incompetech",
        "url": "https://incompetech.com/music/royalty-free/mp3-royaltyfree/Cloud%20Dancer.mp3",
        "attribution": 'Music: "Cloud Dancer" by Kevin MacLeod (incompetech.com) — Licensed under CC BY 4.0',
    },
    {
        "id": "cur_voxel_revolution",
        "title": "Voxel Revolution",
        "artist": "Kevin MacLeod",
        "styles": ["gameplay", "sports_action"],
        "mood": "Synthwave · Gamer · Ritmo Alto",
        "bpm": 132,
        "duration_label": "02:02",
        "license": "CC BY 4.0 (Royalty-Free)",
        "source": "incompetech",
        "url": "https://incompetech.com/music/royalty-free/mp3-royaltyfree/Voxel%20Revolution.mp3",
        "attribution": 'Music: "Voxel Revolution" by Kevin MacLeod (incompetech.com) — Licensed under CC BY 4.0',
    },
    {
        "id": "cur_neon_laser",
        "title": "Neon Laser Horizon",
        "artist": "Kevin MacLeod",
        "styles": ["gameplay", "sports_action"],
        "mood": "Eletrônica · Ação · Intenso",
        "bpm": 128,
        "duration_label": "04:39",
        "license": "CC BY 4.0 (Royalty-Free)",
        "source": "incompetech",
        "url": "https://incompetech.com/music/royalty-free/mp3-royaltyfree/Neon%20Laser%20Horizon.mp3",
        "attribution": 'Music: "Neon Laser Horizon" by Kevin MacLeod (incompetech.com) — Licensed under CC BY 4.0',
    },
    {
        "id": "cur_take_a_chance",
        "title": "Take a Chance",
        "artist": "Kevin MacLeod",
        "styles": ["sports_action", "gameplay"],
        "mood": "Rock · Adrenalina · Esportes",
        "bpm": 140,
        "duration_label": "03:07",
        "license": "CC BY 4.0 (Royalty-Free)",
        "source": "incompetech",
        "url": "https://incompetech.com/music/royalty-free/mp3-royaltyfree/Take%20a%20Chance.mp3",
        "attribution": 'Music: "Take a Chance" by Kevin MacLeod (incompetech.com) — Licensed under CC BY 4.0',
    },
    {
        "id": "cur_equatorial_complex",
        "title": "Equatorial Complex",
        "artist": "Kevin MacLeod",
        "styles": ["travel", "vlog"],
        "mood": "Calmo · Lo-Fi · Pôr do Sol",
        "bpm": 96,
        "duration_label": "03:45",
        "license": "CC BY 4.0 (Royalty-Free)",
        "source": "incompetech",
        "url": "https://incompetech.com/music/royalty-free/mp3-royaltyfree/Equatorial%20Complex.mp3",
        "attribution": 'Music: "Equatorial Complex" by Kevin MacLeod (incompetech.com) — Licensed under CC BY 4.0',
    },
]

EXTERNAL_REPOSITORIES: list[dict[str, str]] = [
    {
        "name": "YouTube Audio Library",
        "url": "https://studio.youtube.com/channel/UC/music",
        "license": "100% seguro p/ YouTube",
        "description": "Biblioteca oficial gratuita do YouTube Studio.",
    },
    {
        "name": "Pixabay Music",
        "url": "https://pixabay.com/music/",
        "license": "Sem copyright (uso livre)",
        "description": "Milhares de trilhas modernas sem precisar dar crédito.",
    },
    {
        "name": "Incompetech (Kevin MacLeod)",
        "url": "https://incompetech.com/music/royalty-free/music.html",
        "license": "CC BY 4.0",
        "description": "Catálogo integrado diretamente na busca abaixo.",
    },
    {
        "name": "Internet Archive Audio",
        "url": "https://archive.org/details/audio_music",
        "license": "CC0 / Domínio Público",
        "description": "Repositório aberto integrado na busca abaixo.",
    },
    {
        "name": "Mixkit Free Music",
        "url": "https://mixkit.co/free-stock-music/",
        "license": "Gratuito p/ vídeos",
        "description": "Trilhas prontas para vlogs, viagens e reels.",
    },
]

STYLE_SEARCH_HINTS: dict[str, list[str]] = {
    "travel": ["bright", "uplifting", "relaxed", "acoustic", "calm", "summer"],
    "vlog": ["groove", "bouncy", "relaxed", "funk", "light", "bright"],
    "gameplay": ["action", "driving", "electronic", "intense", "epic", "synth"],
    "sports_action": ["driving", "action", "intense", "epic", "energetic", "rock"],
}


def _library_index_path() -> Path:
    ensure_workspace_dirs()
    return MUSIC_DIR / "library.json"


def _incompetech_cache_path() -> Path:
    ensure_workspace_dirs()
    return MUSIC_DIR / "_incompetech_cache.json"


def _safe_stem(name: str, fallback: str = "trilha") -> str:
    clean = re.sub(r"[^a-zA-Z0-9_-]+", "_", name.strip()).strip("_")
    return clean[:52] or fallback


def probe_audio_duration(audio_path: str | Path) -> float:
    """Read audio file duration in seconds via ffprobe."""
    ffprobe = find_ffprobe()
    if not ffprobe:
        return 0.0
    p = Path(audio_path)
    if not p.exists():
        return 0.0
    try:
        proc = subprocess.run(
            [
                ffprobe,
                "-v",
                "quiet",
                "-print_format",
                "json",
                "-show_format",
                str(p),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=10,
            check=False,
        )
        if proc.returncode != 0:
            return 0.0
        data = json.loads(proc.stdout or "{}")
        dur = data.get("format", {}).get("duration")
        return round(float(dur), 2) if dur is not None else 0.0
    except Exception:
        return 0.0


def _load_library_raw() -> list[dict[str, Any]]:
    idx_path = _library_index_path()
    if not idx_path.exists():
        return []
    try:
        data = json.loads(idx_path.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:
        return []


def _save_library_raw(items: list[dict[str, Any]]) -> None:
    idx_path = _library_index_path()
    tmp = idx_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(idx_path)


def list_local_tracks() -> list[dict[str, Any]]:
    """List saved/downloaded/registered local audio tracks and auto-discover files dropped in workspace/music."""
    ensure_workspace_dirs()
    with _LIB_LOCK:
        items = _load_library_raw()
        valid: list[dict[str, Any]] = []
        known_paths: set[str] = set()

        for it in items:
            p = Path(it.get("path", ""))
            if p.exists() and p.is_file():
                resolved = str(p.resolve())
                known_paths.add(resolved)
                it["path"] = resolved
                it["size_bytes"] = p.stat().st_size
                it["audio_url"] = f"/api/music/file/{it['id']}"
                valid.append(it)

        # Auto-discover audio files dropped directly in workspace/music/
        changed = len(valid) != len(items)
        for entry in MUSIC_DIR.iterdir():
            if not entry.is_file():
                continue
            if entry.name.startswith("_") or entry.suffix.lower() not in AUDIO_EXTENSIONS:
                continue
            resolved = str(entry.resolve())
            if resolved in known_paths:
                continue
            tid = f"loc_{uuid.uuid4().hex[:8]}"
            dur = probe_audio_duration(entry)
            new_item = {
                "id": tid,
                "title": entry.stem.replace("_", " "),
                "artist": "Local",
                "license": "Arquivo local",
                "source": "local",
                "attribution": "",
                "path": resolved,
                "filename": entry.name,
                "duration": dur,
                "size_bytes": entry.stat().st_size,
                "created_at": utc_now_iso(),
                "audio_url": f"/api/music/file/{tid}",
            }
            valid.insert(0, new_item)
            known_paths.add(resolved)
            changed = True

        if changed:
            _save_library_raw(valid)
        return valid


def get_local_track(track_id: str) -> Optional[dict[str, Any]]:
    for it in list_local_tracks():
        if it.get("id") == track_id:
            return it
    return None


def register_local_audio_file(audio_path: str, title: str = "") -> dict[str, Any]:
    """Register an audio file directly from disk without copying it."""
    p = Path(audio_path.strip().strip('"').strip("'")).expanduser().resolve()
    if not p.exists() or not p.is_file():
        raise FileNotFoundError(f"Arquivo de áudio não encontrado: {p}")
    if p.suffix.lower() not in AUDIO_EXTENSIONS:
        raise ValueError(f"Formato de áudio não suportado: {p.suffix}")

    with _LIB_LOCK:
        items = list_local_tracks()
        for existing in items:
            if existing.get("path") == str(p):
                return existing

        tid = f"loc_{uuid.uuid4().hex[:8]}"
        dur = probe_audio_duration(p)
        item = {
            "id": tid,
            "title": title.strip() or p.stem.replace("_", " "),
            "artist": "Arquivo do PC",
            "license": "Arquivo local",
            "source": "local_disk",
            "attribution": "",
            "path": str(p),
            "filename": p.name,
            "duration": dur,
            "size_bytes": p.stat().st_size,
            "created_at": utc_now_iso(),
            "audio_url": f"/api/music/file/{tid}",
        }
        items.insert(0, item)
        _save_library_raw(items)
        return item


def save_uploaded_audio(filename: str, content: bytes, title: str = "") -> dict[str, Any]:
    """Save an uploaded audio file into workspace/music/ and register it."""
    ensure_workspace_dirs()
    ext = Path(filename or "musica.mp3").suffix.lower() or ".mp3"
    if ext not in AUDIO_EXTENSIONS:
        raise ValueError(f"Formato de áudio não suportado: {ext}")

    stem = _safe_stem(title or Path(filename).stem, "trilha")
    tid = f"upl_{uuid.uuid4().hex[:8]}"
    dest = (MUSIC_DIR / f"{stem}_{tid[-4:]}{ext}").resolve()
    dest.write_bytes(content)

    dur = probe_audio_duration(dest)
    item = {
        "id": tid,
        "title": title.strip() or Path(filename).stem.replace("_", " "),
        "artist": "Upload manual",
        "license": "Arquivo local",
        "source": "upload",
        "attribution": "",
        "path": str(dest),
        "filename": dest.name,
        "duration": dur,
        "size_bytes": dest.stat().st_size,
        "created_at": utc_now_iso(),
        "audio_url": f"/api/music/file/{tid}",
    }
    with _LIB_LOCK:
        items = [it for it in list_local_tracks() if it.get("path") != str(dest)]
        items.insert(0, item)
        _save_library_raw(items)
    return item


def _resolve_archive_details_url(url: str) -> tuple[str, str]:
    """If user pastes an archive.org/details/<id> page URL, resolve it to its best MP3 download URL."""
    m = re.match(r"^https?://(?:www\.)?archive\.org/details/([^/?#]+)", url.strip())
    if not m:
        return url, ""
    identifier = m.group(1)
    with httpx.Client(timeout=15.0, follow_redirects=True) as client:
        resp = client.get(f"https://archive.org/metadata/{identifier}")
        resp.raise_for_status()
        meta = resp.json()
    files = meta.get("files", [])
    mp3s = [f for f in files if str(f.get("name", "")).lower().endswith(".mp3")]
    if not mp3s:
        raise ValueError(f"Nenhum arquivo MP3 encontrado no item Internet Archive '{identifier}'.")
    chosen = mp3s[0]["name"]
    resolved_title = str(meta.get("metadata", {}).get("title") or Path(chosen).stem)
    encoded_name = urllib.parse.quote(chosen)
    return f"https://archive.org/download/{identifier}/{encoded_name}", resolved_title


def download_track_from_url(
    url: str,
    title: str = "",
    artist: str = "",
    license_str: str = "Royalty-Free",
    source: str = "url",
    attribution: str = "",
) -> dict[str, Any]:
    """Download a royalty-free audio file from a direct URL (or archive.org details URL) into workspace/music/."""
    ensure_workspace_dirs()
    raw_url = url.strip()
    if not raw_url.startswith(("http://", "https://")):
        raise ValueError("Informe uma URL válida começando com http:// ou https://")

    resolved_url, archive_title = _resolve_archive_details_url(raw_url)
    display_title = title.strip() or archive_title

    # Reuse existing downloaded track if exact source URL was already downloaded
    with _LIB_LOCK:
        for existing in list_local_tracks():
            if existing.get("origin_url") == resolved_url and Path(existing["path"]).exists():
                return existing

    parsed = urllib.parse.urlparse(resolved_url)
    url_filename = urllib.parse.unquote(Path(parsed.path).name)
    ext = Path(url_filename).suffix.lower()
    if ext not in AUDIO_EXTENSIONS:
        ext = ".mp3"

    final_title = display_title or Path(url_filename).stem.replace("_", " ") or "Trilha Online"
    tid = f"web_{uuid.uuid4().hex[:8]}"
    dest = (MUSIC_DIR / f"{_safe_stem(final_title, 'trilha')}_{tid[-4:]}{ext}").resolve()

    max_bytes = 60 * 1024 * 1024  # 60 MB safety cap
    downloaded = 0
    with httpx.Client(timeout=45.0, follow_redirects=True, headers={"User-Agent": "WorkflowVideos/1.0"}) as client:
        with client.stream("GET", resolved_url) as resp:
            resp.raise_for_status()
            ctype = (resp.headers.get("content-type") or "").lower()
            if "text/html" in ctype:
                raise ValueError(
                    "O link informado retornou uma página HTML em vez de um arquivo de áudio direto (.mp3/.wav/.ogg)."
                )
            with dest.open("wb") as fh:
                for chunk in resp.iter_bytes(chunk_size=65536):
                    downloaded += len(chunk)
                    if downloaded > max_bytes:
                        fh.close()
                        dest.unlink(missing_ok=True)
                        raise ValueError("Arquivo de áudio excede o limite de 60 MB.")
                    fh.write(chunk)

    dur = probe_audio_duration(dest)
    if dest.stat().st_size < 1024:
        dest.unlink(missing_ok=True)
        raise ValueError("O arquivo baixado está vazio ou corrompido.")

    item = {
        "id": tid,
        "title": final_title,
        "artist": artist.strip() or "Online",
        "license": license_str or "Royalty-Free",
        "source": source or "url",
        "attribution": attribution.strip(),
        "origin_url": resolved_url,
        "path": str(dest),
        "filename": dest.name,
        "duration": dur,
        "size_bytes": dest.stat().st_size,
        "created_at": utc_now_iso(),
        "audio_url": f"/api/music/file/{tid}",
    }
    with _LIB_LOCK:
        items = [it for it in list_local_tracks() if it.get("path") != str(dest)]
        items.insert(0, item)
        _save_library_raw(items)
    return item


def delete_local_track(track_id: str) -> bool:
    with _LIB_LOCK:
        items = list_local_tracks()
        kept: list[dict[str, Any]] = []
        removed: Optional[dict[str, Any]] = None
        for it in items:
            if it.get("id") == track_id:
                removed = it
            else:
                kept.append(it)
        if not removed:
            return False
        _save_library_raw(kept)
        # Only delete files stored inside workspace/music (never touch user's external D:\ folders!)
        try:
            p = Path(removed["path"]).resolve()
            if MUSIC_DIR.resolve() in p.parents:
                p.unlink(missing_ok=True)
        except Exception:
            pass
        return True


def get_curated_suggestions(style: str = "all") -> list[dict[str, Any]]:
    """Return curated no-copyright/royalty-free tracks prioritized for the video style."""
    local_by_url = {it.get("origin_url"): it["id"] for it in list_local_tracks() if it.get("origin_url")}
    tracks = []
    for t in CURATED_TRACKS:
        score = 1 if (style and style != "all" and style in t["styles"]) else 0
        copy = dict(t)
        copy["recommended"] = bool(score)
        copy["local_track_id"] = local_by_url.get(t["url"])
        tracks.append((score, copy))
    tracks.sort(key=lambda pair: pair[0], reverse=True)
    return [pair[1] for pair in tracks]


def _load_incompetech_catalog() -> list[dict[str, Any]]:
    cache_path = _incompetech_cache_path()
    if cache_path.exists() and (time.time() - cache_path.stat().st_mtime) < _INCOMPETECH_CACHE_TTL:
        try:
            return json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            pass

    with httpx.Client(timeout=20.0, follow_redirects=True, headers={"User-Agent": "WorkflowVideos/1.0"}) as client:
        resp = client.get("https://incompetech.com/music/royalty-free/pieces.json")
        resp.raise_for_status()
        data = resp.json()

    if isinstance(data, list) and data:
        cache_path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        return data
    return []


def search_incompetech(query: str = "", style: str = "", limit: int = 18) -> list[dict[str, Any]]:
    """Search Kevin MacLeod's official CC BY 4.0 catalog (pieces.json)."""
    catalog = _load_incompetech_catalog()
    q = query.strip().lower()
    style_terms = STYLE_SEARCH_HINTS.get(style, []) if style else []
    local_by_url = {it.get("origin_url"): it["id"] for it in list_local_tracks() if it.get("origin_url")}

    scored: list[tuple[int, dict[str, Any]]] = []
    for row in catalog:
        title = str(row.get("title") or "").strip()
        fname = str(row.get("filename") or "").strip()
        if not title:
            continue
        if not fname:
            fname = f"{title}.mp3"
        elif not fname.lower().endswith(".mp3"):
            fname = f"{fname}.mp3"

        feel = str(row.get("feel") or "")
        desc = str(row.get("description") or "")
        inst = str(row.get("instruments") or "")
        hay = f"{title} {feel} {desc} {inst}".lower()

        score = 0
        if q:
            if q in title.lower():
                score += 10
            elif all(tok in hay for tok in q.split()):
                score += 6
            elif any(tok in hay for tok in q.split()):
                score += 2
            else:
                continue
        else:
            score = 1

        for st in style_terms:
            if st in hay:
                score += 2

        url = f"https://incompetech.com/music/royalty-free/mp3-royaltyfree/{urllib.parse.quote(fname)}"
        scored.append(
            (
                score,
                {
                    "id": f"inc_{row.get('uuid') or _safe_stem(title)}",
                    "title": title,
                    "artist": "Kevin MacLeod",
                    "mood": feel or inst[:48] or "Instrumental",
                    "bpm": row.get("bpm") or "",
                    "duration_label": str(row.get("length") or ""),
                    "license": "CC BY 4.0 (Incompetech)",
                    "source": "incompetech",
                    "url": url,
                    "attribution": f'Music: "{title}" by Kevin MacLeod (incompetech.com) — Licensed under CC BY 4.0',
                    "local_track_id": local_by_url.get(url),
                },
            )
        )

    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [pair[1] for pair in scored[:limit]]


def search_internet_archive(query: str = "", style: str = "", limit: int = 10) -> list[dict[str, Any]]:
    """Search Internet Archive for openly licensed (CC0 / CC BY / Public Domain) instrumental MP3s."""
    q = query.strip()
    if not q:
        q = {
            "travel": "uplifting travel acoustic instrumental",
            "vlog": "lofi chill vlog background instrumental",
            "gameplay": "electronic synthwave gaming instrumental",
            "sports_action": "energetic rock action instrumental",
        }.get(style, "royalty free background music instrumental")

    lucene = (
        f"({q}) AND mediatype:audio AND format:MP3 "
        "AND (licenseurl:*creativecommons* OR licenseurl:*publicdomain* OR subject:(\"royalty free\" OR \"no copyright\" OR \"cc0\"))"
    )
    params = {
        "q": lucene,
        "fl[]": ["identifier", "title", "creator", "licenseurl", "downloads"],
        "sort[]": "downloads desc",
        "rows": str(min(limit, 12)),
        "page": "1",
        "output": "json",
    }

    local_by_url = {it.get("origin_url"): it["id"] for it in list_local_tracks() if it.get("origin_url")}
    results: list[dict[str, Any]] = []

    with httpx.Client(timeout=15.0, follow_redirects=True, headers={"User-Agent": "WorkflowVideos/1.0"}) as client:
        resp = client.get("https://archive.org/advancedsearch.php", params=params)
        resp.raise_for_status()
        docs = resp.json().get("response", {}).get("docs", [])

        for doc in docs[: min(limit, 8)]:
            ident = doc.get("identifier")
            if not ident:
                continue
            try:
                mresp = client.get(f"https://archive.org/metadata/{ident}", timeout=8.0)
                if mresp.status_code != 200:
                    continue
                files = mresp.json().get("files", [])
                mp3 = next(
                    (
                        f
                        for f in files
                        if str(f.get("name", "")).lower().endswith(".mp3")
                        and int(f.get("size") or 0) > 200_000
                        and int(f.get("size") or 0) < 25_000_000
                    ),
                    None,
                )
                if not mp3:
                    continue
                mp3_name = str(mp3["name"])
                url = f"https://archive.org/download/{ident}/{urllib.parse.quote(mp3_name)}"
                title = str(doc.get("title") or Path(mp3_name).stem)
                creator = doc.get("creator")
                if isinstance(creator, list):
                    creator = creator[0] if creator else "Internet Archive"
                lic = str(doc.get("licenseurl") or "Creative Commons / Open")
                if "zero" in lic or "publicdomain" in lic:
                    lic_label = "CC0 / Domínio Público"
                elif "creativecommons" in lic:
                    lic_label = "Creative Commons"
                else:
                    lic_label = "Open / Royalty-Free"

                results.append(
                    {
                        "id": f"ia_{ident}",
                        "title": title[:80],
                        "artist": str(creator or "Internet Archive")[:48],
                        "mood": "Internet Archive Audio",
                        "bpm": "",
                        "duration_label": str(mp3.get("length") or ""),
                        "license": lic_label,
                        "source": "archive",
                        "url": url,
                        "attribution": f'Audio: "{title}" by {creator or "Internet Archive"} (archive.org/details/{ident})',
                        "local_track_id": local_by_url.get(url),
                    }
                )
            except Exception:
                continue

    return results
