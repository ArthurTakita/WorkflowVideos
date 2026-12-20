from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend import app as app_mod
from backend import config as cfg_mod
from backend import music_library as ml_mod
from backend import storage as storage_mod
from backend.ffmpeg_utils import find_ffmpeg, probe_video


def _make_video(out_path: Path, with_audio: bool = True, duration: float = 5.0) -> Path:
    ffmpeg = find_ffmpeg()
    assert ffmpeg
    cmd = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"testsrc2=size=640x360:rate=24:duration={duration}",
    ]
    if with_audio:
        cmd += [
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency=440:sample_rate=48000:duration={duration}",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
        ]
    cmd += [
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-pix_fmt",
        "yuv420p",
        str(out_path),
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    return out_path


def _make_audio(out_path: Path, freq: int = 330, duration: float = 3.0) -> Path:
    ffmpeg = find_ffmpeg()
    assert ffmpeg
    cmd = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"sine=frequency={freq}:sample_rate=48000:duration={duration}",
    ]
    if out_path.suffix.lower() == ".mp3":
        cmd += ["-c:a", "libmp3lame", "-b:a", "128k"]
    else:
        cmd += ["-c:a", "pcm_s16le"]
    cmd.append(str(out_path))
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    return out_path


def _wait_job(client: TestClient, job_id: str, timeout: float = 30.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        job = client.get(f"/api/jobs/{job_id}").json()
        if job["status"] in ("completed", "failed", "cancelled"):
            return job
        time.sleep(0.15)
    raise TimeoutError(f"Job {job_id} timed out")


def _patch_workspace(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    ws = tmp_path / "workspace"
    monkeypatch.setattr(cfg_mod, "WORKSPACE_DIR", ws)
    monkeypatch.setattr(cfg_mod, "PROJECTS_DIR", ws / "projects")
    monkeypatch.setattr(cfg_mod, "UPLOADS_DIR", ws / "uploads")
    monkeypatch.setattr(cfg_mod, "MUSIC_DIR", ws / "music")
    monkeypatch.setattr(storage_mod, "PROJECTS_DIR", ws / "projects")
    monkeypatch.setattr(ml_mod, "MUSIC_DIR", ws / "music")
    monkeypatch.setattr(app_mod, "WORKSPACE_DIR", ws)
    monkeypatch.setattr(app_mod, "UPLOADS_DIR", ws / "uploads")
    cfg_mod.ensure_workspace_dirs()
    return ws


def test_music_catalog_browse_upload_local_and_delete(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    ws = _patch_workspace(monkeypatch, tmp_path)
    client = TestClient(app_mod.app)

    # 1. Curated catalog prioritized by video style
    cat_resp = client.get("/api/music/catalog?style=travel")
    assert cat_resp.status_code == 200
    cat = cat_resp.json()
    assert len(cat["curated"]) >= 6
    assert cat["curated"][0]["recommended"] is True
    assert "travel" in cat["curated"][0]["styles"]
    assert len(cat["repositories"]) >= 4

    # 2. Browse audio files via /api/fs/browse?kind=audio
    external_dir = tmp_path / "my_music"
    external_dir.mkdir()
    ext_wav = _make_audio(external_dir / "trilha_externa.wav", freq=520, duration=2.5)
    (external_dir / "ignore_me.txt").write_text("not audio", encoding="utf-8")

    browse = client.get("/api/fs/browse", params={"path": str(external_dir), "kind": "audio"})
    assert browse.status_code == 200
    bdata = browse.json()
    assert bdata["kind"] == "audio"
    names = [f["name"] for f in bdata["files"]]
    assert "trilha_externa.wav" in names
    assert "ignore_me.txt" not in names

    # 3. Upload audio file into workspace/music (must create exactly 1 entry, no auto-discovery duplicate!)
    upload_wav = _make_audio(tmp_path / "upload_sample.wav", freq=660, duration=2.0)
    with upload_wav.open("rb") as fh:
        up_resp = client.post(
            "/api/music/upload",
            files={"file": ("upload_sample.wav", fh, "audio/wav")},
            data={"title": "Minha Trilha Upload"},
        )
    assert up_resp.status_code == 200
    up_track = up_resp.json()["track"]
    assert up_track["title"] == "Minha Trilha Upload"
    assert up_track["duration"] == pytest.approx(2.0, abs=0.2)
    assert Path(up_track["path"]).parent == (ws / "music").resolve()

    local_after_up = client.get("/api/music/catalog").json()["local"]
    assert len(local_after_up) == 1

    # Serve uploaded audio file
    file_resp = client.get(up_track["audio_url"])
    assert file_resp.status_code == 200
    assert len(file_resp.content) > 1000

    # 4. Register external local file without copying
    reg_resp = client.post("/api/music/local", json={"audio_path": str(ext_wav), "title": "Externa PC"})
    assert reg_resp.status_code == 200
    ext_track = reg_resp.json()["track"]
    assert ext_track["path"] == str(ext_wav.resolve())

    # Delete external track -> removes from library, MUST NOT delete original file on disk!
    del_ext = client.delete(f"/api/music/{ext_track['id']}")
    assert del_ext.status_code == 200
    assert ext_wav.exists()

    # Delete uploaded track -> removes from library AND deletes copy inside workspace/music
    up_path = Path(up_track["path"])
    del_up = client.delete(f"/api/music/{up_track['id']}")
    assert del_up.status_code == 200
    assert not up_path.exists()
    assert client.get("/api/music/catalog").json()["local"] == []


def test_music_online_search_and_download_mocked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    ws = _patch_workspace(monkeypatch, tmp_path)
    client = TestClient(app_mod.app)

    # 1. Mock Incompetech pieces.json catalog
    fake_catalog = [
        {
            "uuid": "abc1",
            "title": "Sunny Roadtrip",
            "filename": "Sunny Roadtrip.mp3",
            "feel": "Bright, Uplifting",
            "description": "Acoustic travel vibe",
            "instruments": "Guitar",
            "bpm": "120",
            "length": "02:45",
        },
        {
            "uuid": "abc2",
            "title": "Dark Dungeon",
            "filename": "Dark Dungeon.mp3",
            "feel": "Eerie",
            "description": "Horror drone",
            "instruments": "Synth",
            "bpm": "70",
            "length": "03:10",
        },
    ]
    monkeypatch.setattr(ml_mod, "_load_incompetech_catalog", lambda: fake_catalog)

    s_resp = client.get("/api/music/search", params={"source": "incompetech", "q": "sunny", "style": "travel"})
    assert s_resp.status_code == 200
    items = s_resp.json()["items"]
    assert len(items) == 1
    assert items[0]["title"] == "Sunny Roadtrip"
    assert items[0]["url"].endswith("Sunny%20Roadtrip.mp3")

    # 2. Mock direct HTTP download into workspace/music
    sample_wav = _make_audio(tmp_path / "remote_audio.wav", freq=440, duration=2.2)
    sample_bytes = sample_wav.read_bytes()

    class _FakeStreamResp:
        headers = {"content-type": "audio/wav"}

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def raise_for_status(self):
            return None

        def iter_bytes(self, chunk_size=65536):
            yield sample_bytes

    class _FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def stream(self, method, url):
            return _FakeStreamResp()

    monkeypatch.setattr(ml_mod.httpx, "Client", _FakeClient)

    dl_resp = client.post(
        "/api/music/download",
        json={
            "url": "https://example.org/tracks/sunny_roadtrip.wav",
            "title": "Sunny Roadtrip",
            "artist": "Kevin MacLeod",
            "license": "CC BY 4.0",
            "source": "incompetech",
        },
    )
    assert dl_resp.status_code == 200
    tr = dl_resp.json()["track"]
    assert tr["title"] == "Sunny Roadtrip"
    assert Path(tr["path"]).exists()
    assert Path(tr["path"]).parent == (ws / "music").resolve()

    # Second download of exact same URL must reuse cached track without duplicating
    dl_again = client.post(
        "/api/music/download",
        json={"url": "https://example.org/tracks/sunny_roadtrip.wav", "title": "Sunny Roadtrip"},
    )
    assert dl_again.status_code == 200
    assert dl_again.json()["track"]["id"] == tr["id"]
    assert len(client.get("/api/music/catalog").json()["local"]) == 1


def test_soundtrack_mix_and_replace_with_fades_e2e(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    _patch_workspace(monkeypatch, tmp_path)
    client = TestClient(app_mod.app)

    # Create a 5s video with audio, a 4s silent video, and a shorter 2.5s music track (to test looping + fades!)
    video_with_audio = _make_video(tmp_path / "clip_fala.mp4", with_audio=True, duration=5.0)
    video_silent = _make_video(tmp_path / "clip_mudo.mp4", with_audio=False, duration=4.0)
    music_wav = _make_audio(tmp_path / "bg_music.wav", freq=261, duration=2.5)

    proj_id = client.post("/api/projects/local", json={"video_path": str(video_with_audio), "name": "Teste Trilha"}).json()["id"]
    music_track = client.post("/api/music/local", json={"audio_path": str(music_wav), "title": "Trilha Teste"}).json()["track"]

    # 1. Mix mode with Fade In (1.0s), Fade Out (1.5s), start offset (0.5s), loop=True, fade_original_out=True
    job_resp = client.post(
        f"/api/projects/{proj_id}/soundtrack",
        json={
            "target_video_path": str(video_with_audio),
            "music_id": music_track["id"],
            "mix_mode": "mix",
            "original_volume": 1.0,
            "music_volume": 0.35,
            "music_start_sec": 0.5,
            "loop_music": True,
            "fade_in_sec": 1.0,
            "fade_out_sec": 1.5,
            "fade_original_out": True,
            "output_name": "viagem_mix",
        },
    )
    assert job_resp.status_code == 200
    job = _wait_job(client, job_resp.json()["job_id"])
    assert job["status"] == "completed", job.get("error")

    res = job["result"]
    assert res["mode"] == "soundtrack"
    assert res["encoder_used"] == "copy + aac"
    out_file = Path(res["artifacts"][0]["path"])
    assert out_file.exists()
    assert out_file.name == "viagem_mix_trilha.mp4"

    meta = probe_video(out_file)
    assert meta.has_audio is True
    assert meta.duration == pytest.approx(5.0, abs=0.3)

    manifest = json.loads((Path(res["output_dir"]) / "export_manifest.json").read_text(encoding="utf-8"))
    assert manifest["fade_in_sec"] == pytest.approx(1.0, abs=0.05)
    assert manifest["fade_out_sec"] == pytest.approx(1.5, abs=0.05)
    assert manifest["mix_mode"] == "mix"

    # 2. Replace mode on silent video (no original audio stream) with fades
    silent_proj_id = client.post(
        "/api/projects/local", json={"video_path": str(video_silent), "name": "Teste Mudo"}
    ).json()["id"]
    rep_resp = client.post(
        f"/api/projects/{silent_proj_id}/soundtrack",
        json={
            "music_id": music_track["id"],
            "mix_mode": "replace",
            "music_volume": 0.9,
            "loop_music": True,
            "fade_in_sec": 0.8,
            "fade_out_sec": 1.2,
            "output_name": "mudo_com_trilha",
        },
    )
    assert rep_resp.status_code == 200
    rep_job = _wait_job(client, rep_resp.json()["job_id"])
    assert rep_job["status"] == "completed", rep_job.get("error")

    rep_file = Path(rep_job["result"]["artifacts"][0]["path"])
    assert rep_file.exists()
    rep_meta = probe_video(rep_file)
    assert rep_meta.has_audio is True
    assert rep_meta.duration == pytest.approx(4.0, abs=0.3)

    # Verify export persisted in project history
    proj_data = client.get(f"/api/projects/{proj_id}").json()
    assert any(e["mode"] == "soundtrack" for e in proj_data["project"]["exports"])
