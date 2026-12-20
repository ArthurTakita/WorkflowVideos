from __future__ import annotations

import subprocess
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend import app as app_mod
from backend import config as cfg_mod
from backend import storage as storage_mod
from backend.ffmpeg_utils import find_ffmpeg, probe_video


def _make_synthetic_video(out_path: Path) -> Path:
    """Create a 10.5s multi-scene MP4 with distinct visual + audio dynamics via FFmpeg."""
    ffmpeg = find_ffmpeg()
    assert ffmpeg, "FFmpeg is required for end-to-end tests"

    # Scene 1 (0..3.5s): bright colorful testsrc2 + audible 660Hz tone
    # Scene 2 (3.5..7.0s): dark black frame + silence
    # Scene 3 (7.0..10.5s): smptebars + 1000Hz tone
    cmd = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=640x360:rate=24:duration=3.5",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=660:sample_rate=48000:duration=3.5",
        "-f",
        "lavfi",
        "-i",
        "color=c=black:size=640x360:rate=24:duration=3.5",
        "-f",
        "lavfi",
        "-i",
        "anullsrc=r=48000:cl=stereo:d=3.5",
        "-f",
        "lavfi",
        "-i",
        "smptebars=size=640x360:rate=24:duration=3.5",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=1000:sample_rate=48000:duration=3.5",
        "-filter_complex",
        "[0:v][1:a][2:v][3:a][4:v][5:a]concat=n=3:v=1:a=1[v][a]",
        "-map",
        "[v]",
        "-map",
        "[a]",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        str(out_path),
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False)
    assert proc.returncode == 0, f"Synthetic video creation failed: {proc.stderr}"
    return out_path


def _wait_job(client: TestClient, job_id: str, timeout: float = 30.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        resp = client.get(f"/api/jobs/{job_id}")
        assert resp.status_code == 200
        job = resp.json()
        if job["status"] in ("completed", "failed"):
            return job
        time.sleep(0.15)
    raise TimeoutError(f"Job {job_id} did not finish within {timeout}s")


def test_full_two_flow_lifecycle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # Isolate workspace inside tmp_path
    ws = tmp_path / "workspace"
    monkeypatch.setattr(cfg_mod, "WORKSPACE_DIR", ws)
    monkeypatch.setattr(cfg_mod, "PROJECTS_DIR", ws / "projects")
    monkeypatch.setattr(cfg_mod, "UPLOADS_DIR", ws / "uploads")
    monkeypatch.setattr(storage_mod, "PROJECTS_DIR", ws / "projects")
    monkeypatch.setattr(app_mod, "WORKSPACE_DIR", ws)
    monkeypatch.setattr(app_mod, "UPLOADS_DIR", ws / "uploads")
    cfg_mod.ensure_workspace_dirs()

    sample_video = _make_synthetic_video(tmp_path / "sample_trip.mp4")

    client = TestClient(app_mod.app)

    # 1. System status & frontend
    st = client.get("/api/system/status")
    assert st.status_code == 200
    assert st.json()["ffmpeg_available"] is True

    home = client.get("/")
    assert home.status_code == 200
    assert "WorkflowVideos" in home.text

    # 2. Register local video project
    created = client.post("/api/projects/local", json={"video_path": str(sample_video), "name": "Teste Viagem"})
    assert created.status_code == 200
    project_id = created.json()["id"]

    # 3. Verify HTTP Range streaming for player preview
    rng = client.get(f"/api/projects/{project_id}/video", headers={"Range": "bytes=0-1023"})
    assert rng.status_code == 206
    assert len(rng.content) == 1024

    # 4. Run Flow 1 (first pass -> extracts signals & builds cache)
    job1_resp = client.post(
        f"/api/projects/{project_id}/flow1",
        json={
            "style": "auto",
            "mode": "fast",
            "min_segment_sec": 2.0,
            "max_segment_sec": 5.0,
            "scene_sensitivity": 0.65,
        },
    )
    assert job1_resp.status_code == 200
    job1 = _wait_job(client, job1_resp.json()["job_id"])
    assert job1["status"] == "completed", job1.get("error")
    assert job1["result"]["used_cached_signals"] is False
    assert job1["result"]["segment_count"] >= 2

    detail = client.get(f"/api/projects/{project_id}").json()
    analysis = detail["analysis"]
    assert analysis is not None
    assert len(analysis["waveform"]) >= 20
    segments = analysis["segments"]
    assert len(segments) >= 2

    # Check thumbnail serving works
    first_thumb = segments[0]["thumbnails"][0]
    t_resp = client.get(f"/api/projects/{project_id}/thumbs/{first_thumb}")
    assert t_resp.status_code == 200
    assert len(t_resp.content) > 500

    # 5. Re-run Flow 1 with explicit style -> MUST reuse cached signals!
    job1_cached_resp = client.post(
        f"/api/projects/{project_id}/flow1",
        json={
            "style": "travel",
            "mode": "fast",
            "min_segment_sec": 2.0,
            "max_segment_sec": 5.0,
            "scene_sensitivity": 0.65,
        },
    )
    job1_cached = _wait_job(client, job1_cached_resp.json()["job_id"])
    assert job1_cached["status"] == "completed"
    assert job1_cached["result"]["used_cached_signals"] is True
    assert job1_cached["result"]["detected_style"] == "travel"

    # 6. Manual curation: update segment grade & save custom selection
    seg0 = segments[0]
    seg_last = segments[-1]
    patch_resp = client.patch(
        f"/api/projects/{project_id}/segments/{seg0['id']}",
        json={"grade": "A", "start": seg0["start"], "end": seg0["end"]},
    )
    assert patch_resp.status_code == 200
    assert patch_resp.json()["segment"]["grade"] == "A"

    sel_items = [
        {"segment_id": seg0["id"], "start": seg0["start"], "end": seg0["end"], "grade": "A", "note": "Abertura"},
        {"segment_id": seg_last["id"], "start": seg_last["start"], "end": seg_last["end"], "grade": "A", "note": "Final"},
    ]
    sel_resp = client.put(f"/api/projects/{project_id}/selection", json={"items": sel_items})
    assert sel_resp.status_code == 200
    assert len(sel_resp.json()["items"]) == 2

    # 7. Flow 2 — Mode "clips" (multiple mini-videos)
    job2_clips_resp = client.post(
        f"/api/projects/{project_id}/flow2",
        json={"mode": "clips", "encoder": "cpu", "export_edl": True, "output_name": "mini_teste"},
    )
    assert job2_clips_resp.status_code == 200
    job2_clips = _wait_job(client, job2_clips_resp.json()["job_id"])
    assert job2_clips["status"] == "completed", job2_clips.get("error")
    clip_videos = [a for a in job2_clips["result"]["artifacts"] if a["kind"] == "video"]
    clip_edls = [a for a in job2_clips["result"]["artifacts"] if a["kind"] == "edl"]
    assert len(clip_videos) == 2
    assert len(clip_edls) == 1
    for cv in clip_videos:
        probed = probe_video(cv["path"])
        assert probed.duration > 1.0

    # 8. Flow 2 — Mode "montage" (single videoclip with crossfade)
    job2_montage_resp = client.post(
        f"/api/projects/{project_id}/flow2",
        json={
            "mode": "montage",
            "encoder": "cpu",
            "transition": "crossfade",
            "crossfade_sec": 0.35,
            "normalize_audio": True,
            "export_edl": True,
            "output_name": "clipe_final",
        },
    )
    assert job2_montage_resp.status_code == 200
    job2_montage = _wait_job(client, job2_montage_resp.json()["job_id"])
    assert job2_montage["status"] == "completed", job2_montage.get("error")
    montage_videos = [a for a in job2_montage["result"]["artifacts"] if a["kind"] == "video"]
    assert len(montage_videos) == 1
    probed_montage = probe_video(montage_videos[0]["path"])
    assert probed_montage.duration > 2.0

    # Verify download endpoint works
    dl = client.get(montage_videos[0]["url"])
    assert dl.status_code == 200
    assert len(dl.content) > 1000


def test_silent_video_and_hard_cut_montage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    ws = tmp_path / "workspace"
    monkeypatch.setattr(cfg_mod, "WORKSPACE_DIR", ws)
    monkeypatch.setattr(cfg_mod, "PROJECTS_DIR", ws / "projects")
    monkeypatch.setattr(cfg_mod, "UPLOADS_DIR", ws / "uploads")
    monkeypatch.setattr(storage_mod, "PROJECTS_DIR", ws / "projects")
    monkeypatch.setattr(app_mod, "WORKSPACE_DIR", ws)
    monkeypatch.setattr(app_mod, "UPLOADS_DIR", ws / "uploads")
    cfg_mod.ensure_workspace_dirs()

    ffmpeg = find_ffmpeg()
    silent_mp4 = tmp_path / "silent_action.mp4"
    proc = subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=320x180:rate=24:duration=6.0",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            str(silent_mp4),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr

    client = TestClient(app_mod.app)
    proj_id = client.post("/api/projects/local", json={"video_path": str(silent_mp4)}).json()["id"]

    j1 = _wait_job(
        client,
        client.post(
            f"/api/projects/{proj_id}/flow1",
            json={"style": "sports_action", "mode": "fast", "min_segment_sec": 2.0, "max_segment_sec": 3.0},
        ).json()["job_id"],
    )
    assert j1["status"] == "completed", j1.get("error")

    segs = client.get(f"/api/projects/{proj_id}").json()["analysis"]["segments"]
    assert len(segs) >= 2
    sel_items = [
        {"segment_id": s["id"], "start": s["start"], "end": s["end"], "grade": "A"}
        for s in segs[:2]
    ]
    client.put(f"/api/projects/{proj_id}/selection", json={"items": sel_items})

    # Hard-cut montage with copy encoder on silent video
    j2 = _wait_job(
        client,
        client.post(
            f"/api/projects/{proj_id}/flow2",
            json={"mode": "montage", "encoder": "copy", "transition": "cut", "export_edl": False},
        ).json()["job_id"],
    )
    assert j2["status"] == "completed", j2.get("error")
    vids = [a for a in j2["result"]["artifacts"] if a["kind"] == "video"]
    assert len(vids) == 1
    assert probe_video(vids[0]["path"]).duration > 2.0

