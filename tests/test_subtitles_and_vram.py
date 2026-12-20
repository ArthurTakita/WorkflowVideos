from __future__ import annotations

import subprocess
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend import app as app_mod
from backend import config as cfg_mod
from backend import storage as storage_mod
from backend import transcriber as tr_mod
from backend import vram_manager as vram_mod
from backend.ffmpeg_utils import find_ffmpeg, probe_video
from backend.models import TranscriptSegment
from backend.transcriber import (
    entries_to_ass,
    entries_to_srt,
    slice_transcript_for_interval,
    split_into_readable_subtitles,
)


def _make_video(out_path: Path) -> Path:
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
        "testsrc2=size=640x360:rate=24:duration=7.0",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:sample_rate=48000:duration=7.0",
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


def test_srt_ass_formatting_and_slicing():
    segs = [
        TranscriptSegment(id=1, start=0.5, end=2.8, text="Olá, pessoal! Ação começando."),
        TranscriptSegment(id=2, start=3.2, end=6.0, text="Edição com acentuação: coração!"),
    ]
    srt = entries_to_srt(segs)
    assert "00:00:00,500 --> 00:00:02,800" in srt
    assert "Olá, pessoal! Ação começando." in srt
    assert "coração!" in srt

    ass = entries_to_ass(segs, font_size=46)
    assert "PlayResX: 1280" in ass
    assert "Dialogue: 0,0:00:00.50,0:00:02.80,Default" in ass
    assert "coração!" in ass

    # Slice [2.0, 5.0] shifted to target_offset=10.0
    sliced = slice_transcript_for_interval(segs, clip_start=2.0, clip_end=5.0, target_offset=10.0)
    assert len(sliced) == 2
    assert sliced[0].start == pytest.approx(10.0, abs=0.01)
    assert sliced[0].end == pytest.approx(10.8, abs=0.01)
    assert sliced[1].start == pytest.approx(11.2, abs=0.01)
    assert sliced[1].end == pytest.approx(13.0, abs=0.01)


def test_split_into_readable_subtitles_prevents_giant_captions():
    # Case 1: Word-level timestamps spanning 18 seconds -> must split into <= 4.0s short cues
    words = []
    sample_words = (
        "Hoje vamos mostrar toda a nossa viagem incrível pela praia com sol forte "
        "e ondas gigantes enquanto testamos a câmera nova em ação o dia inteiro."
    ).split(" ")
    t = 0.0
    for w in sample_words:
        words.append({"start": round(t, 2), "end": round(t + 0.65, 2), "word": w})
        t += 0.7

    cues_w = split_into_readable_subtitles(
        [{"start": 0.0, "end": t, "text": " ".join(sample_words), "words": words}],
        max_duration=4.0,
        max_chars=68,
    )
    assert len(cues_w) >= 4
    for c in cues_w:
        assert (c.end - c.start) <= 4.1
        assert len(c.text) <= 72

    # Case 2: No word timestamps, one giant 25s caption covering entire video -> still split cleanly!
    giant_text = (
        "Esse vídeo inteiro acabou vindo como um único bloco gigante de texto "
        "mas o divisor de legendas precisa quebrar em várias legendas curtas "
        "e fáceis de ler durante a reprodução do videoclipe final."
    )
    cues_fb = split_into_readable_subtitles(
        [{"start": 0.0, "end": 25.0, "text": giant_text, "words": []}],
        max_duration=4.0,
        max_chars=68,
    )
    assert len(cues_fb) >= 4
    for c in cues_fb:
        assert (c.end - c.start) <= 4.1
        assert len(c.text) <= 76


def test_whisper_worker_emit_preserves_portuguese_accents_as_ascii_json(capsys):
    import json
    from backend.whisper_worker import _emit

    sample = "Quem é que tá na piscina? Ação, coração, avião!"
    _emit({"type": "done", "text": sample})
    raw = capsys.readouterr().out.strip()
    assert raw.isascii()
    assert json.loads(raw)["text"] == sample


def test_vram_manager_endpoints(monkeypatch: pytest.MonkeyPatch):
    client = TestClient(app_mod.app)

    unloaded_calls: list[str] = []

    monkeypatch.setattr(
        vram_mod,
        "get_ollama_loaded_models",
        lambda base_url=None: {
            "available": True,
            "loaded_models": [
                {
                    "name": "qwen2.5vl:7b",
                    "size_bytes": 5_000_000_000,
                    "size_vram_bytes": 4_800_000_000,
                    "vram_pct": 96.0,
                    "expires_at": "",
                }
            ],
            "error": None,
        },
    )

    def _fake_unload(model_name: str, base_url=None):
        unloaded_calls.append(model_name)
        return {"ok": True, "model": model_name}

    monkeypatch.setattr(vram_mod, "unload_ollama_model", _fake_unload)
    monkeypatch.setattr(app_mod, "unload_ollama_model", _fake_unload)

    resp = client.get("/api/system/ai-memory")
    assert resp.status_code == 200
    data = resp.json()
    assert data["total_loaded_count"] >= 1
    assert data["ollama"]["loaded_models"][0]["name"] == "qwen2.5vl:7b"

    u_ol = client.post("/api/system/ai-memory/unload", json={"target": "ollama", "model": "qwen2.5vl:7b"})
    assert u_ol.status_code == 200
    assert unloaded_calls == ["qwen2.5vl:7b"]

    u_all = client.post("/api/system/ai-memory/unload", json={"target": "all"})
    assert u_all.status_code == 200
    assert u_all.json()["ok"] is True


def test_transcription_cuda_fallback_cancel_and_flow2_subtitles_e2e(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    ws = tmp_path / "workspace"
    monkeypatch.setattr(cfg_mod, "WORKSPACE_DIR", ws)
    monkeypatch.setattr(cfg_mod, "PROJECTS_DIR", ws / "projects")
    monkeypatch.setattr(cfg_mod, "UPLOADS_DIR", ws / "uploads")
    monkeypatch.setattr(storage_mod, "PROJECTS_DIR", ws / "projects")
    monkeypatch.setattr(app_mod, "WORKSPACE_DIR", ws)
    monkeypatch.setattr(app_mod, "UPLOADS_DIR", ws / "uploads")
    cfg_mod.ensure_workspace_dirs()

    devices_tried: list[str] = []

    def _fake_subprocess(pcm_path, model_size, device, compute_type, language, duration, emit, cancel_event=None):
        assert pcm_path.exists() and pcm_path.stat().st_size > 16000 * 4
        devices_tried.append(f"{device}:{compute_type}")
        # Simulate CUDA stalling/failing on first attempt -> must automatically fallback to CPU!
        if device == "cuda":
            raise tr_mod._CudaStallError("CUDA sem resposta (simulado)")
        return {
            "detected_language": language if language != "auto" else "pt",
            "language_probability": 0.98,
            "device_used": f"{device} ({compute_type})",
            "raw_segments": [
                {
                    "start": 0.2,
                    "end": 2.6,
                    "text": "Primeiro trecho em português.",
                    "words": [
                        {"start": 0.2, "end": 0.8, "word": "Primeiro"},
                        {"start": 0.8, "end": 1.3, "word": "trecho"},
                        {"start": 1.3, "end": 1.6, "word": "em"},
                        {"start": 1.6, "end": 2.6, "word": "português."},
                    ],
                },
                {
                    "start": 3.6,
                    "end": 6.4,
                    "text": "Segundo trecho com ação e música!",
                    "words": [
                        {"start": 3.6, "end": 4.2, "word": "Segundo"},
                        {"start": 4.2, "end": 4.7, "word": "trecho"},
                        {"start": 4.7, "end": 5.1, "word": "com"},
                        {"start": 5.1, "end": 5.6, "word": "ação"},
                        {"start": 5.6, "end": 5.9, "word": "e"},
                        {"start": 5.9, "end": 6.4, "word": "música!"},
                    ],
                },
            ],
        }

    monkeypatch.setattr(tr_mod, "_run_whisper_subprocess", _fake_subprocess)

    video = _make_video(tmp_path / "fala_pt.mp4")
    client = TestClient(app_mod.app)
    proj_id = client.post("/api/projects/local", json={"video_path": str(video), "name": "Teste Legenda"}).json()["id"]

    # 1. Run transcription with device="auto" -> verifies CUDA stall automatically falls back to CPU!
    tr_job_resp = client.post(
        f"/api/projects/{proj_id}/transcribe",
        json={
            "language": "pt",
            "model_size": "small",
            "device": "auto",
            "unload_after": True,
            "max_cue_duration_sec": 4.0,
            "max_cue_chars": 68,
        },
    )
    assert tr_job_resp.status_code == 200
    tr_job = _wait_job(client, tr_job_resp.json()["job_id"])
    assert tr_job["status"] == "completed", tr_job.get("error")
    assert devices_tried == ["cuda:int8_float16", "cpu:int8"]
    assert "fallback" in tr_job["result"]["device_used"]
    assert tr_job["result"]["detected_language"] == "pt"
    assert tr_job["result"]["segment_count"] == 2

    # 2. Test Cancel endpoint on a hanging job
    def _blocking_subprocess(pcm_path, model_size, device, compute_type, language, duration, emit, cancel_event=None):
        for _ in range(50):
            if cancel_event and cancel_event.is_set():
                raise tr_mod.TranscriptionCancelledError("Cancelado no teste.")
            time.sleep(0.05)
        raise AssertionError("Should have been cancelled")

    monkeypatch.setattr(tr_mod, "_run_whisper_subprocess", _blocking_subprocess)
    cancel_job_id = client.post(
        f"/api/projects/{proj_id}/transcribe",
        json={"language": "pt", "model_size": "small", "device": "cpu"},
    ).json()["job_id"]
    time.sleep(0.15)
    c_resp = client.post(f"/api/jobs/{cancel_job_id}/cancel")
    assert c_resp.status_code == 200
    c_final = _wait_job(client, cancel_job_id)
    assert c_final["status"] == "cancelled"

    # 3. Edit transcript & download .srt
    tr_data = client.get(f"/api/projects/{proj_id}/transcript").json()["transcript"]
    tr_data["segments"][0]["text"] = "Primeiro trecho revisado em português!"
    upd = client.put(f"/api/projects/{proj_id}/transcript", json={"segments": tr_data["segments"]})
    assert upd.status_code == 200

    srt_resp = client.get(f"/api/projects/{proj_id}/transcript.srt")
    assert srt_resp.status_code == 200
    assert "Primeiro trecho revisado em português!" in srt_resp.text

    # 4. Save selection of 2 clips and run Flow 2 with BURNED subtitles (montage crossfade + export_srt)
    sel_items = [
        {"segment_id": "seg_001", "start": 0.0, "end": 3.0, "grade": "A"},
        {"segment_id": "seg_002", "start": 3.4, "end": 6.6, "grade": "A"},
    ]
    client.put(f"/api/projects/{proj_id}/selection", json={"items": sel_items})

    burn_job = _wait_job(
        client,
        client.post(
            f"/api/projects/{proj_id}/flow2",
            json={
                "mode": "montage",
                "encoder": "cpu",
                "transition": "crossfade",
                "crossfade_sec": 0.35,
                "subtitle_mode": "burn",
                "subtitle_font_size": 44,
                "export_srt": True,
                "export_edl": False,
                "output_name": "clipe_legendado",
            },
        ).json()["job_id"],
    )
    assert burn_job["status"] == "completed", burn_job.get("error")
    burn_arts = burn_job["result"]["artifacts"]
    burn_vids = [a for a in burn_arts if a["kind"] == "video"]
    burn_srts = [a for a in burn_arts if a["kind"] == "srt"]
    assert len(burn_vids) == 1
    assert len(burn_srts) == 1
    assert probe_video(burn_vids[0]["path"]).duration > 4.0

    # 5. Run Flow 2 with SOFTSUB on mini-videos (clips mode)
    soft_job = _wait_job(
        client,
        client.post(
            f"/api/projects/{proj_id}/flow2",
            json={
                "mode": "clips",
                "encoder": "cpu",
                "subtitle_mode": "soft",
                "export_edl": False,
            },
        ).json()["job_id"],
    )
    assert soft_job["status"] == "completed", soft_job.get("error")
    soft_vids = [a for a in soft_job["result"]["artifacts"] if a["kind"] == "video"]
    soft_srts = [a for a in soft_job["result"]["artifacts"] if a["kind"] == "srt"]
    assert len(soft_vids) == 2
    assert len(soft_srts) == 2

    # 6. Clear selection completely and run Flow 2 in FULL_VIDEO mode (burn + softsub without any cuts!)
    client.put(f"/api/projects/{proj_id}/selection", json={"items": []})

    full_burn = _wait_job(
        client,
        client.post(
            f"/api/projects/{proj_id}/flow2",
            json={
                "mode": "full_video",
                "encoder": "cpu",
                "subtitle_mode": "burn",
                "subtitle_font_size": 44,
                "export_srt": True,
                "output_name": "inteiro_hardsub",
            },
        ).json()["job_id"],
    )
    assert full_burn["status"] == "completed", full_burn.get("error")
    fb_vids = [a for a in full_burn["result"]["artifacts"] if a["kind"] == "video"]
    fb_srts = [a for a in full_burn["result"]["artifacts"] if a["kind"] == "srt"]
    assert len(fb_vids) == 1
    assert len(fb_srts) == 1
    assert probe_video(fb_vids[0]["path"]).duration >= 6.8

    full_soft = _wait_job(
        client,
        client.post(
            f"/api/projects/{proj_id}/flow2",
            json={
                "mode": "full_video",
                "encoder": "cpu",
                "subtitle_mode": "soft",
                "output_name": "inteiro_softsub",
            },
        ).json()["job_id"],
    )
    assert full_soft["status"] == "completed", full_soft.get("error")
    fs_vids = [a for a in full_soft["result"]["artifacts"] if a["kind"] == "video"]
    fs_srts = [a for a in full_soft["result"]["artifacts"] if a["kind"] == "srt"]
    assert len(fs_vids) == 1
    assert len(fs_srts) == 1
    assert probe_video(fs_vids[0]["path"]).duration >= 6.8

