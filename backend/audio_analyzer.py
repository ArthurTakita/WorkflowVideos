from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from scipy.signal import stft

from .ffmpeg_utils import extract_audio_pcm


def analyze_audio(
    video_path: str | Path,
    duration: float,
    has_audio: bool,
    sample_rate: int = 16000,
    hop_sec: float = 0.1,
    waveform_points: int = 600,
) -> dict[str, Any]:
    """
    Extract audio waveform and lightweight time-series features (10Hz):
    - rms: normalized RMS amplitude per 100ms bin
    - onset: sudden energy jump per 100ms bin (peaks, impacts, reactions)
    - speech: probability-like voice-band activity score [0..1]
    - silence: binary silence indicator per bin
    - waveform: downsampled normalized peak envelope for the Web UI
    """
    n_bins = max(1, int(np.ceil(max(duration, 0.1) / hop_sec)))
    times = [round(i * hop_sec, 3) for i in range(n_bins)]

    if not has_audio:
        return {
            "hop_sec": hop_sec,
            "duration": duration,
            "times": times,
            "rms": [0.0] * n_bins,
            "onset": [0.0] * n_bins,
            "speech": [0.0] * n_bins,
            "silence": [1.0] * n_bins,
            "waveform": [0.0] * min(waveform_points, max(20, n_bins)),
            "global": {
                "has_audio": 0.0,
                "speech_ratio": 0.0,
                "audio_peak_rate": 0.0,
                "mean_rms": 0.0,
            },
        }

    samples = extract_audio_pcm(video_path, sample_rate=sample_rate)
    if samples.size == 0:
        return analyze_audio(video_path, duration, False, sample_rate, hop_sec, waveform_points)

    hop_samples = max(1, int(sample_rate * hop_sec))
    actual_bins = max(1, int(np.ceil(samples.size / hop_samples)))

    padded_len = actual_bins * hop_samples
    if padded_len > samples.size:
        padded = np.pad(samples, (0, padded_len - samples.size))
    else:
        padded = samples[:padded_len]

    frames = padded.reshape(actual_bins, hop_samples)
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    peaks = np.max(np.abs(frames), axis=1)

    # Robust normalization relative to the 95th percentile, preserving absolute silence floor
    p95 = float(np.percentile(rms, 95)) if rms.size else 0.0
    scale = max(p95, 0.02)
    rms_norm = np.clip(rms / scale, 0.0, 1.5)
    rms_norm_01 = np.clip(rms_norm / 1.25, 0.0, 1.0)

    # Energy onset (positive first-difference of RMS)
    diff = np.diff(rms_norm_01, prepend=rms_norm_01[0])
    onset = np.clip(np.maximum(0.0, diff) * 3.0, 0.0, 1.0)

    # Adaptive + absolute silence threshold
    abs_silence_thresh = 0.008  # ~ -42 dBFS
    rel_silence_thresh = p95 * 0.14
    silence_thresh = max(abs_silence_thresh, rel_silence_thresh)
    silence = (rms < silence_thresh).astype(np.float32)

    # Speech-band spectral ratio via STFT (300 Hz - 3400 Hz)
    nperseg = min(512, max(64, hop_samples // 2))
    freqs, stft_times, zxx = stft(samples, fs=sample_rate, nperseg=nperseg, noverlap=nperseg // 2)
    mag = np.abs(zxx) ** 2  # power spectrogram (freq x time)

    voice_mask = (freqs >= 300.0) & (freqs <= 3400.0)
    low_mask = (freqs >= 40.0) & (freqs < 300.0)
    high_mask = freqs > 3400.0

    voice_power = np.sum(mag[voice_mask, :], axis=0)
    total_power = np.sum(mag, axis=0) + 1e-12
    low_power = np.sum(mag[low_mask, :], axis=0)
    high_power = np.sum(mag[high_mask, :], axis=0)

    voice_ratio_stft = voice_power / total_power
    # Penalize flat broadband hiss or pure sub-bass rumble
    spectral_balance = np.clip(
        voice_ratio_stft - 0.35 * (high_power / total_power) - 0.2 * (low_power / total_power),
        0.0,
        1.0,
    )

    bin_times = (np.arange(actual_bins) + 0.5) * hop_sec
    if stft_times.size > 1:
        speech_band = np.interp(bin_times, stft_times, spectral_balance)
    else:
        speech_band = np.zeros(actual_bins, dtype=np.float32)

    # Speech requires non-silent energy + dominant voice band
    speech = np.where(silence > 0.5, 0.0, np.clip((speech_band - 0.25) / 0.50, 0.0, 1.0))

    # Downsampled waveform for UI rendering
    wf_n = min(waveform_points, max(60, actual_bins))
    if peaks.size <= wf_n:
        wf_raw = peaks
    else:
        chunks = np.array_split(peaks, wf_n)
        wf_raw = np.array([float(np.max(c)) if c.size else 0.0 for c in chunks], dtype=np.float32)

    wf_max = float(np.percentile(wf_raw, 99)) if wf_raw.size else 1.0
    wf_norm = np.clip(wf_raw / max(wf_max, 0.02), 0.0, 1.0)

    # Global stats for auto style detection
    speech_ratio_global = float(np.mean(speech > 0.45)) if speech.size else 0.0
    audio_peak_rate = float(np.mean((rms_norm_01 > 0.72) | (onset > 0.45))) if rms_norm_01.size else 0.0

    return {
        "hop_sec": hop_sec,
        "duration": round(actual_bins * hop_sec, 3),
        "times": [round(i * hop_sec, 3) for i in range(actual_bins)],
        "rms": [round(float(x), 4) for x in rms_norm_01],
        "onset": [round(float(x), 4) for x in onset],
        "speech": [round(float(x), 4) for x in speech],
        "silence": [round(float(x), 1) for x in silence],
        "waveform": [round(float(x), 3) for x in wf_norm],
        "global": {
            "has_audio": 1.0,
            "speech_ratio": round(speech_ratio_global, 4),
            "audio_peak_rate": round(audio_peak_rate, 4),
            "mean_rms": round(float(np.mean(rms_norm_01)), 4),
        },
    }
