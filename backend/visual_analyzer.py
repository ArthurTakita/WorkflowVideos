from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Optional

import cv2
import numpy as np


def _colorfulness_metric(bgr: np.ndarray) -> float:
    """Hasler & Süsstrunk colorfulness metric normalized to [0..1]."""
    b, g, r = cv2.split(bgr.astype(np.float32))
    rg = np.abs(r - g)
    yb = np.abs(0.5 * (r + g) - b)
    std_root = np.sqrt(np.std(rg) ** 2 + np.std(yb) ** 2)
    mean_root = np.sqrt(np.mean(rg) ** 2 + np.mean(yb) ** 2)
    raw = std_root + 0.3 * mean_root
    return float(np.clip(raw / 85.0, 0.0, 1.0))


def _exposure_quality(gray: np.ndarray) -> float:
    """Score frame exposure & contrast [0..1], penalizing dark or blown-out frames."""
    mean_luma = float(np.mean(gray))
    std_luma = float(np.std(gray))

    # Ideal mean luminance roughly 65..185; sharply drop near 0 or 255
    if mean_luma < 15 or mean_luma > 245:
        luma_score = 0.05
    elif 65 <= mean_luma <= 185:
        luma_score = 1.0
    elif mean_luma < 65:
        luma_score = 0.05 + 0.95 * ((mean_luma - 15.0) / 50.0)
    else:
        luma_score = 0.05 + 0.95 * ((245.0 - mean_luma) / 60.0)

    contrast_score = float(np.clip(std_luma / 55.0, 0.0, 1.0))
    return float(np.clip(0.70 * luma_score + 0.30 * contrast_score, 0.0, 1.0))


def _load_face_cascade() -> Optional[cv2.CascadeClassifier]:
    try:
        xml_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        if xml_path.exists():
            clf = cv2.CascadeClassifier(str(xml_path))
            if not clf.empty():
                return clf
    except Exception:
        pass
    return None


def analyze_visual(
    video_path: str | Path,
    duration: float,
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> dict[str, Any]:
    """
    Sample frames sequentially with OpenCV at a lightweight rate (2 FPS for videos <= 20 min,
    1 FPS for longer videos) to extract:
    - scene_diff: shot change score (HSV histogram + pixel diff)
    - sharpness: normalized Laplacian variance
    - motion: frame-to-frame motion magnitude
    - exposure: luminance & contrast quality
    - colorfulness: visual richness
    - face: face detection presence (0 or 1)
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV não conseguiu abrir o vídeo: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if fps <= 0 or fps > 240:
        fps = 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or max(1, duration * fps))

    # Adaptive sample rate so long videos never overload CPU/RAM
    target_sample_fps = 2.0 if duration <= 1200 else 1.0
    frame_step = max(1, int(round(fps / target_sample_fps)))

    face_cascade = _load_face_cascade()

    times: list[float] = []
    scene_diff: list[float] = []
    sharpness: list[float] = []
    motion: list[float] = []
    exposure: list[float] = []
    colorfulness: list[float] = []
    face: list[float] = []
    border_edge_ratios: list[float] = []

    prev_gray: Optional[np.ndarray] = None
    prev_hist: Optional[np.ndarray] = None
    prev_border_edges: Optional[np.ndarray] = None

    frame_idx = 0
    sampled_idx = 0
    last_progress = -1.0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            if frame_idx % frame_step != 0:
                frame_idx += 1
                continue

            t_sec = frame_idx / fps

            # Downscale to max width 320 for speed
            h, w = frame.shape[:2]
            if w > 320:
                new_h = max(2, int(round(h * (320.0 / w))))
                small = cv2.resize(frame, (320, new_h), interpolation=cv2.INTER_AREA)
            else:
                small = frame

            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)

            # HSV histogram for scene-cut detection
            hist = cv2.calcHist([hsv], [0, 1], None, [24, 16], [0, 180, 0, 256])
            cv2.normalize(hist, hist, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)

            # Sharpness via Laplacian variance (normalized with log compression)
            lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            sharp_score = float(np.clip(np.log1p(lap_var) / np.log1p(700.0), 0.0, 1.0))

            exp_score = _exposure_quality(gray)
            col_score = _colorfulness_metric(small)

            if prev_gray is not None and prev_hist is not None:
                # Motion via normalized mean absolute difference
                diff_img = cv2.absdiff(gray, prev_gray)
                mot_raw = float(np.mean(diff_img)) / 255.0
                mot_score = float(np.clip(mot_raw * 5.0, 0.0, 1.0))

                # Scene cut combines histogram Bhattacharyya distance + raw frame change
                hist_dist = float(cv2.compareHist(prev_hist, hist, cv2.HISTCMP_BHATTACHARYYA))
                sc_score = float(np.clip(0.68 * hist_dist + 0.32 * mot_score, 0.0, 1.0))
            else:
                mot_score = 0.0
                sc_score = 0.0

            # Lightweight HUD/static-overlay heuristic on top/bottom strips (for gameplay detection)
            sh = gray.shape[0]
            strip_h = max(8, sh // 6)
            edges = cv2.Canny(gray, 80, 160)
            border_edges = np.vstack([edges[:strip_h, :], edges[-strip_h:, :]])
            if prev_border_edges is not None:
                overlap = np.logical_and(border_edges > 0, prev_border_edges > 0).sum()
                union = np.logical_or(border_edges > 0, prev_border_edges > 0).sum()
                border_edge_ratios.append(float(overlap / union) if union > 25 else 0.0)
            prev_border_edges = border_edges

            # Face detection every 2nd sampled frame to keep CPU light
            face_val = 0.0
            if face_cascade is not None and sampled_idx % 2 == 0:
                faces = face_cascade.detectMultiScale(
                    gray,
                    scaleFactor=1.18,
                    minNeighbors=4,
                    minSize=(26, 26),
                )
                face_val = 1.0 if len(faces) > 0 else 0.0
            elif face:
                face_val = face[-1]

            times.append(round(t_sec, 3))
            scene_diff.append(round(sc_score, 4))
            sharpness.append(round(sharp_score, 4))
            motion.append(round(mot_score, 4))
            exposure.append(round(exp_score, 4))
            colorfulness.append(round(col_score, 4))
            face.append(round(face_val, 1))

            prev_gray = gray
            prev_hist = hist
            sampled_idx += 1
            frame_idx += 1

            if progress_cb and total_frames > 0:
                pct = min(1.0, frame_idx / total_frames)
                if pct - last_progress >= 0.05:
                    last_progress = pct
                    progress_cb(pct, f"Analisando imagem ({int(pct * 100)}%)")
    finally:
        cap.release()

    if not times:
        times = [0.0]
        scene_diff = [0.0]
        sharpness = [0.5]
        motion = [0.0]
        exposure = [0.5]
        colorfulness = [0.5]
        face = [0.0]

    motion_arr = np.array(motion, dtype=np.float32)
    hud_stability = float(np.mean(border_edge_ratios)) if border_edge_ratios else 0.0

    return {
        "sample_fps": round(fps / frame_step, 3),
        "times": times,
        "scene_diff": scene_diff,
        "sharpness": sharpness,
        "motion": motion,
        "exposure": exposure,
        "colorfulness": colorfulness,
        "face": face,
        "global": {
            "motion_mean": round(float(np.mean(motion_arr)), 4),
            "motion_p90": round(float(np.percentile(motion_arr, 90)), 4),
            "face_ratio": round(float(np.mean(face)), 4),
            "colorfulness_mean": round(float(np.mean(colorfulness)), 4),
            "sharpness_mean": round(float(np.mean(sharpness)), 4),
            "hud_edge_stability": round(hud_stability, 4),
        },
    }
