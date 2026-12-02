"""Multi-animal tracking with local contrast enhancement and conservative ID assignment."""
from dataclasses import dataclass, field
import math
import cv2
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment


@dataclass
class Track:
    track_id: int
    x: float
    y: float
    area: float
    intensity: float
    aspect: float
    points: list = field(default_factory=list)
    missed: int = 0
    active: bool = True


def enhance(gray: np.ndarray, clip_limit: float = 2.5, tile: int = 8) -> np.ndarray:
    """CLAHE enhances local contrast in bright and dark regions independently."""
    clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=(tile, tile))
    return clahe.apply(gray)


def detect_candidates(gray: np.ndarray, min_area: int, max_area: int,
                      clip_limit: float = 2.5, block_size: int = 41, c_value: int = 5):
    """Detect dark and bright blobs after local contrast normalization."""
    enhanced = enhance(gray, clip_limit=clip_limit)
    block_size = max(3, int(block_size) | 1)
    masks = [
        cv2.adaptiveThreshold(enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                              cv2.THRESH_BINARY_INV, block_size, c_value),
        cv2.adaptiveThreshold(enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                              cv2.THRESH_BINARY, block_size, c_value),
    ]
    kernel = np.ones((3, 3), np.uint8)
    candidates = []
    for mask in masks:
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            area = float(cv2.contourArea(contour))
            if area < min_area or area > max_area:
                continue
            m = cv2.moments(contour)
            if m["m00"] <= 0:
                continue
            x, y = m["m10"] / m["m00"], m["m01"] / m["m00"]
            bx, by, bw, bh = cv2.boundingRect(contour)
            roi = gray[max(0, by):by+bh, max(0, bx):bx+bw]
            intensity = float(np.mean(roi)) if roi.size else 0.0
            aspect = float(max(bw, bh) / max(1, min(bw, bh)))
            # Circularity helps distinguish compact animals from long edges.
            perimeter = cv2.arcLength(contour, True)
            circularity = float(4 * math.pi * area / (perimeter * perimeter)) if perimeter else 0.0
            item = {"x": x, "y": y, "area": area, "intensity": intensity,
                    "aspect": aspect, "circularity": circularity,
                    "bbox": (bx, by, bw, bh)}
            # Two threshold polarities can detect the same object; merge nearby centers.
            if not any(math.hypot(item["x"]-p["x"], item["y"]-p["y"]) < 4 for p in candidates):
                candidates.append(item)
    return candidates, enhanced


def _cost(track: Track, candidate: dict, max_distance: float) -> float:
    distance = math.hypot(candidate["x"] - track.x, candidate["y"] - track.y)
    if distance > max_distance:
        return 1e6
    area_ratio = abs(math.log((candidate["area"] + 1) / (track.area + 1)))
    intensity_delta = abs(candidate["intensity"] - track.intensity) / 255.0
    aspect_delta = abs(candidate["aspect"] - track.aspect) / max(1.0, track.aspect)
    return (distance / max_distance) * 0.58 + min(area_ratio, 2) * 0.17 + intensity_delta * 0.17 + min(aspect_delta, 2) * 0.08


def track_video(video_path: str, seeds: list[tuple[float, float]], frame_step: int = 1,
                min_area: int = 30, max_area: int = 5000, max_distance: float = 65,
                max_missed: int = 5, clip_limit: float = 2.5,
                progress=None):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError("動画を開けなかった。対応形式の動画か確認してね。")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    tracks = [Track(i+1, float(x), float(y), 150.0, 128.0, 1.3) for i, (x, y) in enumerate(seeds)]
    for t in tracks:
        t.points.append((0, t.x, t.y, True))
    rows = []
    frame_index = 0
    processed = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_index % frame_step != 0:
            frame_index += 1
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        # Clip limit is applied consistently to the detection image.
        candidates, _ = detect_candidates(gray, min_area, max_area, clip_limit=clip_limit)
        active = [t for t in tracks if t.active]
        assigned_tracks, assigned_candidates = set(), set()
        ambiguous_track_ids = set()
        if active and candidates:
            matrix = np.array([[_cost(t, c, max_distance) for c in candidates] for t in active])
            rr, cc = linear_sum_assignment(matrix)
            # Reject ambiguous matches rather than silently swapping IDs.
            for r, c in zip(rr, cc):
                if matrix[r, c] >= 1e5:
                    continue
                row_sorted = np.sort(matrix[:, c])
                if len(row_sorted) > 1 and row_sorted[1] - row_sorted[0] < 0.035:
                    # Two identities compete for the same detection: retire both IDs
                    # rather than risk assigning one animal to the other's track.
                    contenders = np.argsort(matrix[:, c])[:2]
                    ambiguous_track_ids.update(active[k].track_id for k in contenders)
                    continue
                col_sorted = np.sort(matrix[r, :])
                if len(col_sorted) > 1 and col_sorted[1] - col_sorted[0] < 0.025:
                    ambiguous_track_ids.add(active[r].track_id)
                    continue
                t, d = active[r], candidates[c]
                t.x, t.y = d["x"], d["y"]
                t.area, t.intensity, t.aspect = d["area"], d["intensity"], d["aspect"]
                t.missed = 0
                t.points.append((frame_index, t.x, t.y, True))
                assigned_tracks.add(t.track_id)
                assigned_candidates.add(c)
        for t in active:
            if t.track_id in ambiguous_track_ids:
                # Once identity becomes ambiguous, stop this track permanently.
                # This is conservative but prevents silent ID swaps after crossings.
                t.active = False
                t.missed += 1
                t.points.append((frame_index, np.nan, np.nan, False))
            elif t.track_id not in assigned_tracks:
                t.missed += 1
                t.points.append((frame_index, np.nan, np.nan, False))
                if t.missed > max_missed:
                    t.active = False
        for t in tracks:
            # Do not repeat a stale last-known position as a fresh detection.
            if t.points and t.points[-1][0] == frame_index:
                last = t.points[-1]
                x_value, y_value, detected = last[1], last[2], last[3]
            else:
                x_value, y_value, detected = np.nan, np.nan, False
            rows.append({"frame": frame_index, "time_s": frame_index / fps,
                         "id": t.track_id, "x_px": x_value, "y_px": y_value,
                         "detected": detected})
        processed += 1
        if progress and total:
            progress(min(frame_index / total, 1.0))
        frame_index += 1
    cap.release()
    df = pd.DataFrame(rows)
    return df, {"fps": fps, "frame_count": total, "processed_frames": processed}


def draw_seeds(frame: np.ndarray, seeds: list[tuple[float, float]]) -> np.ndarray:
    out = frame.copy()
    for i, (x, y) in enumerate(seeds, 1):
        cv2.circle(out, (int(x), int(y)), 12, (0, 220, 80), 2)
        cv2.putText(out, str(i), (int(x)+13, int(y)-10), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 220, 80), 2, cv2.LINE_AA)
    return out
