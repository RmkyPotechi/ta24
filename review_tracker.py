"""Semi-automatic multi-animal tracking with frame-level manual anchors."""
from __future__ import annotations

import math
import cv2
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment


def detect_candidates(gray: np.ndarray, min_area: int = 30, max_area: int = 5000,
                      clip_limit: float = 2.5, block_size: int = 41, c_value: int = 5):
    """Detect compact bright/dark blobs; returns centers and simple appearance features."""
    clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    block_size = max(3, int(block_size) | 1)
    kernel = np.ones((3, 3), np.uint8)
    found = []
    for polarity in (cv2.THRESH_BINARY_INV, cv2.THRESH_BINARY):
        mask = cv2.adaptiveThreshold(enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                     polarity, block_size, c_value)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            area = float(cv2.contourArea(contour))
            if not min_area <= area <= max_area:
                continue
            moments = cv2.moments(contour)
            if moments["m00"] <= 0:
                continue
            x = moments["m10"] / moments["m00"]
            y = moments["m01"] / moments["m00"]
            bx, by, bw, bh = cv2.boundingRect(contour)
            roi = gray[max(0, by):by + bh, max(0, bx):bx + bw]
            item = {
                "x": float(x), "y": float(y), "area": area,
                "intensity": float(np.mean(roi)) if roi.size else 0.0,
                "aspect": float(max(bw, bh) / max(1, min(bw, bh))),
            }
            if not any(math.hypot(item["x"] - old["x"], item["y"] - old["y"]) < 5
                       for old in found):
                found.append(item)
    return found


def track_video_review(video_path: str, seeds: list[tuple[float, float]],
                       corrections: dict[int, dict[int, tuple[float, float]]] | None = None,
                       min_area: int = 30, max_area: int = 5000,
                       max_distance: float = 70, max_missed: int = 30,
                       clip_limit: float = 2.5, progress=None):
    """Track from frame 0; manual anchors override IDs at their frame and seed later tracking.

    Corrections are {frame_index: {track_id: (x, y)}}. Re-running this function
    applies every anchor in chronological order and reconstructs all later points.
    """
    corrections = corrections or {}
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError("動画を開けなかった。")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    states = {}
    for tid, (x, y) in enumerate(seeds, 1):
        states[tid] = {"x": float(x), "y": float(y), "vx": 0.0, "vy": 0.0,
                       "area": 150.0, "intensity": 128.0, "aspect": 1.3, "missed": 0}
    rows = []
    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        detections = detect_candidates(gray, min_area, max_area, clip_limit)
        manual = {}\n        if frame_idx == 0:\n            manual.update({tid: point for tid, point in enumerate(seeds, 1)})\n        manual.update(corrections.get(frame_idx, {}))
        manual_detection_indices = set()
        assigned = {}

        # Manual anchors are authoritative at their exact frame.
        for tid_raw, point in manual.items():
            tid = int(tid_raw)
            if tid not in states:
                continue
            x, y = float(point[0]), float(point[1])
            st = states[tid]
            st["vx"], st["vy"] = x - st["x"], y - st["y"]
            st["x"], st["y"], st["missed"] = x, y, 0
            # Update appearance from a local patch without requiring a detector match.
            x0, x1 = max(0, int(x)-8), min(gray.shape[1], int(x)+9)
            y0, y1 = max(0, int(y)-8), min(gray.shape[0], int(y)+9)
            patch = gray[y0:y1, x0:x1]
            if patch.size:
                st["intensity"] = float(np.mean(patch))
            assigned[tid] = (x, y, True)
            if detections:
                nearest = min(range(len(detections)),
                              key=lambda j: math.hypot(detections[j]["x"]-x, detections[j]["y"]-y))
                if math.hypot(detections[nearest]["x"]-x, detections[nearest]["y"]-y) < 18:
                    manual_detection_indices.add(nearest)

        free_ids = [tid for tid in states if tid not in assigned]
        free_dets = [j for j in range(len(detections)) if j not in manual_detection_indices]
        if free_ids and free_dets:
            cost = np.full((len(free_ids), len(free_dets)), 1e6, dtype=float)
            for i, tid in enumerate(free_ids):
                st = states[tid]
                px, py = st["x"] + st["vx"], st["y"] + st["vy"]
                for j, det_idx in enumerate(free_dets):
                    d = detections[det_idx]
                    dist = math.hypot(d["x"]-px, d["y"]-py)
                    if dist > max_distance:
                        continue
                    area_delta = abs(math.log((d["area"]+1)/(st["area"]+1)))
                    intensity_delta = abs(d["intensity"]-st["intensity"])/255.0
                    aspect_delta = abs(d["aspect"]-st["aspect"])/max(1.0, st["aspect"])
                    cost[i, j] = (dist/max_distance)*0.68 + min(area_delta, 2)*0.12 + intensity_delta*0.12 + min(aspect_delta, 2)*0.08
            if cost.size:
                rr, cc = linear_sum_assignment(cost)
                for i, j in zip(rr, cc):
                    if cost[i, j] >= 1e5:
                        continue
                    tid, det_idx = free_ids[i], free_dets[j]
                    d, st = detections[det_idx], states[free_ids[i]]
                    nx, ny = d["x"], d["y"]
                    st["vx"], st["vy"] = nx-st["x"], ny-st["y"]
                    st["x"], st["y"] = nx, ny
                    st["area"], st["intensity"], st["aspect"] = d["area"], d["intensity"], d["aspect"]
                    st["missed"] = 0
                    assigned[tid] = (nx, ny, True)

        for tid, st in states.items():
            if tid not in assigned:
                st["missed"] += 1
                st["vx"] *= 0.65
                st["vy"] *= 0.65
                if st["missed"] <= max_missed:
                    st["x"] += st["vx"]
                    st["y"] += st["vy"]
                assigned[tid] = (np.nan, np.nan, False)
            x, y, detected = assigned[tid]
            rows.append({"frame": frame_idx, "time_s": frame_idx/fps, "id": tid,
                         "x_px": x, "y_px": y, "detected": detected,
                         "manual": tid in manual})
        frame_idx += 1
        if progress and total:
            progress(min(frame_idx/total, 1.0))
    cap.release()
    return pd.DataFrame(rows), {"fps": fps, "frame_count": total, "processed_frames": frame_idx}
