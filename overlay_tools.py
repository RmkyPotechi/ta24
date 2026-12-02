"""Render tracked trajectories over the source video."""
import os
import tempfile
import cv2
import numpy as np
import pandas as pd

# BGR colors, distinct enough for common viewing conditions.
PALETTE = [
    (40, 220, 255), (255, 120, 40), (80, 230, 100), (220, 80, 220),
    (255, 220, 70), (80, 180, 255), (180, 255, 80), (255, 100, 150),
    (150, 150, 255), (100, 230, 230), (210, 170, 80), (180, 100, 255),
]


def render_overlay_video(video_path: str, tracks: pd.DataFrame,
                         trail_length: int = 0, show_ids: bool = True) -> str:
    """Create an MP4 with each animal's path drawn up to the current frame.

    trail_length=0 means keep the full path; otherwise show only the latest
    number of source frames. Gaps in detections are never bridged.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError("元動画を開けなかった。")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fd, output_path = tempfile.mkstemp(suffix="_trajectory_overlay.mp4")
    os.close(fd)
    writer = cv2.VideoWriter(
        output_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )
    if not writer.isOpened():
        cap.release()
        raise RuntimeError("MP4動画を書き出せなかった。")

    paths = {}
    for track_id, group in tracks.groupby("id"):
        g = group.sort_values("frame")
        paths[int(track_id)] = [
            (int(row.frame),
             (int(round(row.x_px)), int(round(row.y_px)))
             if bool(row.detected) and np.isfinite(row.x_px) and np.isfinite(row.y_px)
             else None)
            for row in g.itertuples()
        ]
                visible = [
                    (f, p) for f, p in points
                    if f <= frame_index and
                    (trail_length <= 0 or f >= frame_index - trail_length)
                ]
                # Missing detections remain as breaks; never bridge a gap.
                for (f0, p0), (f1, p1) in zip(visible, visible[1:]):
                    if p0 is not None and p1 is not None:
                        cv2.line(frame, p0, p1, color, 2, cv2.LINE_AA)
                current = next((p for f, p in reversed(points) if f == frame_index), None)
                if current is not None:
                    cv2.circle(frame, current, 7, color, -1, cv2.LINE_AA)
                    cv2.circle(frame, current, 10, (255, 255, 255), 1, cv2.LINE_AA)
                    if show_ids:
                        label = f"ID {track_id}"
                        x, y = current
                        cv2.putText(frame, label, (x + 10, y - 10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2,
                                    cv2.LINE_AA)
