"""Render tracked trajectories over the source video."""
import os
import tempfile

import cv2
import numpy as np
import pandas as pd

PALETTE = [
    (40, 220, 255), (255, 120, 40), (80, 230, 100), (220, 80, 220),
    (255, 220, 70), (80, 180, 255), (180, 255, 80), (255, 100, 150),
    (150, 150, 255), (100, 230, 230), (210, 170, 80), (180, 100, 255),
]


def render_overlay_video(video_path: str, tracks: pd.DataFrame,
                         trail_length: int = 0, show_ids: bool = True) -> str:
    """Write an MP4 with colored paths that grow as the source video plays.

    trail_length=0 keeps the complete path. Missing detections break the line.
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

    # Keep missing rows as None so a path is never drawn across a lost detection.
    paths = {}
    for track_id, group in tracks.groupby("id"):
        g = group.sort_values("frame")
        paths[int(track_id)] = [
            (
                int(row.frame),
                (int(round(row.x_px)), int(round(row.y_px)))
                if bool(row.detected) and np.isfinite(row.x_px) and np.isfinite(row.y_px)
                else None,
            )
            for row in g.itertuples()
        ]

    frame_index = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            for track_id, points in paths.items():
                color = PALETTE[(track_id - 1) % len(PALETTE)]
                visible = [
                    (f, point) for f, point in points
                    if f <= frame_index
                    and (trail_length <= 0 or f >= frame_index - trail_length)
                ]

                # Adjacent analyzed rows are connected only when both were detected.
                for (_, p0), (_, p1) in zip(visible, visible[1:]):
                    if p0 is not None and p1 is not None:
                        cv2.line(frame, p0, p1, color, 2, cv2.LINE_AA)

                current = next(
                    (point for f, point in reversed(points) if f == frame_index),
                    None,
                )
                if current is not None:
                    cv2.circle(frame, current, 7, color, -1, cv2.LINE_AA)
                    cv2.circle(frame, current, 10, (255, 255, 255), 1, cv2.LINE_AA)
                    if show_ids:
                        x, y = current
                        cv2.putText(
                            frame, f"ID {track_id}", (x + 10, y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2, cv2.LINE_AA,
                        )

            writer.write(frame)
            frame_index += 1
    finally:
        cap.release()
        writer.release()

    return output_path
