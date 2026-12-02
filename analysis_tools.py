"""Trajectory measurements in a user-defined coordinate system."""
import numpy as np
import pandas as pd


def analyze_tracks(df: pd.DataFrame, pixels_per_unit: float, unit: str,
                   axis_angle_deg: float = 0.0) -> pd.DataFrame:
    """x-axis is rotated counter-clockwise from image-right; y-axis is its +90° axis."""
    theta = np.deg2rad(axis_angle_deg)
    ex = np.array([np.cos(theta), np.sin(theta)])
    ey = np.array([-np.sin(theta), np.cos(theta)])
    results = []
    frame_steps = np.diff(np.sort(df["frame"].unique()))
    expected_step = int(np.median(frame_steps)) if len(frame_steps) else 1
    for track_id, group in df[df["detected"]].groupby("id"):
        points = group.sort_values("frame")[["x_px", "y_px"]].dropna().to_numpy(float)
        if len(points) < 2:
            continue
        delta = np.diff(points, axis=0)
        step_lengths = np.linalg.norm(delta, axis=1)
        frames = group.sort_values("frame")["frame"].to_numpy()
        valid_segments = np.diff(frames) == expected_step
        total_px = float(step_lengths[valid_segments].sum())
        net = points[-1] - points[0]
        # Image y grows downward. Convert to Cartesian y-up before axis projection.
        cart_delta = np.array([net[0], -net[1]])
        cart_steps = delta.copy()
        cart_steps[:, 1] *= -1
        comp_x = float(np.dot(cart_delta, ex))
        comp_y = float(np.dot(cart_delta, ey))
        results.append({
            "個体ID": int(track_id),
            "解析点数": int(len(points)),
            f"総移動距離 ({unit})": total_px / pixels_per_unit,
            f"始点→終点 X成分 ({unit})": comp_x / pixels_per_unit,
            f"始点→終点 Y成分 ({unit})": comp_y / pixels_per_unit,
            f"始点→終点 直線距離 ({unit})": float(np.linalg.norm(net)) / pixels_per_unit,
            "移動効率 (直線距離/総距離)": float(np.linalg.norm(net) / total_px) if total_px else 0.0,
        })
    return pd.DataFrame(results)


def trajectory_components(df: pd.DataFrame, pixels_per_unit: float,
                          axis_angle_deg: float = 0.0) -> pd.DataFrame:
    theta = np.deg2rad(axis_angle_deg)
    ex = np.array([np.cos(theta), np.sin(theta)])
    ey = np.array([-np.sin(theta), np.cos(theta)])
    rows = []
    frame_steps = np.diff(np.sort(df["frame"].unique()))
    expected_step = int(np.median(frame_steps)) if len(frame_steps) else 1
    for track_id, group in df[df["detected"]].groupby("id"):
        g = group.sort_values("frame")
        pts = g[["x_px", "y_px"]].to_numpy(float)
        frames = g["frame"].to_numpy()
        for i in range(1, len(pts)):
            if frames[i] - frames[i-1] != expected_step:
                continue
            d = pts[i] - pts[i-1]
            cart = np.array([d[0], -d[1]]) / pixels_per_unit
            rows.append({"個体ID": int(track_id), "frame": int(g.iloc[i]["frame"]),
                         "time_s": float(g.iloc[i]["time_s"]),
                         "X成分": float(np.dot(cart, ex)),
                         "Y成分": float(np.dot(cart, ey))})
    return pd.DataFrame(rows)
