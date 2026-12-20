import json
import os
import tempfile

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from streamlit_image_coordinates import streamlit_image_coordinates

from review_tracker import detect_candidates, track_video_review
from analysis_tools import analyze_tracks, trajectory_components
from overlay_tools import render_overlay_video

st.set_page_config(page_title="TA24 | TaniTrack", page_icon="🐌", layout="wide")
st.title("🐌 TA24 — TaniTrack")
st.caption("複数個体の半自動追跡・難所レビュー・フレーム単位の修正と再追跡")

for key, default in {
    "video_name": None, "video_bytes": None, "seeds": [], "corrections": {},
    "events": [], "result": None, "meta": None, "overlay_path": None,
}.items():
    if key not in st.session_state:
        st.session_state[key] = default


def video_frame(path, index):
    cap = cv2.VideoCapture(path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
    ok, frame = cap.read()
    cap.release()
    return frame if ok else None


def display_frame(frame, points=None, scale_limit=1000):
    out = frame.copy()
    if points:
        for tid, (x, y) in points.items():
            cv2.circle(out, (int(x), int(y)), 12, (0, 220, 80), 2)
            cv2.putText(out, str(tid), (int(x)+12, int(y)-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 220, 80), 2, cv2.LINE_AA)
    h, w = out.shape[:2]
    scale = min(1.0, scale_limit / w)
    if scale < 1:
        out = cv2.resize(out, (int(w*scale), int(h*scale)))
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB), scale


uploaded = st.file_uploader("解析する動画を選択", type=["mp4", "avi", "mov", "mkv", "mpeg", "mpg"])
if uploaded:
    if st.session_state.video_name != uploaded.name:
        st.session_state.video_name = uploaded.name
        st.session_state.video_bytes = uploaded.getvalue()
        st.session_state.seeds = []
        st.session_state.corrections = {}
        st.session_state.events = []
        st.session_state.result = None
        st.session_state.meta = None
        st.session_state.overlay_path = None
    suffix = os.path.splitext(uploaded.name)[1] or ".mp4"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(st.session_state.video_bytes)
        video_path = tmp.name
    cap = cv2.VideoCapture(video_path)
    ok, first = cap.read()
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()
    if not ok:
        st.error("動画を読み込めなかった。")
        st.stop()
    st.info(f"{uploaded.name} ｜ {first.shape[1]}×{first.shape[0]} px ｜ {fps:.2f} fps ｜ {frame_count} frames ｜ {frame_count/fps:.1f} 秒")

    with st.sidebar:
        st.header("追跡設定")
        min_area = st.number_input("検出最小面積 (px²)", min_value=1, max_value=50000, value=30)
        max_area = st.number_input("検出最大面積 (px²)", min_value=2, max_value=200000, value=5000)
        max_distance = st.slider("最大移動距離 (px/frame)", 10, 300, 70)
        max_missed = st.slider("見失い後も追跡を維持するフレーム数", 0, 300, 30)
        clip_limit = st.slider("局所コントラスト強調", 1.0, 6.0, 2.5, 0.1)

    st.header("1. 最初のフレームで個体を登録")
    st.write("個体の中心をクリックしてIDを割り当てる。登録順がID 1、2、3…になるよ。")
    seed_view, seed_scale = display_frame(first, {i+1: p for i, p in enumerate(st.session_state.seeds)})
    seed_click = streamlit_image_coordinates(Image.fromarray(seed_view), key="ta24_seed_click")
    s1, s2, s3 = st.columns(3)
    if seed_click is not None and s1.button("クリック位置を個体として追加"):
        st.session_state.seeds.append((seed_click["x"]/seed_scale, seed_click["y"]/seed_scale))
        st.session_state.result = None
        st.rerun()
    if s2.button("最後の個体を取り消す", disabled=not st.session_state.seeds):
        st.session_state.seeds.pop()
        st.session_state.result = None
        st.rerun()
    if s3.button("全個体をクリア"):
        st.session_state.seeds = []
        st.session_state.result = None
        st.rerun()
    st.write(f"登録済み：**{len(st.session_state.seeds)} 個体**")
    if st.session_state.seeds:
        st.dataframe(pd.DataFrame([{"ID": i+1, "X (px)": round(p[0],1), "Y (px)": round(p[1],1)} for i,p in enumerate(st.session_state.seeds)]), hide_index=True)

    st.header("2. 難所を登録")
    st.write("交差・接近・重なりなど、あとで確認したい区間を登録できる。自動検出だけに頼らず、気になった場面を自由に残してね。")
    e1, e2, e3 = st.columns([1,1,2])
    event_start = e1.number_input("開始フレーム", min_value=0, max_value=max(0,frame_count-1), value=0, step=1, key="event_start")
    event_end = e2.number_input("終了フレーム", min_value=0, max_value=max(0,frame_count-1), value=min(frame_count-1,30), step=1, key="event_end")
    event_name = e3.text_input("メモ（例：ID 2とID 5が接近）", key="event_name")
    if st.button("この区間を難所として登録", disabled=event_end < event_start):
        st.session_state.events.append({"start": int(event_start), "end": int(event_end), "note": event_name or "確認ポイント"})
        st.rerun()
    if st.session_state.events:
        st.dataframe(pd.DataFrame(st.session_state.events), hide_index=True, use_container_width=True)
        if st.button("難所登録をすべて削除"):
            st.session_state.events = []
            st.rerun()

    st.header("3. 自動追跡")
    st.write("登録した全個体を自動追跡する。手動修正を追加した場合は、最初から再計算して修正地点以降の軌跡を作り直す。")
    if st.button("▶ 自動追跡を実行 / 修正を反映して再追跡", type="primary", disabled=len(st.session_state.seeds)==0):
        bar = st.progress(0)
        try:
            with st.spinner("全フレームを解析中…"):
                df, meta = track_video_review(
                    video_path, st.session_state.seeds, st.session_state.corrections,
                    int(min_area), int(max_area), float(max_distance), int(max_missed),
                    float(clip_limit), bar.progress
                )
            st.session_state.result = df
            st.session_state.meta = meta
            st.session_state.overlay_path = None
            st.success("追跡・再追跡が完了したよ。")
        except Exception as exc:
            st.exception(exc)

    st.header("4. 難所レビュー・フレーム修正")
    st.write("フレームを選んで個体の正しい中心をクリックし、IDに位置を登録する。修正後に上の「再追跡」を押すと、そのフレームを基準に後続の追跡も作り直す。")
    if st.session_state.events:
        event_options = [f"{i+1}: {e['start']}–{e['end']}f / {e['note']}" for i,e in enumerate(st.session_state.events)]
        selected_event = st.selectbox("登録した難所から選ぶ", ["手動でフレーム指定"] + event_options)
    else:
        selected_event = "手動でフレーム指定"
    default_frame = 0
    if selected_event != "手動でフレーム指定":
        event_idx = int(selected_event.split(":")[0])-1
        default_frame = st.session_state.events[event_idx]["start"]
    review_frame = st.slider("確認するフレーム", 0, max(0,frame_count-1), min(default_frame, max(0,frame_count-1)), key="review_frame")
    current_frame = video_frame(video_path, review_frame)
    existing = st.session_state.corrections.get(int(review_frame), {})
    overlay_points = {int(k): tuple(v) for k,v in existing.items()}
    if current_frame is not None:
        review_view, review_scale = display_frame(current_frame, overlay_points)
        click = streamlit_image_coordinates(Image.fromarray(review_view), key=f"ta24_review_click_{review_frame}")
        ids = list(range(1, len(st.session_state.seeds)+1))
        chosen_id = st.selectbox("修正する個体ID", ids if ids else [1], key="correction_id")
        c1, c2 = st.columns(2)
        if click is not None and c1.button("この位置を選択IDの正しい位置として登録"):
            st.session_state.corrections.setdefault(int(review_frame), {})[int(chosen_id)] = (
                float(click["x"]/review_scale), float(click["y"]/review_scale))
            st.session_state.result = None
            st.rerun()
        if c2.button("このフレームの修正をすべて削除", disabled=not existing):
            st.session_state.corrections.pop(int(review_frame), None)
            st.session_state.result = None
            st.rerun()
    if st.session_state.corrections:
        correction_rows = []
        for f, mapping in sorted(st.session_state.corrections.items()):
            for tid, (x,y) in mapping.items():
                correction_rows.append({"frame": f, "ID": tid, "X (px)": round(x,1), "Y (px)": round(y,1)})
        st.dataframe(pd.DataFrame(correction_rows), hide_index=True, use_container_width=True)
        if st.button("すべての手動修正を削除"):
            st.session_state.corrections = {}
            st.session_state.result = None
            st.rerun()

    if st.session_state.result is not None:
        df = st.session_state.result
        st.header("5. 結果")
        detected = df[df["detected"]]
        st.metric("追跡点数", f"{len(detected):,} / {len(df):,}")
        st.caption("自動推定点と手動修正点を区別してCSVに出力できる。検出されなかったフレームは欠測として扱う。")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(9,6))
        for tid, group in df.groupby("id"):
            g = group[group["detected"]].sort_values("frame")
            if len(g):
                ax.plot(g["x_px"], g["y_px"], linewidth=1.2, label=f"ID {tid}")
                manual = g[g["manual"]]
                if len(manual):
                    ax.scatter(manual["x_px"], manual["y_px"], marker="s", s=35, label=f"ID {tid} manual")
        ax.invert_yaxis()
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_xlabel("X (px)")
        ax.set_ylabel("Y (px)")
        ax.grid(alpha=.2)
        ax.legend()
        st.pyplot(fig)
        st.download_button("軌跡CSVを保存", df.to_csv(index=False).encode("utf-8-sig"),
                           "ta24_trajectories.csv", "text/csv")
        project = {"video_name": uploaded.name, "seeds": st.session_state.seeds,
                   "corrections": {str(k): {str(t): list(p) for t,p in v.items()} for k,v in st.session_state.corrections.items()},
                   "events": st.session_state.events}
        st.download_button("解析プロジェクト設定を保存 (JSON)", json.dumps(project, ensure_ascii=False, indent=2).encode("utf-8"),
                           "ta24_project.json", "application/json")
        st.subheader("移動量解析")
        a,b,c = st.columns(3)
        px = a.number_input("既知の長さに対応するpx", min_value=0.001, value=100.0)
        real = b.number_input("実際の長さ", min_value=0.000001, value=1.0)
        unit = c.selectbox("単位", ["mm","cm","m"])
        angle = st.number_input("X軸角度（度）", value=0.0, step=1.0)
        if st.button("移動量を計算"):
            ppu = px/real
            st.session_state.analysis_summary = analyze_tracks(df, ppu, unit, angle)
            st.session_state.analysis_components = trajectory_components(df, ppu, angle)
        if st.session_state.get("analysis_summary") is not None:
            st.dataframe(st.session_state.analysis_summary, use_container_width=True, hide_index=True)
            st.download_button("個体別解析CSV", st.session_state.analysis_summary.to_csv(index=False).encode("utf-8-sig"),
                               "ta24_analysis.csv", "text/csv")
            st.download_button("区間別XY成分CSV", st.session_state.analysis_components.to_csv(index=False).encode("utf-8-sig"),
                               "ta24_components.csv", "text/csv")
        with st.expander("軌跡付き動画の生成"):
            if st.button("MP4を生成"):
                try:
                    st.session_state.overlay_path = render_overlay_video(video_path, df, 0, True)
                except Exception as exc:
                    st.exception(exc)
            if st.session_state.overlay_path and os.path.exists(st.session_state.overlay_path):
                st.video(st.session_state.overlay_path)
                with open(st.session_state.overlay_path, "rb") as f:
                    st.download_button("軌跡付きMP4を保存", f.read(), "ta24_overlay.mp4", "video/mp4")
else:
    st.markdown("### 基本の流れ")
    st.markdown("1. 動画を読み込み、最初のフレームで個体をクリックしてIDを付ける。\n2. 交差・接近などの難所を登録する。\n3. 自動追跡を実行する。\n4. 難所をあとから確認し、必要なフレームで位置・IDを修正する。\n5. 修正を反映して再追跡し、CSV・解析結果を出力する。")
    st.info("動画・解析データはブラウザ上のローカルStreamlitアプリ内で処理する。まずは短い動画で結果を確認してね。")
