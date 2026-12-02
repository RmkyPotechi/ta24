import os
import tempfile
import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from streamlit_image_coordinates import streamlit_image_coordinates
from tracker import track_video, draw_seeds, detect_candidates
from analysis_tools import analyze_tracks, trajectory_components
from overlay_tools import render_overlay_video

st.set_page_config(page_title="TaniTrack | 生物行動解析", page_icon="🐌", layout="wide")
st.title("🐌 TaniTrack")
st.caption("複数個体の追跡・軌跡保存・移動量解析を行うローカル動画解析アプリ")

with st.sidebar:
    st.header("解析設定")
    st.markdown("動画を読み込み、最初のフレームで追跡する個体をクリックして指定するよ。")
    frame_step = st.number_input("何フレームごとに解析する？", min_value=1, max_value=120, value=1)
    min_area = st.number_input("検出する物体の最小面積 (px²)", min_value=1, value=30)
    max_area = st.number_input("検出する物体の最大面積 (px²)", min_value=2, value=5000)
    max_distance = st.slider("1回の解析間に許容する最大移動距離 (px)", 10, 300, 65)
    max_missed = st.slider("見失いを許容する解析回数", 0, 30, 5)
    clip_limit = st.slider("局所コントラスト強調 (CLAHE)", 1.0, 6.0, 2.5, 0.1)

uploaded = st.file_uploader("解析する動画を選択", type=["mp4", "avi", "mov", "mkv", "mpeg", "mpg"])
if uploaded:
    suffix = os.path.splitext(uploaded.name)[1] or ".mp4"
    if st.session_state.get("video_name") != uploaded.name:
        st.session_state.seeds = []
        st.session_state.result = None
        st.session_state.overlay_path = None
        st.session_state.video_name = uploaded.name
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as f:
        f.write(uploaded.getbuffer())
        video_path = f.name
    cap = cv2.VideoCapture(video_path)
    ok, first = cap.read()
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()
    if not ok:
        st.error("動画の最初のフレームを読み込めなかった。")
        st.stop()
    h, w = first.shape[:2]
    scale = min(1.0, 1100 / w)
    display = cv2.resize(first, (int(w*scale), int(h*scale))) if scale < 1 else first.copy()
    st.info(f"動画: {w}×{h}px / {fps:.2f} fps / 約{frame_count/fps:.1f}秒")
    st.subheader("1. 追跡する個体を指定")
    st.write("手動で中心をクリックするか、自動検出候補から個体を選択できるよ。自動検出は候補提示なので、誤検出を選ばないように確認してね。")
    auto_on = st.checkbox("自動検出候補を表示", value=False)
    auto_candidates = []
    if auto_on:
        auto_candidates, _ = detect_candidates(cv2.cvtColor(first, cv2.COLOR_BGR2GRAY),
                                                int(min_area), int(max_area),
                                                clip_limit=float(clip_limit))
        auto_candidates = sorted(auto_candidates, key=lambda d: d["area"], reverse=True)[:100]
        auto_display = display.copy()
        for i, d in enumerate(auto_candidates, 1):
            px, py = int(d["x"]*scale), int(d["y"]*scale)
            cv2.circle(auto_display, (px, py), 9, (255, 180, 0), 2)
            cv2.putText(auto_display, str(i), (px+8, py-8), cv2.FONT_HERSHEY_SIMPLEX,
                        0.45, (255, 180, 0), 1, cv2.LINE_AA)
        st.image(cv2.cvtColor(auto_display, cv2.COLOR_BGR2RGB), caption="自動検出候補（番号付き）")
        if auto_candidates:
            selected = st.multiselect("追跡対象にする候補番号", list(range(1, len(auto_candidates)+1)))
            if st.button("選択した自動検出候補を追加", disabled=len(selected)==0):
                for idx in selected:
                    d = auto_candidates[idx-1]
                    st.session_state.seeds.append((d["x"], d["y"]))
                st.rerun()
        else:
            st.warning("候補が見つからなかった。面積設定を調整するか、手動指定してね。")
    st.write("または、画像上の個体の中心をクリックして手動指定。")
    shown = draw_seeds(display, [(x*scale, y*scale) for x, y in st.session_state.seeds])
    clicked = streamlit_image_coordinates(Image.fromarray(cv2.cvtColor(shown, cv2.COLOR_BGR2RGB)), key="seed_click")
    c1, c2 = st.columns(2)
    if clicked is not None and c1.button("クリック位置を個体として追加"):
        st.session_state.seeds.append((clicked["x"]/scale, clicked["y"]/scale))
        st.rerun()
    if c2.button("指定をすべてクリア"):
        st.session_state.seeds = []
        st.rerun()
    st.write("指定済み個体:", len(st.session_state.seeds))
    if st.session_state.seeds:
        st.dataframe(pd.DataFrame([{"個体ID": i+1, "開始X (px)": round(p[0],1), "開始Y (px)": round(p[1],1)} for i,p in enumerate(st.session_state.seeds)]), hide_index=True)
    if st.button("▶ 追跡を開始", type="primary", disabled=len(st.session_state.seeds)==0):
        st.session_state.overlay_path = None
        bar = st.progress(0)
        with st.spinner("動画を解析中… 動画の長さ・解像度によって時間がかかるよ。"):
            try:
                df, meta = track_video(video_path, st.session_state.seeds, int(frame_step),
                                       int(min_area), int(max_area), float(max_distance),
                                       int(max_missed), float(clip_limit), bar.progress)
                st.session_state.result = df
                st.session_state.meta = meta
                st.session_state.video_path = video_path
            except Exception as e:
                st.exception(e)
    if st.session_state.get("result") is not None:
        df = st.session_state.result
        st.success(f"追跡完了：{df['id'].nunique()}個体 / {len(df):,}行")
        st.subheader("2. 動画に軌跡を重ねて表示")
        st.write("個体ごとに色分けした軌跡を、動画の時間経過に合わせて描画するよ。")
        ov1, ov2 = st.columns([2, 1])
        trail_mode = ov1.selectbox("表示する軌跡の長さ", ["最初から最後まで", "直近5秒", "直近10秒"])
        show_ids = ov2.checkbox("個体IDを表示", value=True)
        if st.button("動画に軌跡を重ねて生成", type="primary"):
            try:
                fps_for_overlay = float(st.session_state.meta.get("fps", 30.0))
                trail_frames = (0 if trail_mode == "最初から最後まで"
                                else int(fps_for_overlay * (5 if trail_mode == "直近5秒" else 10)))
                with st.spinner("軌跡を動画に描画中… 動画の長さによって時間がかかるよ。"):
                    st.session_state.overlay_path = render_overlay_video(
                        st.session_state.video_path, df, trail_frames, show_ids
                    )
                    st.session_state.overlay_mode = (trail_mode, show_ids)
            except Exception as e:
                st.exception(e)
        if st.session_state.get("overlay_path") and os.path.exists(st.session_state.overlay_path):
            st.video(st.session_state.overlay_path)
            with open(st.session_state.overlay_path, "rb") as overlay_file:
                st.download_button("軌跡付き動画をMP4で保存", overlay_file.read(),
                                   "tani_track_overlay.mp4", "video/mp4")
        st.subheader("2. 軌跡の確認")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(10, 6))
        for tid, g in df[df.detected].groupby("id"):
            g = g.sort_values("frame")
            ax.plot(g.x_px, g.y_px, linewidth=1.5, label=f"ID {tid}")
            ax.scatter(g.x_px.iloc[0], g.y_px.iloc[0], marker="o", s=35)
            ax.scatter(g.x_px.iloc[-1], g.y_px.iloc[-1], marker="x", s=45)
        ax.invert_yaxis()
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_xlabel("X (pixel)")
        ax.set_ylabel("Y (pixel)")
        ax.legend()
        ax.grid(alpha=.2)
        st.pyplot(fig)
        st.download_button("軌跡データをCSV保存", df.to_csv(index=False).encode("utf-8-sig"),
                           "tani_track_trajectories.csv", "text/csv")
        st.subheader("3. 軌跡解析")
        st.write("動画内の既知の長さを使ってスケールを校正する。例：画面上で100 pxが実際の1 cmなら、px/単位=100。")
        a, b, c = st.columns(3)
        known_px = a.number_input("既知の長さに対応するピクセル数", min_value=0.001, value=100.0)
        real_length = b.number_input("その実際の長さ", min_value=0.000001, value=1.0)
        unit = c.selectbox("長さの単位", ["mm", "cm", "m"])
        angle = st.number_input("X軸の角度 (度・画像右向きから反時計回り)", value=0.0, step=1.0)
        st.caption("画像座標は右向きが+X、下向きが+Y。解析では通常の直交座標に合わせてYを上向きに変換するよ。")
        if st.button("個体ごとの移動量を計算"):
            scale_ppu = known_px / real_length
            summary = analyze_tracks(df, scale_ppu, unit, angle)
            components = trajectory_components(df, scale_ppu, angle)
            st.session_state.summary = summary
            st.session_state.components = components
        if st.session_state.get("summary") is not None:
            st.dataframe(st.session_state.summary, use_container_width=True, hide_index=True)
            st.download_button("個体別解析結果をCSV保存",
                               st.session_state.summary.to_csv(index=False).encode("utf-8-sig"),
                               "tani_track_analysis.csv", "text/csv")
            st.download_button("各区間のX・Y成分をCSV保存",
                               st.session_state.components.to_csv(index=False).encode("utf-8-sig"),
                               "tani_track_components.csv", "text/csv")
        st.warning("注意：これは初期版。局所コントラスト強調と位置・面積・明るさによるID対応付けを使うけど、個体同士が完全に重なる／長時間隠れる場合にIDを数学的に保証することはできない。曖昧な対応は誤ったID割当てを避けるため欠測として扱う。解析結果は動画と軌跡を見比べて確認してね。")
else:
    st.markdown("### できること")
    st.markdown("- **複数個体の指定**：最初のフレームで個体をクリックしてIDを固定")
    st.markdown("- **明暗差への対応**：CLAHEによる局所コントラスト強調＋明物体・暗物体の両方を検出")
    st.markdown("- **軌跡の可視化・保存**：個体別の軌跡を描画し、CSVで保存")
    st.markdown("- **移動量解析**：総移動距離、始点と終点の変位、指定XY軸方向の成分を計算")
    st.markdown("- **実長さへの換算**：既知の長さを使ってpxをmm・cm・mに換算")
    st.info("左側の設定を調整しながら、まずは短い動画で試してみてね。")
