"""Web app. Start it with: tmotion app"""

import json
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

from tennis_motion.analyzer import SwingAnalyzer, default_bundle
from tennis_motion.kinematics import hand_speed
from tennis_motion.video import key_frames, write_overlay

st.set_page_config(page_title="Tennis Motion AI", page_icon="🎾", layout="wide")
st.title("Tennis Motion AI")
st.caption("Upload one swing, filmed from the front with the whole body in view.")


@st.cache_resource
def load_analyzer(version):  # `version` reloads the model after `tmotion promote`
    results = json.loads((default_bundle() / "results.json").read_text(encoding="utf-8"))
    return SwingAnalyzer.from_bundle(), results


try:
    results_file = default_bundle() / "results.json"
    analyzer, results = load_analyzer(results_file.stat().st_mtime if results_file.exists() else 0)
except FileNotFoundError:
    st.error("There's no trained model yet. Run `tmotion run`, then `tmotion promote latest`.")
    st.stop()

with st.sidebar:
    arm = st.radio("Racket arm", ["right", "left"], horizontal=True)
    mirrored = st.checkbox("Mirrored video", help="Tick this for selfie video and THETIS clips.")
    hand = {"right": "left", "left": "right"}[arm] if mirrored else arm
    stroke = st.selectbox("Stroke", ["auto", "forehand", "backhand", "serve"])
    st.divider()
    st.caption(
        f"Model: {results['name']} ({results['created']}). Stroke detection on unseen players: "
        f"{results['scores']['accuracy']:.0%} correct, on {results['clips']} practice swings "
        f"by {results['players']} players."
    )

file = st.file_uploader("Swing video", type=["mp4", "mov", "avi", "mkv", "webm"])
if not file:
    st.stop()


@st.cache_data(show_spinner="Tracking the player...", max_entries=5)
def run(data, suffix, hand, stroke, model):
    with tempfile.TemporaryDirectory() as d:
        src, dst = Path(d) / f"in{suffix}", Path(d) / "out.mp4"
        src.write_bytes(data)
        a = analyzer.video(src, hand, stroke)
        write_overlay(src, a, dst)
        return a, dst.read_bytes(), key_frames(src, a)


try:
    a, video, keys = run(file.getvalue(), Path(file.name).suffix, hand, stroke, results["created"])
except ValueError as e:
    st.error(str(e))
    st.stop()

left, right = st.columns([3, 2])
left.video(video, loop=True, autoplay=True, muted=True)
right.subheader(a.stroke.title())
right.caption("The racket arm is drawn in yellow. If it's the wrong arm, change the sidebar.")
if not a.phases:
    right.info("Only forehands get a full analysis. If this is one, choose it in the sidebar.")
    st.stop()

tips = [f for f in a.findings if f.tip]
right.markdown("**What to work on**" if tips else "Nothing stands out from the expert swings.")
for f in tips:
    right.markdown(f"- **{f.label}** ({f.value:.2f} {f.unit}). {f.tip}")
right.caption("The wording of the tips is a draft and hasn't been checked by a coach.")

for col, (name, img) in zip(st.columns(4), keys, strict=True):
    col.image(img, channels="BGR", caption=name)

st.subheader("Racket-hand speed")
s = hand_speed(a.swing.joints, a.swing.fps)
chart = pd.DataFrame({"seconds": [i / a.swing.fps for i in range(len(s))], "torso lengths/s": s})
st.line_chart(chart, x="seconds", y="torso lengths/s", height=220)

st.subheader("All measurements")
table = [
    {
        "Measurement": f.label,
        "You": round(f.value, 2),
        "Expert range": f"{f.low:.2f} to {f.high:.2f}",
        "Unit": f.unit,
        "Result": {"ok": "Inside", "low": "Below", "high": "Above"}[f.status],
        "Used for tips": "Yes" if f.used_for_tips else "No",
    }
    for f in a.findings
]
st.dataframe(pd.DataFrame(table), hide_index=True, width="stretch")
