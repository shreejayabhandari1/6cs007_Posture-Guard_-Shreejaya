"""Posture Guard - Streamlit interface.  Run with:  streamlit run app.py"""
import os
import time

import cv2
import mediapipe as mp
import pandas as pd
import streamlit as st

from posture_logic import FEATURE_KEYS, PROFILES, PostureTracker, Smoother, classify, extract_features

POSE_COMPLEXITY = 1        # 2 = Heavy model (used by the MultiPosture dataset) but slower
CALIBRATION_SECONDS = 5

st.set_page_config(page_title="Posture Guard", layout="wide")
S = st.session_state
S.setdefault("running", False)
S.setdefault("baseline", None)
S.setdefault("calib_until", 0.0)
S.setdefault("calib_samples", [])
S.setdefault("events", [])
S.setdefault("tracker", None)
S.setdefault("smoother", None)
S.setdefault("camera_error", None)
S.setdefault("last_alert_level", 0)


def fmt(seconds):
    return f"{int(seconds // 60):02d}:{int(seconds % 60):02d}"


def log(event, detail=""):
    S.events.append({"Time": time.strftime("%H:%M:%S"), "Event": event, "Detail": detail})


# ---------- button callbacks (they run before the page redraws) ----------
def start():
    profile = S.profile_choice
    S.tracker = PostureTracker(S[f"minutes_{profile}"] * 60)
    S.smoother = Smoother()
    S.camera_error = None
    S.last_alert_level = 0
    S.running = True
    log("Session started", f"Profile: {profile}, alert after {S[f'minutes_{profile}']:g} min")


def stop():
    S.running = False
    log("Session stopped")


def calibrate():
    S.calib_samples = []
    S.calib_until = time.time() + CALIBRATION_SECONDS


def moved():
    if S.tracker:
        S.tracker.moved()
        log("Action", "I have moved")


def snooze():
    if S.tracker:
        S.tracker.snooze(5)
        log("Action", "Snoozed 5 min")


def dismiss():
    if S.tracker:
        S.tracker.dismiss()
        log("Action", "Dismissed")


# ---------- sidebar: setup ----------
with st.sidebar:
    st.title("Posture Guard")
    st.subheader("1. Choose your profile")
    profile = st.radio("Profile", list(PROFILES), key="profile_choice", disabled=S.running,
                       captions=[p["note"] for p in PROFILES.values()])
    st.number_input("Alert after (minutes)", min_value=0.1, step=1.0,
                    value=float(PROFILES[profile]["minutes"]), key=f"minutes_{profile}", disabled=S.running)
    st.subheader("2. Calibrate")
    st.caption(f"Sit in your normal position for {CALIBRATION_SECONDS} seconds.")
    st.button("Start calibration", on_click=calibrate, disabled=not S.running)
    st.subheader("3. Monitor")
    c1, c2 = st.columns(2)
    c1.button("Start monitoring", type="primary", on_click=start, disabled=S.running)
    c2.button("Stop", on_click=stop, disabled=not S.running)
    st.caption("Video stays on this device. Nothing is recorded.")

if S.camera_error:
    st.error(S.camera_error)

tab_live, tab_hist = st.tabs(["Live monitoring", "Session history"])

# ---------- history tab ----------
with tab_hist:
    df = pd.DataFrame(S.events)
    if df.empty:
        st.info("No events yet. Start monitoring to build a session log.")
    else:
        k1, k2 = st.columns(2)
        k1.metric("Events logged", len(df))
        k2.metric("Alerts sent", int((df["Event"] == "Alert").sum()))
        st.dataframe(df)
        st.download_button("Download log (CSV)", df.to_csv(index=False), "posture_log.csv", "text/csv")
        st.caption("Numbers only. No video is stored. Refreshes when you press Stop.")

# ---------- live tab layout ----------
with tab_live:
    left, right = st.columns([2, 1])
    with left:
        frame_ph = st.empty()
        m1, m2, m3 = st.columns(3)
        lean_ph, shoulder_ph, hip_ph = m1.empty(), m2.empty(), m3.empty()
    with right:
        status_ph = st.empty()
        timer_ph = st.empty()
        quality_ph = st.empty()
        alert_ph = st.empty()
        st.markdown("**If you get an alert**")
        a1, a2, a3 = st.columns(3)
        a1.button("I have moved", on_click=moved, disabled=not S.running)
        a2.button("Snooze 5 min", on_click=snooze, disabled=not S.running)
        a3.button("Dismiss", on_click=dismiss, disabled=not S.running)

    if not S.running:
        frame_ph.info("Camera preview appears here. Press Start monitoring in the sidebar.")
        status_ph.metric("Current posture", "-")


def run_camera():
    backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
    cap = cv2.VideoCapture(0, backend)
    if not cap.isOpened():
        S.running = False
        S.camera_error = "Could not open the camera. Close other apps that use it, or change VideoCapture(0) to VideoCapture(1)."
        st.rerun()
    mp_pose, mp_draw = mp.solutions.pose, mp.solutions.drawing_utils
    tracker, smoother = S.tracker, S.smoother
    last_label, frame_i = None, 0
    try:
        with mp_pose.Pose(model_complexity=POSE_COMPLEXITY) as pose:
            while S.running:
                ok, frame = cap.read()
                if not ok:
                    quality_ph.warning("Camera stopped sending frames.")
                    break
                h, w = frame.shape[:2]
                result = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                feats = None
                if result.pose_landmarks:
                    mp_draw.draw_landmarks(frame, result.pose_landmarks, mp_pose.POSE_CONNECTIONS)
                    feats = extract_features(result.pose_landmarks.landmark, w, h)
                frame_ph.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), width="stretch")
                now = time.time()

                # calibration: average the angles over a few seconds
                if feats and now < S.calib_until:
                    S.calib_samples.append(feats)
                if S.calib_until and now >= S.calib_until:
                    if S.calib_samples:
                        n = len(S.calib_samples)
                        S.baseline = {k: sum(f[k] for f in S.calib_samples) / n for k in FEATURE_KEYS}
                        log("Calibration", "Baseline saved")
                    S.calib_until, S.calib_samples = 0.0, []

                frame_i += 1
                if feats is None:                      # FR10: no misleading alerts
                    if frame_i % 5 == 0:
                        quality_ph.warning("Can't see your shoulders and hips clearly. Move into view or improve the lighting.")
                    continue

                label_raw, reason = classify(feats, S.baseline)
                label = smoother.update(label_raw)
                info = tracker.update(label, now)
                if label != last_label:
                    log("Posture", label)
                    last_label = label
                if info["alert"] and info["level"] != S.last_alert_level:
                    log("Alert", f"Level {info['level']}: {reason}")
                    S.last_alert_level = info["level"]
                if not info["alert"]:
                    S.last_alert_level = 0

                if frame_i % 5 == 0:                   # update text widgets less often than video
                    with status_ph.container():
                        st.metric("Current posture", label)
                        st.caption(reason if label != "Safe" else "Within your normal range")
                    thr = tracker.threshold_s
                    timer_ph.progress(min(info["elapsed"] / thr, 1.0),
                                      text=f"Time in risky posture {fmt(info['elapsed'])} / alert at {fmt(thr)}")
                    if now < S.calib_until:
                        quality_ph.info("Calibrating... sit in your normal position.")
                    else:
                        quality_ph.caption("Calibrated" if S.baseline else "Not calibrated yet (using default angles)")
                    lean_ph.metric("Trunk lean", f"{feats['trunk_lean']:+.0f}°")
                    shoulder_ph.metric("Shoulder tilt", f"{feats['shoulder_tilt']:+.0f}°")
                    hip_ph.metric("Hip tilt", f"{feats['hip_tilt']:+.0f}°")
                    if info["alert"]:
                        alert_ph.error(f"**Time to reposition.** {reason}. In a risky posture for {fmt(info['elapsed'])}. "
                                       f"Reminder level {info['level']}.")
                    else:
                        alert_ph.empty()
    finally:
        cap.release()


if S.running:
    run_camera()