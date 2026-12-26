"""Posture logic for Posture Guard.

classify() uses simple placeholder rules (angles compared with your calibrated
baseline) so the interface works end to end. Later, replace the body of
classify() with your trained Random Forest / SVM prediction.
"""
import math
import time
from collections import Counter, deque

# MediaPipe Pose landmark indices
L_SHOULDER, R_SHOULDER, L_HIP, R_HIP = 11, 12, 23, 24

PROFILES = {
    "Wheelchair / SCI": {"minutes": 15, "note": "Stricter, earlier alerts for higher pressure-ulcer risk"},
    "General": {"minutes": 45, "note": "Relaxed alerts for desk workers and students"},
}

FEATURE_KEYS = ("trunk_lean", "shoulder_tilt", "hip_tilt")


def extract_features(landmarks, width, height, min_visibility=0.5):
    """Return posture angles in degrees, or None if shoulders/hips are not clearly visible."""
    pts = {}
    for name, idx in (("ls", L_SHOULDER), ("rs", R_SHOULDER), ("lh", L_HIP), ("rh", R_HIP)):
        lm = landmarks[idx]
        if lm.visibility < min_visibility:
            return None
        pts[name] = (lm.x * width, lm.y * height)  # pixels, so angles are not distorted

    sh_mid = ((pts["ls"][0] + pts["rs"][0]) / 2, (pts["ls"][1] + pts["rs"][1]) / 2)
    hip_mid = ((pts["lh"][0] + pts["rh"][0]) / 2, (pts["lh"][1] + pts["rh"][1]) / 2)

    # Trunk lean: angle of the hip->shoulder line from vertical.
    # Positive = shoulders shifted toward the image right = person leaning to THEIR left.
    trunk_lean = math.degrees(math.atan2(sh_mid[0] - hip_mid[0], hip_mid[1] - sh_mid[1]))
    # Tilt of the shoulder / hip lines. Positive = person's left side is lower.
    shoulder_tilt = math.degrees(math.atan2(pts["ls"][1] - pts["rs"][1], pts["ls"][0] - pts["rs"][0]))
    hip_tilt = math.degrees(math.atan2(pts["lh"][1] - pts["rh"][1], pts["lh"][0] - pts["rh"][0]))
    return {"trunk_lean": trunk_lean, "shoulder_tilt": shoulder_tilt, "hip_tilt": hip_tilt}


def classify(feats, baseline=None, at_risk_deg=8.0, dangerous_deg=15.0):
    """PLACEHOLDER rules -> (label, reason). Replace with the trained classifier later."""
    base = baseline or {k: 0.0 for k in FEATURE_KEYS}
    dev = {k: feats[k] - base[k] for k in ("trunk_lean", "shoulder_tilt")}
    key = max(dev, key=lambda k: abs(dev[k]))
    worst = abs(dev[key])
    label = "Dangerous" if worst >= dangerous_deg else "At-Risk" if worst >= at_risk_deg else "Safe"
    side = "left" if dev[key] > 0 else "right"
    if key == "trunk_lean":
        reason = f"Leaning to your {side} ({worst:.0f}° from your baseline)"
    else:
        reason = f"Your {side} shoulder is lower ({worst:.0f}° from your baseline)"
    return label, reason


class Smoother:
    """Majority vote over the last N predictions, to stop flickering."""

    def __init__(self, n=15):
        self.buf = deque(maxlen=n)

    def update(self, label):
        self.buf.append(label)
        return Counter(self.buf).most_common(1)[0][0]


class PostureTracker:
    """Tracks how long the person has stayed in a risky posture and decides when to alert."""

    def __init__(self, threshold_s, cooldown_s=300):
        self.threshold_s = threshold_s
        self.cooldown_s = cooldown_s          # gap between escalating reminders
        self.risky_since = None
        self.snooze_until = 0.0
        self.dismissed = False

    def update(self, label, now=None):
        now = time.time() if now is None else now
        if label == "Safe":
            self.risky_since = None
            self.dismissed = False
        elif self.risky_since is None:
            self.risky_since = now
        elapsed = 0.0 if self.risky_since is None else now - self.risky_since
        alert = (self.risky_since is not None and elapsed >= self.threshold_s
                 and not self.dismissed and now >= self.snooze_until)
        level = 1 + int((elapsed - self.threshold_s) // self.cooldown_s) if alert else 0
        return {"elapsed": elapsed, "alert": alert, "level": level}

    def moved(self, now=None):
        self.risky_since = None
        self.dismissed = False
        self.snooze_until = 0.0

    def snooze(self, minutes, now=None):
        now = time.time() if now is None else now
        self.snooze_until = now + minutes * 60

    def dismiss(self):
        self.dismissed = True