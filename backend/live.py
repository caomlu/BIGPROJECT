"""Hand localization, pose evidence and per-session smoothing for live video."""
from collections import deque
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock
from time import monotonic
from urllib.request import urlopen

import numpy as np
from PIL import Image

ASSET = Path(__file__).resolve().parents[1] / "models/hand_landmarker.task"
URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
DIGEST = "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1"


def model_bytes():
    """Download once on first camera use. Never load an unverified task bundle."""
    if ASSET.exists():
        data = ASSET.read_bytes()
    else:
        with urlopen(URL, timeout=25) as response:
            data = response.read(10_000_000)
    if sha256(data).hexdigest() != DIGEST:
        raise ValueError("Invalid hand_landmarker.task checksum")
    if not ASSET.exists():
        ASSET.parent.mkdir(exist_ok=True, parents=True)
        with NamedTemporaryFile(dir=ASSET.parent, delete=False) as temp:
            temp.write(data)
        Path(temp.name).replace(ASSET)
    return data


class HandDetector:
    """One stateless IMAGE-mode detector shared between Streamlit sessions."""

    def __init__(self):
        import mediapipe as mp

        self.mp = mp
        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_buffer=model_bytes()),
            num_hands=2, min_hand_detection_confidence=0.5, min_hand_presence_confidence=0.6,
        )
        self.detector = mp.tasks.vision.HandLandmarker.create_from_options(options)
        self.lock = Lock()

    def locate(self, image):
        frame = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=np.array(image))
        with self.lock:
            hands = self.detector.detect(frame).hand_landmarks
        if not hands:
            return None, "未检测到手"
        if len(hands) != 1:
            return None, "请只伸一只手"
        pts = np.array([(p.x, p.y, p.z) for p in hands[0]])
        if np.ptp(pts[:, :2], axis=0).max() < 0.20:
            return None, "请靠近镜头"
        if (pts[:, :2] < 0).any() or (pts[:, :2] > 1).any():
            return None, "请露出完整手势"
        return pts, ""


def hand_crop(image, pts):
    """Keep the palm and fingers, then center them on a light square background."""
    import cv2

    rgb = np.asarray(image)
    xy = np.rint(pts[:, :2] * image.size).astype(np.int32)
    width = np.linalg.norm(xy[5] - xy[17])
    length = np.linalg.norm(xy[0] - xy[9])
    radius = max(4, round(max(width, length) * 0.20))
    mask = np.zeros(rgb.shape[:2], dtype=np.uint8)
    palm = cv2.convexHull(xy[[0, 1, 2, 5, 9, 13, 17]])
    cv2.fillConvexPoly(mask, palm, 255)
    fingers = [xy[i:i+4] for i in range(1, 21, 4)]
    cv2.polylines(mask, fingers, False, 255, thickness=2 * radius)
    cv2.polylines(mask, [palm], True, 255, thickness=2 * radius)
    x, y, w, h = cv2.boundingRect(mask)
    side = round(max(w, h) * 1.17)
    out = Image.new("RGB", (side, side), "white")
    box = (x, y, x + w, y + h)
    out.paste(image.crop(box), ((side-w)//2, (side-h)//2), Image.fromarray(mask).crop(box))
    return out


def pose_evidence(pts):
    """Compare continuous 3-D finger extension to three poses, ignoring the thumb."""
    fingers = pts[5:].reshape(4, 4, 3)
    norm = lambda a: np.linalg.norm(a, axis=-1)
    tip = fingers[:, -1]
    reach = norm(tip - pts[0]) / np.maximum(norm(fingers[:, 1] - pts[0]), 1e-6)
    path = norm(np.diff(fingers, axis=1)).sum(axis=1)
    straight = norm(tip - fingers[:, 0]) / np.maximum(path, 1e-6)
    extension = (0.75 * np.clip((reach - 1.05) / 0.20, 0, 1)
                 + 0.25 * np.clip((straight - 0.82) / 0.15, 0, 1))
    # Index, middle, ring and little finger, from folded (0) to extended (1).
    poses = {"rock": (0, 0, 0, 0), "scissors": (1, 1, 0, 0), "paper": (1, 1, 1, 1)}
    errors = np.array([np.square(extension - pose).sum() for pose in poses.values()])
    if errors.min() > 0.65:
        return None
    weights = np.exp(-3 * errors)
    return dict(zip(poses, weights / weights.sum()))


def live_scores(detector, image, classify):
    pts, status = detector.locate(image)
    if pts is None:
        return None, status
    pose = pose_evidence(pts)
    if pose is None:
        return None, "请调整手势"
    cnn, _ = classify(hand_crop(image, pts))
    # Allow clear finger geometry to outweigh a confident background-driven error.
    scores = {k: 0.70 * pose[k] + 0.30 * cnn[k] for k in cnn}
    if max(scores.values()) < 0.60:
        return None, "请调整手势"
    return scores, ""


class StableGesture:
    """Only new camera frames vote. A missing hand invalidates the round immediately."""

    def __init__(self):
        self.frames = deque(maxlen=3)
        self.last_time = 0
        self.last_id = None
        self.stable = None

    def update(self, frame_id, scores):
        now = monotonic()
        if scores is None or now - self.last_time > 1.5:
            self.frames.clear()
            self.stable = None
        if scores is None or self.last_id == frame_id:
            return self.stable
        self.last_time, self.last_id = now, frame_id
        self.frames.append(scores)
        winner = max(scores, key=scores.get)
        agreeing = [s for s in self.frames if max(s, key=s.get) == winner]
        if len(agreeing) >= 2:
            self.stable = {k: sum(s[k] for s in agreeing) / len(agreeing) for k in scores}
        elif len({max(s, key=s.get) for s in self.frames}) == 3:
            self.stable = None
        return self.stable


if __name__ == "__main__":
    model_bytes()
    print(f"Verified {ASSET}")
