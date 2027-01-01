"""Hand features and a trained classifier shared by photos and live video."""
import numpy as np
import torch
from PIL import Image, ImageOps
from torch import nn

from .model import MODELS

WEIGHTS = MODELS / "photo_mlp.pt"
VERSION = "finger_geometry_v1"


def locate_photo(detector, image):
    """Keep proportions and retry close-up hands with extra space around the wrist."""
    square = ImageOps.pad(image, (512, 512), color="white")
    padded = ImageOps.expand(square, border=90, fill="white").resize((512, 512))
    for view in (square, ImageOps.mirror(square), padded, ImageOps.mirror(padded)):
        pts, status = detector.locate(view)
        if pts is not None or status == "请只伸一只手":
            return pts, status
    return None, "未检测到完整手势"


def features(pts):
    """Five measurements per finger from 21 landmarks. No pose templates."""
    fingers = pts[1:].reshape(5, 4, 3)
    base, mid, joint, tip = fingers.transpose(1, 0, 2)

    def norm(a):
        return np.maximum(np.linalg.norm(a, axis=-1), 1e-6)

    segments = np.diff(fingers, axis=1)
    length = norm(segments).sum(axis=1)
    palm = norm(pts[9] - pts[0])
    measures = np.stack([
        norm(tip - pts[0]) / norm(mid - pts[0]),
        norm(tip - base) / length,
        norm(tip - mid) / (norm(joint - mid) + norm(tip - joint)),
        norm(tip - pts[0]) / palm,
        norm(tip - pts[9]) / palm,
    ], axis=1)
    return torch.as_tensor(measures.flatten(), dtype=torch.float32)


def build_classifier():
    return nn.Sequential(nn.Linear(25, 32), nn.ReLU(), nn.Dropout(0.15),
                         nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 3))


def load_photo(path=WEIGHTS):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["version"] != VERSION or set(state["classes"]) != {"rock", "paper", "scissors"}:
        raise ValueError("Incompatible photo model")
    net = build_classifier()
    net.load_state_dict(state["state_dict"])
    return net.eval(), state["mean"], state["scale"], state["classes"]


def photo_scores(detector, image, bundle):
    pts, status = locate_photo(detector, image)
    if pts is None:
        return None, status
    return landmark_scores(pts, bundle)


def camera_mlp_scores(detector, frame, bundle):
    """Use one detection per square frame. The next frame provides a fresh retry."""
    pts, status = detector.locate(frame)
    if pts is None:
        return None, status
    return landmark_scores(pts, bundle)


@torch.inference_mode()
def landmark_scores(pts, bundle):
    net, mean, scale, labels = bundle
    x = (features(pts) - mean) / scale
    probs = net(x.unsqueeze(0))[0].softmax(0)
    if not torch.isfinite(probs).all() or probs.max() < 0.65:
        return None, "手势不明确"
    return dict(zip(labels, probs.tolist())), ""
