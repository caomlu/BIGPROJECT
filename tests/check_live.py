"""Repeatable camera stress check. Does not open any physical device."""
import io
import sys
from collections import Counter
from pathlib import Path
from time import perf_counter

import torch
from PIL import Image, ImageDraw, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.experiment_data import LABELS, read_manifest
from backend.live import HandDetector, StableGesture, live_scores
from backend.model import MODELS, load_checkpoint
from backend.photo import camera_mlp_scores, load_photo


def background():
    canvas = Image.new("RGB", (384, 384), "#c4c7cd")
    draw = ImageDraw.Draw(canvas)
    for x in range(0, 384, 36):
        draw.rectangle((x, 0, x + 14, 200), fill="#f9e4d3")
    draw.rectangle((0, 200, 384, 384), fill="#775544")
    draw.rectangle((242, 120, 378, 268), fill="#333344")
    draw.rectangle((5, 160, 105, 290), fill="#787d6a")
    return canvas


def simulate(image, condition):
    if condition in ("plain", "mirror"):
        frame = image.resize((384, 384))
        if condition == "mirror":
            frame = ImageOps.mirror(frame)
    else:
        small = image.resize((226, 226))
        frame = background() if condition == "clutter" else Image.new("RGB", (384, 384), "white")
        mask = small.convert("L").point(lambda x: 255 if x < 240 else 0)
        frame.paste(small, (52, 112), mask)
    stream = io.BytesIO()
    frame.save(stream, "JPEG", quality=90)
    return Image.open(stream).convert("RGB")


def check_smoothing():
    tracker = StableGesture()
    a = {"rock": .9, "paper": .1}
    b = {"rock": .1, "paper": .9}
    assert tracker.update(0, a) is None
    assert tracker.update(0, a) is None  # UI rerun, same camera frame
    assert tracker.update(1, a) == a
    assert tracker.update(2, b) == a  # One outlier should not flip the label.
    assert tracker.update(3, b) == b
    assert tracker.update(4, None) is None
    assert tracker.update(5, b) is None


@torch.inference_mode()
def main():
    check_smoothing()
    torch.set_num_threads(4)
    model, transform, info = load_checkpoint(MODELS / "exp3_augment.pt")
    mlp = load_photo()
    detector = HandDetector()

    def classify(image):
        logits = model(transform(image).unsqueeze(0))
        return dict(zip(info["classes"], logits.softmax(1)[0].tolist())), 0

    samples = read_manifest()[0]["val"][::6]
    # Include localization in both timings, exclude file decoding and UI refresh.
    methods = {
        "fusion": lambda frame: live_scores(detector, frame, classify),
        "mlp": lambda frame: camera_mlp_scores(detector, frame, mlp),
    }
    with Image.open(samples[0][0]) as source:
        warmup = simulate(source.convert("RGB"), "plain")
    for method in methods.values():
        method(warmup)
    for condition in ("plain", "mirror", "small", "clutter"):
        counts = Counter()
        elapsed = Counter()
        for path, label in samples:
            with Image.open(path) as image:
                frame = simulate(image.convert("RGB"), condition)
            base, _ = classify(frame)
            counts["before_correct"] += max(base, key=base.get) == LABELS[label]
            for name, method in methods.items():
                start = perf_counter()
                scores, _ = method(frame)
                elapsed[name] += perf_counter() - start
                if scores is None:
                    counts[f"{name}_rejected"] += 1
                elif max(scores, key=scores.get) == LABELS[label]:
                    counts[f"{name}_correct"] += 1
                else:
                    counts[f"{name}_wrong"] += 1
        ms = {name: round(elapsed[name] * 1000 / len(samples), 2) for name in methods}
        print(condition, len(samples), counts, "ms/frame", ms, flush=True)
    for frame in [background(), Image.new("RGB", (384, 384), "white"), Image.new("RGB", (384, 384), "black")]:
        for method in methods.values():
            assert method(frame)[0] is None
    print("Empty frames and temporal filter passed")


if __name__ == "__main__":
    main()
