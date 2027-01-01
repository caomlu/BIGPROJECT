"""Run python -m backend.train_photo after data preprocessing."""
import csv
from collections import Counter

import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .experiment_data import LABELS, read_manifest
from .live import HandDetector
from .model import RESULTS
from .photo import VERSION, WEIGHTS, build_classifier, features, load_photo, locate_photo, photo_scores


def extract(detector, records):
    inputs, targets = [], []
    for path, label in records:
        with Image.open(path) as image:
            pts, _ = locate_photo(detector, image.convert("RGB"))
        if pts is not None:
            inputs.append(features(pts))
            targets.append(label)
    if set(targets) != set(range(len(LABELS))):
        raise ValueError("Missing class after hand detection")
    print(f"Located {len(inputs)}/{len(records)} hands: {Counter(targets)}", flush=True)
    return torch.stack(inputs), torch.tensor(targets)


def train(detector, splits, digest):
    x, y = extract(detector, splits["train"])
    vx, vy = extract(detector, splits["val"])
    mean = x.mean(0)
    scale = x.std(0).clamp_min(1e-5)
    loader = DataLoader(TensorDataset((x - mean) / scale, y), batch_size=64, shuffle=True)
    net = build_classifier()
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.003)
    criterion = nn.CrossEntropyLoss()
    best = (-1, float("-inf"))
    WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, 11):
        net.train()
        for batch, target in loader:
            optimizer.zero_grad()
            loss = criterion(net(batch), target)
            loss.backward()
            optimizer.step()
        net.eval()
        with torch.no_grad():
            logits = net((vx - mean) / scale)
            correct = (logits.argmax(1) == vy).sum().item()
            loss = criterion(logits, vy).item()
        print(f"epoch {epoch}: val {correct}/{len(splits['val'])}, loss {loss:.5f}", flush=True)
        if (correct, -loss) > best:
            best = (correct, -loss)
            temp = WEIGHTS.with_suffix(".tmp")
            torch.save(dict(version=VERSION, classes=list(LABELS), mean=mean, scale=scale,
                            manifest_sha256=digest, state_dict=net.state_dict(), epoch=epoch,
                            train_detected=len(y), val_detected=len(vy)), temp)
            temp.replace(WEIGHTS)


def evaluate(detector, records):
    bundle = load_photo()
    rows = []
    for path, label in records:
        with Image.open(path) as image:
            scores, reason = photo_scores(detector, image.convert("RGB"), bundle)
        prediction = max(scores, key=scores.get) if scores else "rejected"
        rows.append((path.name, LABELS[label], prediction, reason))
    RESULTS.mkdir(exist_ok=True)
    with (RESULTS / "photo_mlp_predictions.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("sample", "actual", "predicted", "reason"))
        writer.writerows(rows)
    print("Test:", Counter((a, p) for _, a, p, _ in rows), flush=True)


if __name__ == "__main__":
    torch.manual_seed(42)
    torch.set_num_threads(4)
    splits, digest = read_manifest()
    detector = HandDetector()
    train(detector, splits, digest)
    evaluate(detector, splits["test"])
