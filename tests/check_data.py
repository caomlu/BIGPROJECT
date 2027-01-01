"""Audit the actual input files, checkpoints and offline predictions."""
import csv
import hashlib
import re
import sys
from collections import Counter
from pathlib import Path

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.experiment_data import LABELS, read_manifest
from backend.model import EXPERIMENTS, MODELS, RESULTS, load_checkpoint


def audit_files():
    splits, digest = read_manifest()
    seen = set()
    sequences = {}
    counts = Counter()
    with (ROOT / "data/splits.csv").open(encoding="utf-8-sig") as data:
        for row in csv.DictReader(data):
            path = ROOT / row["path"]
            split = row["split"]
            assert path.parent.name == row["label"], path
            assert (path.parent.parent.name == "rps-test-set") == (split == "test"), path
            group = re.sub(r"-\d+\.png$", "", path.relative_to(ROOT / "data/images").as_posix())
            assert group == row["sequence"] and sequences.setdefault(group, split) == split, group
            with Image.open(path) as image:
                rgb = hashlib.sha256(image.convert("RGB").tobytes()).hexdigest()
            assert rgb == row["rgb_sha256"] and rgb not in seen, path
            seen.add(rgb)
            counts[split] += 1
    assert counts == {"train": 2160, "val": 360, "test": 372}, counts
    print("Verified RGB digests and sequence isolation:", counts, digest, flush=True)
    return splits["test"], digest


@torch.inference_mode()
def check_predictions(samples, digest):
    torch.set_num_threads(6)
    for name in EXPERIMENTS:
        weights = MODELS / f"{name}.pt"
        model, transform, meta = load_checkpoint(weights)
        assert meta["manifest_sha256"] == digest and meta["exp"] == name, name
        assert meta["classes"] == list(LABELS) and meta["architecture"] == EXPERIMENTS[name][0], name
        with (RESULTS / f"{name}_predictions.csv").open(encoding="utf-8-sig") as data:
            records = list(csv.DictReader(data))
        expected = {row["sample"]: row for row in records}
        assert len(expected) == len(records) == len(samples)
        correct = 0
        for path, label in samples:
            with Image.open(path) as image:
                x = transform(image.convert("RGB")).unsqueeze(0)
            predicted = model(x).argmax(1).item()
            row = expected.pop(path.name)
            assert (row["actual"], row["predicted"]) == (LABELS[label], LABELS[predicted]), path
            correct += predicted == label
        print(f"{weights.name}: {correct}/{len(samples)} correct, all match the CSV", flush=True)


if __name__ == "__main__":
    check_predictions(*audit_files())
