"""Use the existing split manifest without downloading or repartitioning data."""
import csv
import hashlib
import io

from PIL import Image
from torch.utils.data import Dataset

if __package__:
    from .data_preprocess import DATA, LABELS, ROOT, SPLITS, augment
else:
    from data_preprocess import DATA, LABELS, ROOT, SPLITS, augment


def read_manifest():
    raw = (DATA / "splits.csv").read_text(encoding="utf-8-sig")
    splits = {key: [] for key in SPLITS}
    seen = set()
    groups = {}
    for row in csv.DictReader(io.StringIO(raw)):
        label = int(row["label_id"])
        split, group = row["split"], row["sequence"]
        if label not in range(len(LABELS)) or LABELS[label] != row["label"]:
            raise ValueError(f"Incorrect label: {row['path']}")
        if row["rgb_sha256"] in seen or groups.setdefault(group, split) != split:
            raise ValueError(f"Duplicate image or shared sequence: {row['path']}")
        seen.add(row["rgb_sha256"])
        splits[split].append((ROOT / row["path"], label))
    if not all(splits.values()):
        raise ValueError("Missing train, val or test samples")
    return splits, hashlib.sha256(raw.encode()).hexdigest()


class Gestures(Dataset):
    def __init__(self, records, transform, use_augmentation=False):
        # Resize once in memory. Draw fresh augmentation parameters on every access.
        resize, self.to_tensor = transform.transforms
        self.samples = []
        for path, label in records:
            with Image.open(path) as source:
                self.samples.append((resize(source.convert("RGB")), label))
        self.augment = use_augmentation

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        image, label = self.samples[index]
        return self.to_tensor(augment(image) if self.augment else image), label
