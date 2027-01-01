"""Prepare TFDS Rock Paper Scissors 3.0.0 without a TensorFlow runtime."""
import csv
import hashlib
import io
import random
import re
import shutil
from collections import Counter
from itertools import combinations
from pathlib import Path
from urllib.request import Request, urlopen
from zipfile import ZipFile

from PIL import Image, ImageDraw, ImageEnhance, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUTPUT = ROOT / "experiments"
LABELS = ("rock", "paper", "scissors")  # TFDS order
SPLITS = ("train", "val", "test")
SEED = 42
BASE = "https://storage.googleapis.com/download.tensorflow.org/data/"
# tensorflow_datasets/datasets/rock_paper_scissors/checksums.tsv
ARCHIVES = {
    "rps-test-set.zip": ("c27ab9fa43ce40b2e453de711365b477f4424586edf0388116674fd320f07503", 372),
    "rps.zip": ("c2403444395842ad04c53612bad54b574443eae17a0723117a2ff87b9d72194f", 2520),
}


def archive_path(name, expected):
    path = DATA / "raw" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        partial = path.with_suffix(".zip.part")
        start = partial.stat().st_size if partial.exists() else 0
        print(f"Downloading {name} from byte {start} ...", flush=True)
        request = Request(BASE + name, headers={"Range": f"bytes={start}-"})
        with urlopen(request, timeout=90) as src:
            mode = "ab" if src.status == 206 else "wb"
            with partial.open(mode) as dst:
                shutil.copyfileobj(src, dst)
    else:
        partial = path
    with partial.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch: {partial}. Move it aside and retry.")
    if partial != path:
        partial.replace(path)
    return path


def read_images():
    """Keep the official test copy if identical pixels occur in both archives."""
    seen = {}
    for name, (checksum, expected) in ARCHIVES.items():
        path = archive_path(name, checksum)
        count = 0
        with ZipFile(path) as archive:
            for member in sorted(archive.namelist()):
                match = re.fullmatch(r"(rps|rps-test-set)/(rock|paper|scissors)/([\w-]+)\.png", member)
                if not match or match[1] != path.stem:
                    continue
                count += 1
                label, stem = match[2], match[3]
                payload = archive.read(member)
                with Image.open(io.BytesIO(payload)) as im:
                    if im.size != (300, 300):
                        raise ValueError(f"Unexpected image size: {member}")
                    digest = hashlib.sha256(im.convert("RGB").tobytes()).hexdigest()
                if digest in seen:
                    if seen[digest]["label"] != label:
                        raise ValueError(f"Identical pixels with conflicting labels: {member}")
                    continue
                target = DATA / "images" / member
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(payload)
                sequence = re.sub(r"-\d+$", "", stem)
                seen[digest] = dict(
                    path=target.relative_to(ROOT).as_posix(), label=label,
                    label_id=LABELS.index(label), split="test" if path.stem == "rps-test-set" else "train",
                    sequence=f"{path.stem}/{label}/{sequence}", rgb_sha256=digest,
                )
        if count != expected:
            raise ValueError(f"{name}: expected {expected} images, found {count}")
        print(f"{name}: verified {count} images", flush=True)
    print(f"Removed identical RGB copies: {sum(n for _, n in ARCHIVES.values()) - len(seen)}")
    return list(seen.values())


def assign_splits(rows):
    """Hold out one complete training sequence per gesture."""
    rng = random.Random(SEED)
    for label in LABELS:
        candidates = [r for r in rows if r["split"] == "train" and r["label"] == label]
        groups = sorted({r["sequence"] for r in candidates})
        if len(groups) < 2:
            raise ValueError(f"Missing training sequences for {label}")
        held_out = rng.choice(groups)
        for row in candidates:
            if row["sequence"] == held_out:
                row["split"] = "val"
    for a, b in combinations(SPLITS, 2):
        for key in ("path", "rgb_sha256", "sequence"):
            left = {r[key] for r in rows if r["split"] == a}
            right = {r[key] for r in rows if r["split"] == b}
            if left & right:
                raise ValueError(f"Overlap: {a}/{b} on {key}")
        print(f"{a}/{b}: 0 shared paths, RGB hashes or source sequences")


def augment(image, rng=None):
    """Call only for training samples. Pass a seeded Random for reproducible previews."""
    rng = rng or random
    if rng.random() < 0.5:
        image = ImageOps.mirror(image)
    angle = rng.uniform(-18, 18)
    scale = rng.uniform(0.85, 1.10)
    w, h = image.size
    image = image.rotate(angle, Image.Resampling.BICUBIC, fillcolor="white")
    resized = image.resize((round(w * scale), round(h * scale)), Image.Resampling.BICUBIC)
    canvas = Image.new("RGB", (w, h), "white")
    canvas.paste(resized, ((w - resized.width) // 2, (h - resized.height) // 2))
    return ImageEnhance.Brightness(canvas).enhance(rng.uniform(0.78, 1.18))


INK = "#172D45"
MUTED = "#48617A"
COLORS = ("#136F73", "#4864B0", "#C45231")


def text(draw, x, y, value, size=24, color=INK, bold=False, anchor="lm"):
    font_name = "arialbd.ttf" if bold else "arial.ttf"
    try:
        font = ImageFont.truetype(font_name, size)
    except OSError:
        font = ImageFont.load_default(size=size)
    draw.text((x, y), value, font=font, fill=color, anchor=anchor)


def plot_examples(rows):
    rng = random.Random(SEED)
    page = Image.new("RGB", (1440, 1040), "#F1F5F9")
    draw = ImageDraw.Draw(page)
    text(draw, 56, 58, "Training samples   /   Random augmentation", 40, bold=True)
    text(draw, 56, 112, "Rotation, horizontal flip, zoom and brightness  •  Seed 42", 25, MUTED)
    for i, title in enumerate(("Original", "Variation 1", "Variation 2", "Variation 3")):
        text(draw, 357 + i * 294, 178, title, 25, bold=True, anchor="mm")
    for j, label in enumerate(LABELS):
        paths = [r["path"] for r in rows if r["label"] == label and r["split"] == "train"]
        with Image.open(ROOT / rng.choice(paths)) as source:
            im = source.convert("RGB")
        y = 210 + j * 256
        text(draw, 55, y + 119, label.title(), 30, COLORS[j], bold=True)
        for i, sample in enumerate([im] + [augment(im, rng) for _ in range(3)]):
            x = 357 + i * 294
            page.paste(sample.resize((238, 238), Image.Resampling.LANCZOS), (x - 119, y))
    text(draw, 56, 1003, "Laurence Moroney  /  laurencemoroney.com/datasets.html  /  CC BY 2.0  •  Columns 2–4 modified", 21, MUTED)
    page.save(OUTPUT / "augmented_samples.png")


def plot_distribution(counts):
    page = Image.new("RGB", (1440, 850), "white")
    draw = ImageDraw.Draw(page)
    text(draw, 66, 65, "Gesture counts by split", 42, bold=True)
    text(draw, 66, 120, f"{sum(counts.values()):,} unique images  •  Augmented previews excluded", 25, MUTED)
    for j, label in enumerate(LABELS):
        x = 795 + j * 192
        draw.rounded_rectangle((x, 51, x + 24, 75), radius=5, fill=COLORS[j])
        text(draw, x + 36, 63, label.title(), 24)
    step = max(1, (max(counts.values()) + 3) // 4)
    for k in range(5):
        y = 690 - k * 117
        draw.line((135, y, 1370, y), fill="#DCE4EC", width=2)
        text(draw, 113, y, str(step * k), 23, MUTED, anchor="rm")
    for i, (split, name) in enumerate(zip(SPLITS, ("Train", "Validation", "Test"))):
        center = 342 + i * 410
        total = sum(counts[split, label] for label in LABELS)
        for j, label in enumerate(LABELS):
            n = counts[split, label]
            x, top = center + (j - 1) * 98, 690 - round(n * 117 / step)
            draw.rectangle((x - 41, top, x + 41, 690), fill=COLORS[j])
            text(draw, x, top - 25, str(n), 25, COLORS[j], True, "mm")
        text(draw, center, 744, name, 29, bold=True, anchor="mm")
        text(draw, center, 789, f"n = {total:,}", 23, MUTED, anchor="mm")
    page.save(OUTPUT / "class_distribution.png")


def main():
    rows = read_images()
    assign_splits(rows)
    counts = Counter((r["split"], r["label"]) for r in rows)
    print("split         rock    paper  scissors    total")
    for split in SPLITS:
        values = [counts[split, label] for label in LABELS]
        if not all(values):
            raise ValueError(f"Missing class in {split}")
        print(f"{split:8}" + "".join(f"{v:9}" for v in [*values, sum(values)]))
    OUTPUT.mkdir(exist_ok=True)
    plot_examples(rows)
    plot_distribution(counts)
    index = DATA / "splits.csv"
    with index.with_suffix(".tmp").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    index.with_suffix(".tmp").replace(index)
    print(f"Saved {index} and two plots in {OUTPUT}")


if __name__ == "__main__":
    main()
