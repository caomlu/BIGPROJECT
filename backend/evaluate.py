"""Evaluate saved checkpoints on the untouched test split, batch size one."""
import argparse
import csv
import os
from pathlib import Path
from time import perf_counter_ns

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[1] / "experiments/runs/mpl"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from experiment_data import LABELS, read_manifest
from model import EXPERIMENTS, MODELS, RESULTS, load_checkpoint


def save_matrix(exp, matrix, classes, accuracy):
    fig, ax = plt.subplots(figsize=(5.4, 4.6), layout="constrained")
    peak = matrix.sum(axis=1).max()
    ax.imshow(matrix, cmap="Blues", vmin=0, vmax=peak)
    names = [name.title() for name in classes]
    ax.set(xticks=range(len(names)), yticks=range(len(names)),
           xticklabels=names, yticklabels=names, xlabel="Predicted gesture",
           ylabel="Actual gesture")
    ax.set_title(f"{exp}  /  Test accuracy {accuracy:.2%}", pad=14, weight="bold")
    for (i, j), n in np.ndenumerate(matrix):
        ax.text(j, i, str(n), ha="center", va="center", fontsize=16, weight="bold",
                color="white" if n > peak * 0.55 else "#16334B")
    fig.savefig(RESULTS / f"{exp}_confusion_matrix.png", dpi=160)
    plt.close(fig)


@torch.inference_mode()
def evaluate(exp, samples, digest, device):
    model, transform, info = load_checkpoint(MODELS / f"{exp}.pt", device)
    if info["exp"] != exp or info["manifest_sha256"] != digest or info["classes"] != list(LABELS):
        raise ValueError(f"{exp}: checkpoint and split metadata differ")
    images, labels = [], []
    for path, label in samples:
        with Image.open(path) as image:
            images.append(transform(image.convert("RGB")).unsqueeze(0).to(device))
        labels.append(label)

    # No image decode, host-to-device copy or argmax inside the timed interval.
    for x in images[:20]:
        model(x)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    predictions, timings = [], []
    for x in images:
        start = perf_counter_ns()
        logits = model(x)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        timings.append((perf_counter_ns() - start) / 1e6)
        predictions.append(logits.argmax(1).item())

    ids = list(range(len(LABELS)))
    accuracy = accuracy_score(labels, predictions)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, labels=ids, average="macro", zero_division=0,
    )
    matrix = confusion_matrix(labels, predictions, labels=ids)
    save_matrix(exp, matrix, LABELS, accuracy)
    with (RESULTS / f"{exp}_predictions.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["sample", "actual", "predicted", "inference_ms"])
        for (path, label), pred, ms in zip(samples, predictions, timings):
            writer.writerow([path.name, LABELS[label], LABELS[pred], f"{ms:.6f}"])

    keys = ("exp", "architecture", "augmentation", "lr", "epochs", "batch_size",
            "image_size", "seed", "train_count", "val_count")
    result = {key: info[key] for key in keys}
    result.update(best_epoch=info["epoch"], val_accuracy=info["val_acc"],
                  test_count=len(labels), accuracy=accuracy, precision_macro=precision,
                  recall_macro=recall, f1_macro=f1, mean_inference_ms=sum(timings) / len(timings),
                  device=str(device), threads=torch.get_num_threads(), manifest_sha256=digest)
    print(f"{exp}: Accuracy={accuracy:.4f} Precision={precision:.4f} Recall={recall:.4f} "
          f"F1={f1:.4f} mean={result['mean_inference_ms']:.4f} ms/image\n{matrix}", flush=True)
    return {k: f"{v:.8f}" if isinstance(v, float) else v for k, v in result.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp", choices=[*EXPERIMENTS, "all"], default="all")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(6)
    RESULTS.mkdir(exist_ok=True)
    splits, digest = read_manifest()
    selected = EXPERIMENTS if args.exp == "all" else [args.exp]
    rows = {}
    target = RESULTS / "results_summary.csv"
    if target.exists() and args.exp != "all":
        with target.open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                if row["manifest_sha256"] == digest and row["device"] == args.device:
                    rows[row["exp"]] = row
    for exp in selected:
        rows[exp] = evaluate(exp, splits["test"], digest, torch.device(args.device))
    temp = target.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[next(iter(selected))]))
        writer.writeheader()
        writer.writerows(rows[key] for key in sorted(rows))
    temp.replace(target)


if __name__ == "__main__":
    main()
