"""Run one controlled experiment or the full comparison."""
import argparse
import csv
import os
from pathlib import Path
import random
from time import perf_counter

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[1] / "experiments/runs/mpl"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torchvision
from torch import nn
from torch.utils.data import DataLoader

from experiment_data import Gestures, LABELS, read_manifest
from model import EXPERIMENTS, MEAN, MODELS, RESULTS, STD, build_model, preprocessing

EPOCHS, BATCH_SIZE, SIZE, SEED = 10, 64, 96, 42
WEIGHT_DECAY = 0.0001


def run_epoch(model, loader, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    if training and hasattr(model, "features"):
        # Keep running statistics of the frozen MobileNet blocks fixed.
        model.features.eval()
        model.features[-1].train()
    criterion = nn.CrossEntropyLoss()
    loss_sum = correct = total = 0
    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images = images.to(device, memory_format=torch.channels_last)
            labels = labels.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
            total += len(labels)
            loss_sum += loss.item() * len(labels)
            correct += (logits.argmax(1) == labels).sum().item()
    return loss_sum / total, correct / total


def save_history(exp, history, best_epoch):
    with (RESULTS / f"{exp}_history.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    epochs = [r["epoch"] for r in history]
    for ax, metric, title in zip(axes, ("loss", "acc"), ("Cross-entropy", "Accuracy")):
        for name, color in (("train", "#117775"), ("val", "#C6552D")):
            ax.plot(epochs, [r[f"{name}_{metric}"] for r in history],
                    color=color, marker="o", markersize=4, label=name.title())
        ax.axvline(best_epoch, ls="--", color="#64748B", lw=1, label="Selected epoch")
        ax.set(xlabel="Epoch", ylabel=title, xticks=epochs)
        ax.grid(alpha=0.18)
        ax.spines[["top", "right"]].set_visible(False)
    axes[1].set_ylim(0, 1.04)
    axes[1].legend(loc="lower right", frameon=False)
    fig.suptitle(f"{exp}   /   Best validation checkpoint at epoch {best_epoch}", weight="bold")
    fig.savefig(RESULTS / f"{exp}_curves.png", dpi=160)
    plt.close(fig)


def train(exp, splits, digest, device):
    random.seed(SEED)
    torch.manual_seed(SEED)
    architecture, use_aug, lr = EXPERIMENTS[exp]
    print(f"{exp} on {device}: loading train and validation images", flush=True)
    transform = preprocessing(SIZE)
    train_loader = DataLoader(
        Gestures(splits["train"], transform, use_aug), batch_size=BATCH_SIZE,
        shuffle=True, generator=torch.Generator().manual_seed(SEED),
    )
    val_loader = DataLoader(Gestures(splits["val"], transform), batch_size=BATCH_SIZE)
    transfer = architecture == "mobilenet_v2"
    model = build_model(architecture, len(LABELS), pretrained=transfer)
    model.to(device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=WEIGHT_DECAY,
    )
    config = dict(
        exp=exp, architecture=architecture, augmentation=use_aug, classes=list(LABELS),
        mean=MEAN, std=STD, image_size=SIZE, epochs=EPOCHS, batch_size=BATCH_SIZE,
        lr=lr, weight_decay=WEIGHT_DECAY, optimizer="AdamW", seed=SEED,
        manifest_sha256=digest, train_count=len(splits["train"]), val_count=len(splits["val"]),
        pretrained="IMAGENET1K_V2" if transfer else "none", train_device=str(device),
        torch_version=str(torch.__version__), torchvision_version=str(torchvision.__version__),
    )
    best = (-1, float("-inf"))
    history = []
    for epoch in range(1, EPOCHS + 1):
        start = perf_counter()
        train_loss, train_acc = run_epoch(model, train_loader, device, optimizer)
        val_loss, val_acc = run_epoch(model, val_loader, device)
        row = dict(epoch=epoch, train_loss=train_loss, train_acc=train_acc,
                   val_loss=val_loss, val_acc=val_acc)
        history.append(row)
        if (val_acc, -val_loss) > best:
            best = (val_acc, -val_loss)
            best_epoch = epoch
            checkpoint = dict(config, **row, state_dict=model.state_dict())
            target = MODELS / f"{exp}.pt"
            torch.save(checkpoint, target.with_suffix(".tmp"))
            target.with_suffix(".tmp").replace(target)
        print(f"{exp} {epoch:02}/{EPOCHS} train {train_loss:.4f}/{train_acc:.2%} "
              f"val {val_loss:.4f}/{val_acc:.2%} {perf_counter()-start:.1f}s", flush=True)
    save_history(exp, history, best_epoch)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp", choices=[*EXPERIMENTS, "all"], required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(6)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    MODELS.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    splits, digest = read_manifest()
    for exp in EXPERIMENTS if args.exp == "all" else [args.exp]:
        train(exp, splits, digest, torch.device(args.device))


if __name__ == "__main__":
    main()
