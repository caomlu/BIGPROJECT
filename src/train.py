"""Train a ResNet18 baseline on an ImageFolder-formatted GTSRB dataset."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--image-size", type=int, default=64)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_dir, val_dir = args.data_dir / "train", args.data_dir / "val"
    if not train_dir.is_dir() or not val_dir.is_dir():
        raise SystemExit("Expected data/train and data/val ImageFolder directories. See README.md.")

    size = args.image_size
    train_tf = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.15, contrast=0.15),
        transforms.ToTensor(),
        transforms.Normalize((0.5,) * 3, (0.5,) * 3),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,) * 3, (0.5,) * 3),
    ])
    train_ds = datasets.ImageFolder(train_dir, transform=train_tf)
    val_ds = datasets.ImageFolder(val_dir, transform=eval_tf)
    if train_ds.classes != val_ds.classes:
        raise SystemExit("Train and validation class folders must match.")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=0, pin_memory=device.type == "cuda")
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=0, pin_memory=device.type == "cuda")

    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(train_ds.classes))
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()
    best_acc = 0.0
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum = correct = count = 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * labels.size(0)
            correct += (logits.argmax(1) == labels).sum().item()
            count += labels.size(0)

        model.eval()
        val_correct = val_count = 0
        with torch.inference_mode():
            for images, labels in val_loader:
                logits = model(images.to(device))
                val_correct += (logits.argmax(1).cpu() == labels).sum().item()
                val_count += labels.size(0)
        val_acc = val_correct / max(val_count, 1)
        print(f"epoch {epoch}/{args.epochs} train_loss={loss_sum/max(count,1):.4f} "
              f"train_acc={correct/max(count,1):.4f} val_acc={val_acc:.4f}")
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save({"state_dict": model.state_dict(), "classes": train_ds.classes,
                        "image_size": size}, args.output_dir / "resnet18_best.pt")
            (args.output_dir / "classes.json").write_text(
                json.dumps(train_ds.classes, ensure_ascii=False, indent=2), encoding="utf-8"
            )

    print(f"best validation accuracy: {best_acc:.4f}")


if __name__ == "__main__":
    main()
