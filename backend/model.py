"""Three-class hand gesture models and their common inference interface."""
from pathlib import Path

import torch
from torch import nn
from torchvision import models, transforms

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
RESULTS = ROOT / "experiments"
EXPERIMENTS = {
    # architecture, training augmentation, learning rate
    "exp1_baseline": ("shallow_cnn", False, 0.001),
    "exp2_transfer": ("mobilenet_v2", False, 0.001),
    "exp3_augment": ("shallow_cnn", True, 0.001),
    "exp4_lr": ("shallow_cnn", False, 0.0003),
}
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def conv_block(inputs, outputs, stride=1):
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, 3, stride=stride, padding=1, bias=False),
        nn.BatchNorm2d(outputs), nn.ReLU(inplace=True), nn.MaxPool2d(2),
    )


def build_model(architecture, classes=3, pretrained=False):
    if architecture == "shallow_cnn":
        return nn.Sequential(
            conv_block(3, 16, stride=2), conv_block(16, 32), conv_block(32, 64),
            nn.AdaptiveAvgPool2d((4, 4)), nn.Flatten(),
            nn.Linear(64 * 4 * 4, 128), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(128, classes),
        )
    if architecture != "mobilenet_v2":
        raise ValueError(f"Unknown architecture: {architecture}")
    weights = models.MobileNet_V2_Weights.IMAGENET1K_V2 if pretrained else None
    if pretrained:
        torch.hub.set_dir(str(MODELS / "hub"))
    model = models.mobilenet_v2(weights=weights)
    model.features.requires_grad_(False)
    model.features[-1].requires_grad_(True)
    model.classifier[1] = nn.Linear(model.last_channel, classes)
    return model


def preprocessing(size, mean=MEAN, std=STD):
    return transforms.Compose([
        transforms.Resize((size, size)),
        transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean, std)]),
    ])


def load_checkpoint(path, device="cpu"):
    """Return an eval-mode model, PIL RGB transform and metadata, fully offline."""
    info = torch.load(path, map_location="cpu", weights_only=True)
    model = build_model(info["architecture"], len(info["classes"]))
    model.load_state_dict(info.pop("state_dict"))
    transform = preprocessing(info["image_size"], info["mean"], info["std"])
    return model.to(device).eval(), transform, info
