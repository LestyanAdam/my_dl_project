#!/usr/bin/env python
from __future__ import annotations

import sys
import json
import random
import logging
from pathlib import Path
from typing import Dict, Any, Tuple, List, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
import config


def setup_logger(name=__name__):

    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        handler = logging.StreamHandler(sys.stdout)
        formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


def get_project_root() -> Path:
    if config is not None and hasattr(config, "PROJECT_ROOT"):
        return Path(getattr(config, "PROJECT_ROOT"))
    return Path(__file__).resolve().parents[1]


def get_device() -> torch.device:
    if config is not None and hasattr(config, "DEVICE"):
        return torch.device(getattr(config, "DEVICE"))
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_label_index(path: Optional[Path | str] = None) -> Dict[str, Any]:
    if path is None:
        if config is None or not hasattr(config, "LABEL_INDEX_FILE"):
            raise ValueError(
                "No path given and config.LABEL_INDEX_FILE is not available."
            )
        path = getattr(config, "LABEL_INDEX_FILE")

    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Label index file not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def get_class_names(label_index: Optional[Dict[str, Any]] = None) -> List[str]:
    if label_index is None:
        label_index = load_label_index()
    return list(label_index["classes"])


class SimpleCNN(nn.Module):
    def __init__(self, num_classes: int, image_size=(224, 224)):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )

        h, w = image_size
        h_feat, w_feat = h // 8, w // 8
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * h_feat * w_feat, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


def create_baseline_cnn(num_classes: int, image_size=None) -> nn.Module:
    if image_size is None:
        image_size = config.IMAGE_SIZE
    return SimpleCNN(num_classes=num_classes, image_size=image_size)


def create_resnet18(
    num_classes: int,
    pretrained: bool = True,
    dropout: float = 0.5,
) -> nn.Module:
    try:
        from torchvision.models import ResNet18_Weights

        weights = ResNet18_Weights.DEFAULT if pretrained else None
        base_model = models.resnet18(weights=weights)
    except Exception:
        base_model = models.resnet18(pretrained=pretrained)

    in_features = base_model.fc.in_features
    base_model.fc = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(in_features, num_classes),
    )
    return base_model


def count_trainable_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def get_image_transforms(
    image_size: Tuple[int, int] = (224, 224),
    train: bool = True,
) -> transforms.Compose:
    if train:
        return transforms.Compose(
            [
                transforms.Resize(image_size),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(degrees=10),
                transforms.ColorJitter(brightness=0.1, contrast=0.1),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                ),
            ]
        )
    else:
        return transforms.Compose(
            [
                transforms.Resize(image_size),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                ),
            ]
        )


def build_imagefolder_dataloader(
    root: Path | str,
    batch_size: int = 8,
    image_size: Tuple[int, int] = (224, 224),
    train: bool = True,
    num_workers: int = 2,
    shuffle: Optional[bool] = None,
) -> DataLoader:
    if shuffle is None:
        shuffle = train

    transform = get_image_transforms(image_size=image_size, train=train)

    dataset = datasets.ImageFolder(root=str(root), transform=transform)

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
    )
    return loader


def summarize_imagefolder(root: Path | str) -> Dict[str, int]:
    dataset = datasets.ImageFolder(root=str(root))
    counts: Dict[str, int] = {cls: 0 for cls in dataset.classes}
    for _, target in dataset.samples:
        cls = dataset.classes[target]
        counts[cls] += 1
    return counts
