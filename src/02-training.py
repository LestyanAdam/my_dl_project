#!/usr/bin/env python
from __future__ import annotations

import json
from typing import Dict, Any
from collections import Counter

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets

import config
from utils import (
    set_seed,
    create_resnet18,
    get_image_transforms,
    load_label_index,
    get_device,
    setup_logger,
    create_baseline_cnn,
)

logger = setup_logger(__name__)


def build_dataloaders() -> tuple[
    DataLoader,
    DataLoader,
    Dict[str, int],
    torch.Tensor,
]:
    train_transform = get_image_transforms(
        image_size=config.IMAGE_SIZE,
        train=True,
    )
    val_transform = get_image_transforms(
        image_size=config.IMAGE_SIZE,
        train=False,
    )

    train_dataset = datasets.ImageFolder(
        root=str(config.TRAIN_DIR),
        transform=train_transform,
    )
    val_dataset = datasets.ImageFolder(
        root=str(config.VAL_DIR),
        transform=val_transform,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        num_workers=config.NUM_WORKERS,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=config.NUM_WORKERS,
        pin_memory=True,
    )

    logger.info(
        "Train samples: %d | Val samples: %d",
        len(train_dataset),
        len(val_dataset),
    )
    logger.info("Classes: %s", train_dataset.classes)

    targets = [label for _, label in train_dataset.samples]
    class_counts = Counter(targets)
    num_classes = len(train_dataset.classes)

    counts_tensor = torch.tensor(
        [class_counts[i] for i in range(num_classes)],
        dtype=torch.float32,
    )

    class_weights = 1.0 / counts_tensor
    class_weights = class_weights / class_weights.sum() * num_classes

    logger.info("Class counts (train): %s", dict(class_counts))
    logger.info("Class weights (train): %s", class_weights.tolist())

    return train_loader, val_loader, train_dataset.class_to_idx, class_weights


def train() -> None:
    logger.info("=== [02-training] Starting training ===")
    set_seed(config.RANDOM_SEED)

    label_index = load_label_index(config.LABEL_INDEX_FILE)
    class_names = label_index["classes"]
    num_classes = len(class_names)
    logger.info("Loaded label index with %d classes: %s", num_classes, class_names)

    train_loader, val_loader, class_to_idx, class_weights = build_dataloaders()

    expected_class_to_idx = label_index["class_to_idx"]
    if class_to_idx != expected_class_to_idx:
        logger.warning(
            "class_to_idx from ImageFolder does not match label_index.json.\n"
            "ImageFolder: %s\nlabel_index: %s",
            class_to_idx,
            expected_class_to_idx,
        )

    device = get_device()

    if config.MODEL_ARCH == "resnet18":
        model = create_resnet18(
            num_classes=num_classes,
            pretrained=True,
            dropout=0.6,
        )
    elif config.MODEL_ARCH == "baseline_cnn":
        model = create_baseline_cnn(num_classes=num_classes)
    else:
        raise ValueError(f"Unknown MODEL_ARCH: {config.MODEL_ARCH}")
    model.to(device)
    logger.info("Model created on device %s", device)

    criterion = nn.CrossEntropyLoss(
        weight=class_weights.to(device),
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.LEARNING_RATE,
        weight_decay=config.WEIGHT_DECAY,
    )

    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)

    best_val_acc = 0.0
    epochs_without_improvement = 0

    history: Dict[str, Any] = {
        "epoch": [],
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
    }

    for epoch in range(1, config.NUM_EPOCHS + 1):
        logger.info("----- Epoch %d/%d -----", epoch, config.NUM_EPOCHS)

        model.train()
        running_loss = 0.0
        running_corrects = 0
        n_samples = 0

        for inputs, labels in train_loader:
            inputs = inputs.to(device)
            labels = labels.to(device)

            optimizer.zero_grad(set_to_none=True)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            batch_size = inputs.size(0)
            running_loss += loss.item() * batch_size
            preds = outputs.argmax(dim=1)
            running_corrects += (preds == labels).sum().item()
            n_samples += batch_size

        train_loss = running_loss / n_samples
        train_acc = running_corrects / n_samples

        model.eval()
        val_running_loss = 0.0
        val_running_corrects = 0
        val_samples = 0

        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs = inputs.to(device)
                labels = labels.to(device)

                outputs = model(inputs)
                loss = criterion(outputs, labels)

                batch_size = inputs.size(0)
                val_running_loss += loss.item() * batch_size
                preds = outputs.argmax(dim=1)
                val_running_corrects += (preds == labels).sum().item()
                val_samples += batch_size

        val_loss = val_running_loss / val_samples
        val_acc = val_running_corrects / val_samples

        history["epoch"].append(epoch)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        logger.info(
            "Train: loss=%.4f, acc=%.4f | Val: loss=%.4f, acc=%.4f",
            train_loss,
            train_acc,
            val_loss,
            val_acc,
        )

        improved = val_acc > (best_val_acc + 1e-4)
        if improved:
            best_val_acc = val_acc
            epochs_without_improvement = 0

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "class_names": class_names,
                    "class_to_idx": class_to_idx,
                    "epoch": epoch,
                    "val_loss": val_loss,
                    "val_acc": val_acc,
                },
                config.BEST_MODEL_PATH,
            )
            logger.info(
                "Saved new best model (val_acc=%.4f) to %s",
                val_acc,
                config.BEST_MODEL_PATH,
            )
        else:
            epochs_without_improvement += 1
            logger.info(
                "No validation improvement. Patience %d/%d",
                epochs_without_improvement,
                config.EARLY_STOPPING_PATIENCE,
            )
            if epochs_without_improvement >= config.EARLY_STOPPING_PATIENCE:
                logger.info("Early stopping triggered.")
                break

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "class_names": class_names,
            "class_to_idx": class_to_idx,
            "epoch": epoch,
            "val_loss": val_loss,
            "val_acc": val_acc,
        },
        config.LAST_MODEL_PATH,
    )
    logger.info("Saved last model to %s", config.LAST_MODEL_PATH)

    with config.HISTORY_FILE.open("w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    logger.info("Saved training history to %s", config.HISTORY_FILE)

    logger.info("=== [02-training] Done ===")


if __name__ == "__main__":
    train()
