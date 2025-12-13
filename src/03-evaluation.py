#!/usr/bin/env python
from __future__ import annotations

import json
from typing import Dict, Any

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import datasets

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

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


def build_test_loader() -> DataLoader:
    transform = get_image_transforms(
        image_size=config.IMAGE_SIZE,
        train=False,
    )

    test_dataset = datasets.ImageFolder(
        root=str(config.TEST_DIR),
        transform=transform,
    )

    loader = DataLoader(
        test_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=config.NUM_WORKERS,
        pin_memory=True,
    )

    logger.info("Test samples: %d | Classes: %s", len(test_dataset), test_dataset.classes)
    return loader


def evaluate() -> None:
    logger.info("=== [03-evaluation] Starting evaluation ===")
    set_seed(config.RANDOM_SEED)

    label_index = load_label_index(config.LABEL_INDEX_FILE)
    class_names = label_index["classes"]
    num_classes = len(class_names)
    logger.info("Loaded label index with %d classes: %s", num_classes, class_names)

    if not config.BEST_MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Best model not found: {config.BEST_MODEL_PATH}. "
            "Did you run 02-training.py?"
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
    checkpoint = torch.load(config.BEST_MODEL_PATH, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    logger.info("Loaded best model from %s onto device %s", config.BEST_MODEL_PATH, device)

    test_loader = build_test_loader()

    y_true = []
    y_pred = []

    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs = inputs.to(device)
            labels = labels.to(device)

            outputs = model(inputs)
            preds = outputs.argmax(dim=1)

            y_true.extend(labels.cpu().tolist())
            y_pred.extend(preds.cpu().tolist())

    y_true_arr = np.array(y_true)
    y_pred_arr = np.array(y_pred)

    acc = accuracy_score(y_true_arr, y_pred_arr)
    report_dict = classification_report(
        y_true_arr,
        y_pred_arr,
        target_names=class_names,
        digits=4,
        output_dict=True,
    )
    cm = confusion_matrix(y_true_arr, y_pred_arr)

    logger.info("Test accuracy: %.4f", acc)
    logger.info("Classification report:\n%s",
                classification_report(
                    y_true_arr,
                    y_pred_arr,
                    target_names=class_names,
                    digits=4,
                ))
    logger.info("Confusion matrix (rows=true, cols=pred):\n%s", cm)

    eval_summary: Dict[str, Any] = {
        "accuracy": float(acc),
        "classification_report": report_dict,
        "confusion_matrix": cm.tolist(),
        "class_names": class_names,
    }

    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    with config.EVAL_REPORT_FILE.open("w", encoding="utf-8") as f:
        json.dump(eval_summary, f, indent=2)
    logger.info("Saved evaluation report to %s", config.EVAL_REPORT_FILE)

    logger.info("=== [03-evaluation] Done ===")


if __name__ == "__main__":
    evaluate()
