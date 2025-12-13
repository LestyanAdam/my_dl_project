#!/usr/bin/env python
from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Dict, Any, List

import pandas as pd

import config
from utils import set_seed, setup_logger

logger = setup_logger(__name__)

CANONICAL_CLASSES = ["neutral", "pronation", "supination"]

LABEL_STUDIO_TO_CLASS: Dict[str, str] = {
    "1_Pronacio": "pronation",
    "2_Neutralis": "neutral",
    "3_Szupinacio": "supination",
}


def load_annotations(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Annotation file not found: {path}")

    logger.info("Loading annotations from %s", path)

    with path.open("r", encoding="utf-8") as f:
        raw_data: List[Dict[str, Any]] = json.load(f)

    records: List[Dict[str, Any]] = []

    for item in raw_data:
        file_name = item.get("file_upload")
        if not file_name:
            continue

        annotations = item.get("annotations") or []
        if not annotations:
            logger.warning("No annotations for %s, skipping.", file_name)
            continue

        results = annotations[0].get("result") or []
        if not results:
            logger.warning("Empty result list for %s, skipping.", file_name)
            continue

        value = results[0].get("value") or {}
        choices = value.get("choices") or []
        if not choices:
            logger.warning("No choices for %s, skipping.", file_name)
            continue

        ls_label = choices[0]
        canonical_label = LABEL_STUDIO_TO_CLASS.get(ls_label)
        if canonical_label is None:
            logger.warning(
                "Unknown Label Studio label '%s' for %s, skipping.", ls_label, file_name
            )
            continue

        records.append(
            {
                "file_name": file_name,
                "ls_label": ls_label,
                "label": canonical_label,
            }
        )

    if not records:
        raise RuntimeError("No usable annotations found in JSON file.")

    df = pd.DataFrame.from_records(records)
    logger.info("Loaded %d usable annotations.", len(df))
    return df


def train_val_test_split(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sample(frac=1.0, random_state=config.RANDOM_SEED).reset_index(drop=True)

    n_total = len(df)
    n_train = int(n_total * config.TRAIN_RATIO)
    n_val = int(n_total * config.VAL_RATIO)
    n_test = n_total - n_train - n_val

    splits = (
        ["train"] * n_train
        + ["val"] * n_val
        + ["test"] * n_test
    )
    df["split"] = splits

    logger.info(
        "Split dataset into train=%d, val=%d, test=%d",
        n_train,
        n_val,
        n_test,
    )
    return df


def prepare_output_dirs() -> None:
    processed_dir = config.PROCESSED_DIR

    if processed_dir.exists():
        logger.info("Removing existing processed directory: %s", processed_dir)
        shutil.rmtree(processed_dir)

    config.TRAIN_DIR.mkdir(parents=True, exist_ok=True)
    config.VAL_DIR.mkdir(parents=True, exist_ok=True)
    config.TEST_DIR.mkdir(parents=True, exist_ok=True)
    logger.info("Created processed directories under %s", processed_dir)


def copy_images(df: pd.DataFrame) -> pd.DataFrame:
    raw_dir = config.RAW_IMAGES_DIR
    if not raw_dir.is_dir():
        raise FileNotFoundError(f"Raw images directory not found: {raw_dir}")

    label_to_idx = {cls_name: i for i, cls_name in enumerate(CANONICAL_CLASSES)}

    split_to_dir = {
        "train": config.TRAIN_DIR,
        "val": config.VAL_DIR,
        "test": config.TEST_DIR,
    }

    new_records: List[Dict[str, Any]] = []

    logger.info("Copying images from %s", raw_dir)

    for _, row in df.iterrows():
        split = row["split"]
        label = row["label"]
        ls_file_name = row["file_name"]

        src = raw_dir / ls_file_name
        used_file_name = ls_file_name

        if not src.is_file() and "-" in ls_file_name:
            stripped = ls_file_name.split("-", 1)[1]
            candidate = raw_dir / stripped
            if candidate.is_file():
                logger.info(
                    "Using stripped filename for %s -> %s",
                    ls_file_name,
                    stripped,
                )
                src = candidate
                used_file_name = stripped

        if not src.is_file():
            logger.warning("Image file not found, skipping: %s", src)
            continue

        target_root = split_to_dir[split]
        target_dir = target_root / label
        target_dir.mkdir(parents=True, exist_ok=True)

        dst = target_dir / used_file_name

        shutil.copy2(src, dst)

        rel_path = Path(split) / label / used_file_name
        record = row.to_dict()
        record["rel_path"] = str(rel_path)
        record["label_idx"] = label_to_idx[label]
        record["file_name_on_disk"] = used_file_name
        new_records.append(record)

    if not new_records:
        raise RuntimeError("No images were successfully copied. Check your paths.")

    logger.info("Copied %d images into processed directories.", len(new_records))
    return pd.DataFrame.from_records(new_records)


def save_label_index() -> None:
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    label_index = {
        "classes": CANONICAL_CLASSES,
        "class_to_idx": {c: i for i, c in enumerate(CANONICAL_CLASSES)},
        "idx_to_class": {str(i): c for i, c in enumerate(CANONICAL_CLASSES)},
        "label_studio_to_class": LABEL_STUDIO_TO_CLASS,
    }

    with config.LABEL_INDEX_FILE.open("w", encoding="utf-8") as f:
        json.dump(label_index, f, ensure_ascii=False, indent=2)

    logger.info("Saved label index to %s", config.LABEL_INDEX_FILE)


def main() -> None:
    logger.info("=== [01-data-preprocessing] Starting preprocessing ===")
    set_seed(config.RANDOM_SEED)

    df = load_annotations(Path(config.ANNOTATIONS_FILE))

    prepare_output_dirs()

    df = train_val_test_split(df)
    df = copy_images(df)

    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(config.METADATA_FILE, index=False)
    logger.info("Saved metadata to %s", config.METADATA_FILE)

    save_label_index()

    summary = df.groupby(["split", "label"]).size().unstack(fill_value=0)
    logger.info("Dataset summary (counts):\n%s", summary.to_string())

    logger.info("=== [01-data-preprocessing] Done ===")


if __name__ == "__main__":
    main()
