from __future__ import annotations

from pathlib import Path
import torch

SRC_DIR = Path(__file__).resolve().parent


if Path("/data").is_dir():
    DATA_DIR = Path("/data")
else:
    DATA_DIR = SRC_DIR.parent / "data"


if Path("/app/output").is_dir():
    OUTPUT_DIR = Path("/app/output")
else:
    OUTPUT_DIR = SRC_DIR.parent / "output"

DATA_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


RAW_IMAGES_DIR   = DATA_DIR / "images"
ANNOTATIONS_FILE = DATA_DIR / "annotations.json"

PROCESSED_DIR    = DATA_DIR / "processed"
TRAIN_DIR        = PROCESSED_DIR / "train"
VAL_DIR          = PROCESSED_DIR / "val"
TEST_DIR         = PROCESSED_DIR / "test"
LABEL_INDEX_FILE = PROCESSED_DIR / "label_index.json"
METADATA_FILE    = PROCESSED_DIR / "metadata.csv"


PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


MODEL_DIR = OUTPUT_DIR / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

BEST_MODEL_PATH = MODEL_DIR / "best_model.pt"
LAST_MODEL_PATH = MODEL_DIR / "last_model.pt"

HISTORY_FILE    = OUTPUT_DIR / "history.json"
EVAL_REPORT_FILE = OUTPUT_DIR / "eval_test.json"


TRAIN_RATIO = 0.70
VAL_RATIO   = 0.15
TEST_RATIO  = 0.15


RANDOM_SEED = 42

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 8
NUM_EPOCHS = 20

LEARNING_RATE = 1e-4
WEIGHT_DECAY  = 1e-4

NUM_WORKERS = 2
EARLY_STOPPING_PATIENCE = 3

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

MODEL_ARCH = "resnet18"  # or "baseline_cnn"
