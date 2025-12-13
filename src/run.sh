#!/bin/bash
echo "[run.sh] Starting the pipeline..."

echo "[run.sh] Running data preprocessing..."
python 01-data-preprocessing.py

echo "[run.sh] Running model training..."
python 02-training.py

echo "[run.sh] Running evaluation..."
python 03-evaluation.py

echo "[run.sh] Pipeline finished successfully."
