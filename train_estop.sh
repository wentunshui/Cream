#!/bin/bash
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

export PATH=/opt/conda/bin:$PATH

DATASET_DIR="/home/jovyan/pnc-fs/estop_dataset"
OUTPUT_DIR="/home/jovyan/pnc-fs/output_estop"
CFG="./configs/estop/tiny_vit_5m_estop.yaml"

if [ ! -f "$DATASET_DIR/ego_features.json" ]; then
    echo "=== Step 1: Preparing dataset (images + ego_features + soft_labels) ==="
    rm -rf "$DATASET_DIR"
    python prepare_estop_data.py \
        --tfrecord-dir ~/pnc-fs/task-data/feature/estop_test \
        --label-dir ~/code/data \
        --output-dir "$DATASET_DIR" \
        --val-ratio 0.2 \
        --seed 42
else
    echo "=== Step 1: Dataset already exists (with ego_features.json), skipping ==="
fi

echo ""
echo "=== Dataset summary ==="
echo "Train class 0: $(ls $DATASET_DIR/train/0/ 2>/dev/null | wc -l) images"
echo "Train class 1: $(ls $DATASET_DIR/train/1/ 2>/dev/null | wc -l) images"
echo "Val   class 0: $(ls $DATASET_DIR/val/0/ 2>/dev/null | wc -l) images"
echo "Val   class 1: $(ls $DATASET_DIR/val/1/ 2>/dev/null | wc -l) images"
if [ -f "$DATASET_DIR/soft_labels.json" ]; then
    echo "Soft labels: $(python -c "import json; d=json.load(open('$DATASET_DIR/soft_labels.json')); print(len(d), 'entries')")"
fi
if [ -f "$DATASET_DIR/ego_features.json" ]; then
    echo "Ego features: $(python -c "import json; d=json.load(open('$DATASET_DIR/ego_features.json')); print(len(d), 'entries')")"
fi
echo ""

echo "=== Step 2: Training TinyViT + ego_feature (late fusion) ==="

CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node 1 --master_port 29501 \
    main.py \
    --cfg "$CFG" \
    --data-path "$DATASET_DIR" \
    --batch-size 64 \
    --output "$OUTPUT_DIR"

echo "=== Training complete ==="
echo "Checkpoints saved to: $OUTPUT_DIR"
