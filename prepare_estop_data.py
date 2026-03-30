"""
Prepare estop classification dataset for TinyViT training.

Reads front_view JPEG images from TFRecord files and assigns soft labels
using Temporal Label Smoothing (TLS) by aligning frame timestamps with
JSON annotations. Outputs ImageNet-style folder structure + soft_labels.json.

Usage:
    python prepare_estop_data.py \
        --tfrecord-dir ~/pnc-fs/task-data/feature/estop_test \
        --label-dir ~/code/data \
        --output-dir ./datasets/estop \
        --val-ratio 0.2 \
        --seed 42
"""

import os
import re
import json
import glob
import random
import argparse
from collections import defaultdict

import numpy as np
import tensorflow as tf


SOFT_LABEL_MARGIN_SEC = 2.0


def parse_json_labels(json_path):
    """Extract annotated estop intervals from a label JSON file."""
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    intervals = []
    for anno in data["supervised_anno"]["annotation"]:
        for state in anno["anno_state"]:
            trigger = state["desc"]["estop_trigger"]["estop_trigger"]
            abs_start = state["abs_start_timestamp"] / 1e9
            abs_end = state["abs_end_timestamp"] / 1e9
            intervals.append((abs_start, abs_end, trigger))
    return intervals


def get_frame_label(timestamp_sec, intervals):
    """Hard binary label: 1 if inside any trigger==1 interval, else 0."""
    for abs_start, abs_end, trigger in intervals:
        if trigger == 1 and abs_start <= timestamp_sec <= abs_end:
            return 1
    return 0


def get_soft_label(timestamp_sec, intervals, margin=SOFT_LABEL_MARGIN_SEC):
    """Temporal Label Smoothing: returns float in [0.0, 0.9].

    Transition profile (with margin=2s):
        Far from interval  : 0.0
        Approaching boundary: 0.1 -> 0.5  (linear ramp over `margin` seconds)
        Inside boundary     : 0.5 -> 0.9  (linear ramp over `margin` seconds)
        Deep inside         : 0.9
    """
    trigger_intervals = [(s, e) for s, e, t in intervals if t == 1]
    if not trigger_intervals:
        return 0.0

    is_inside = False
    depth = 0.0
    min_dist = float("inf")

    for start, end in trigger_intervals:
        if start <= timestamp_sec <= end:
            is_inside = True
            depth = max(depth, min(timestamp_sec - start, end - timestamp_sec))
        else:
            dist = min(abs(timestamp_sec - start), abs(timestamp_sec - end))
            min_dist = min(min_dist, dist)

    if is_inside:
        if margin <= 0 or depth >= margin:
            return 0.9
        return 0.5 + 0.4 * (depth / margin)
    else:
        if min_dist <= margin:
            return 0.5 - 0.4 * (min_dist / margin)
        return 0.0


def build_prefix_to_json_map(label_dir):
    """Build a mapping from clip prefix to JSON label file path."""
    json_files = glob.glob(os.path.join(label_dir, "*_estop.json"))
    mapping = {}
    for jf in json_files:
        prefix = os.path.basename(jf).replace("_estop.json", "")
        mapping[prefix] = jf
    return mapping


def extract_prefix_from_tfrecord(tfrecord_path):
    """Extract the clip prefix from a TFRecord filename."""
    basename = os.path.basename(tfrecord_path)
    return re.sub(r"-\d+\.tfrecord$", "", basename)


EGO_FEATURE_SIZE = 10


def process_single_tfrecord(tfrecord_path, intervals, output_base, split,
                            soft_labels_dict, ego_features_dict):
    """Extract front_view images and ego_polyline from one TFRecord file."""
    feature_spec = {
        "time_stamp_sec": tf.io.FixedLenFeature((), tf.string),
        "sequence_num": tf.io.FixedLenFeature((), tf.string),
        "front_view": tf.io.FixedLenFeature((), tf.string, default_value=b""),
        "ego_polyline": tf.io.FixedLenFeature((), tf.string, default_value=b""),
    }

    ds = tf.data.TFRecordDataset(tfrecord_path)
    counts = {0: 0, 1: 0}

    for raw_record in ds:
        parsed = tf.io.parse_single_example(raw_record, feature_spec)

        front_bytes = parsed["front_view"].numpy()
        if len(front_bytes) == 0:
            continue

        ts_sec_raw = parsed["time_stamp_sec"].numpy()
        ts_sec = np.frombuffer(ts_sec_raw, dtype=np.int32)[0]
        seq_num = np.frombuffer(parsed["sequence_num"].numpy(), dtype=np.int32)[0]

        ego_raw = parsed["ego_polyline"].numpy()
        if len(ego_raw) >= EGO_FEATURE_SIZE * 2:
            ego_vec = np.frombuffer(
                ego_raw, dtype=np.float16
            )[:EGO_FEATURE_SIZE].astype(np.float32)
        else:
            ego_vec = np.zeros(EGO_FEATURE_SIZE, dtype=np.float32)

        hard_label = get_frame_label(float(ts_sec), intervals)
        soft_label = get_soft_label(float(ts_sec), intervals)

        class_dir = os.path.join(output_base, split, str(hard_label))
        os.makedirs(class_dir, exist_ok=True)

        img_filename = f"{seq_num}.jpg"
        img_path = os.path.join(class_dir, img_filename)
        with open(img_path, "wb") as f:
            f.write(front_bytes)

        relative_key = f"{split}/{hard_label}/{img_filename}"
        soft_labels_dict[relative_key] = round(soft_label, 4)
        ego_features_dict[relative_key] = [round(float(v), 6) for v in ego_vec]

        counts[hard_label] += 1

    return counts


def main():
    parser = argparse.ArgumentParser(description="Prepare estop dataset for TinyViT")
    parser.add_argument("--tfrecord-dir", type=str, required=True,
                        help="Directory containing TFRecord files")
    parser.add_argument("--label-dir", type=str, required=True,
                        help="Directory containing *_estop.json label files")
    parser.add_argument("--output-dir", type=str, required=True,
                        help="Output directory for ImageFolder dataset")
    parser.add_argument("--val-ratio", type=float, default=0.2,
                        help="Fraction of clips for validation (default: 0.2)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for train/val split")
    args = parser.parse_args()

    random.seed(args.seed)

    prefix_to_json = build_prefix_to_json_map(args.label_dir)
    tfrecord_files = sorted(glob.glob(os.path.join(args.tfrecord_dir, "*.tfrecord")))

    clip_groups = defaultdict(list)
    for tf_path in tfrecord_files:
        prefix = extract_prefix_from_tfrecord(tf_path)
        clip_groups[prefix].append(tf_path)

    all_prefixes = sorted(clip_groups.keys())
    matched_prefixes = [p for p in all_prefixes if p in prefix_to_json]
    print(f"Total clips: {len(all_prefixes)}, matched with labels: {len(matched_prefixes)}")

    random.shuffle(matched_prefixes)
    val_count = int(len(matched_prefixes) * args.val_ratio)
    val_prefixes = set(matched_prefixes[:val_count])
    train_prefixes = set(matched_prefixes[val_count:])

    print(f"Train clips: {len(train_prefixes)}, Val clips: {len(val_prefixes)}")

    total_counts = {"train": {0: 0, 1: 0}, "val": {0: 0, 1: 0}}
    soft_labels_dict = {}
    ego_features_dict = {}

    for i, prefix in enumerate(matched_prefixes):
        split = "val" if prefix in val_prefixes else "train"
        json_path = prefix_to_json[prefix]
        intervals = parse_json_labels(json_path)
        tf_paths = clip_groups[prefix]

        for tf_path in tf_paths:
            counts = process_single_tfrecord(
                tf_path, intervals, args.output_dir, split,
                soft_labels_dict, ego_features_dict,
            )
            for lbl, cnt in counts.items():
                total_counts[split][lbl] += cnt

        if (i + 1) % 50 == 0 or i == len(matched_prefixes) - 1:
            print(f"Processed {i + 1}/{len(matched_prefixes)} clips")

    soft_labels_path = os.path.join(args.output_dir, "soft_labels.json")
    with open(soft_labels_path, "w") as f:
        json.dump(soft_labels_dict, f)
    print(f"Soft labels saved to: {soft_labels_path} ({len(soft_labels_dict)} entries)")

    ego_features_path = os.path.join(args.output_dir, "ego_features.json")
    with open(ego_features_path, "w") as f:
        json.dump(ego_features_dict, f)
    print(f"Ego features saved to: {ego_features_path} ({len(ego_features_dict)} entries)")

    sl_values = list(soft_labels_dict.values())
    print(f"Soft label stats: min={min(sl_values):.4f}, max={max(sl_values):.4f}, "
          f"mean={np.mean(sl_values):.4f}, "
          f"nonzero={sum(1 for v in sl_values if v > 0)}")

    print("\n=== Dataset Statistics ===")
    for split in ["train", "val"]:
        c = total_counts[split]
        total = c[0] + c[1]
        print(f"  {split}: total={total}, class_0(no_estop)={c[0]}, class_1(estop)={c[1]}")

    summary_path = os.path.join(args.output_dir, "dataset_info.json")
    with open(summary_path, "w") as f:
        json.dump({
            "num_classes": 2,
            "class_names": {"0": "no_estop", "1": "estop"},
            "train_clips": len(train_prefixes),
            "val_clips": len(val_prefixes),
            "train_samples": total_counts["train"],
            "val_samples": total_counts["val"],
            "val_ratio": args.val_ratio,
            "seed": args.seed,
            "soft_label_margin_sec": SOFT_LABEL_MARGIN_SEC,
        }, f, indent=2)
    print(f"\nDataset info saved to: {summary_path}")
    print(f"Dataset saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
