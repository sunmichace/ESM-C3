#!/usr/bin/env python3
"""Evaluate a trained ESM-C3 checkpoint (full or head-only) on a labeled CSV split.

Usage:
    python scripts/sequence/evaluate.py \
        --checkpoint outputs/esm_c3_mlp/best_model.pt \
        --test-csv data/splits/test.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from esm_c3.config import (
    C3_LIKELY_THRESHOLD,
    DECISION_THRESHOLD,
    DEVICE,
    DROPOUT,
    ESM_EMBED_DIM,
    ESM_MODEL_NAME,
    HIDDEN_DIM,
    HIDDEN_DIM_2,
    NON_C3_LIKELY_THRESHOLD,
)
from esm_c3.data.dataset import C3SequenceDataset, collate_fn
from esm_c3.model.classifier import load_c3_classifier
from esm_c3.utils.metrics import compute_metrics, per_group_metrics, print_metrics
from esm_c3.utils.seq_utils import is_standard_aa20


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate trained ESM-C3 checkpoint on a labeled test CSV.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Full or head-only .pt checkpoint.")
    parser.add_argument("--test-csv", type=Path, required=True, help="CSV with columns id,sequence,label[,group].")
    parser.add_argument("--model-name", default=ESM_MODEL_NAME, help="ESM-2 model name or local .pt path (used for head-only checkpoints).")
    parser.add_argument("--embed-dim", type=int, default=ESM_EMBED_DIM)
    parser.add_argument("--hidden-dim", type=int, default=HIDDEN_DIM)
    parser.add_argument("--hidden-dim-2", type=int, default=HIDDEN_DIM_2)
    parser.add_argument("--dropout", type=float, default=DROPOUT)
    parser.add_argument("--threshold", type=float, default=DECISION_THRESHOLD)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default=DEVICE)
    parser.add_argument(
        "--require-standard-aa20",
        action="store_true",
        help="Apply production standard 20-AA gate (assign score=0 for non-standard sequences when computing thresholded metrics).",
    )
    parser.add_argument("--out-csv", type=Path, default=None, help="Optional output CSV for per-sequence predictions.")
    parser.add_argument("--out-json", type=Path, default=None, help="Optional output JSON for summary metrics.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    device = args.device
    if device == "cpu" and torch.cuda.is_available():
        device = "cuda"

    model = load_c3_classifier(
        checkpoint_path=args.checkpoint,
        model_name=args.model_name,
        embed_dim=args.embed_dim,
        hidden_dim=args.hidden_dim,
        hidden_dim_2=args.hidden_dim_2,
        dropout=args.dropout,
        device=device,
    )

    test_ds = C3SequenceDataset(args.test_csv)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)

    all_ids: list[str] = []
    all_seqs: list[str] = []
    all_labels: list[int] = []
    all_scores: list[float] = []
    all_groups: list[str] = []

    with torch.no_grad():
        for batch_ids, sequences, labels, groups in test_loader:
            probs = model.predict_proba(sequences).cpu().numpy().flatten().tolist()
            all_ids.extend(batch_ids)
            all_seqs.extend(sequences)
            all_labels.extend(int(v) for v in labels.numpy().flatten().tolist())
            all_scores.extend(float(v) for v in probs)
            all_groups.extend(groups)

    eval_scores = [
        s if (not args.require_standard_aa20 or is_standard_aa20(seq)) else 0.0
        for s, seq in zip(all_scores, all_seqs)
    ]

    metrics = compute_metrics(all_labels, eval_scores, threshold=args.threshold)
    print_metrics(metrics, f"Evaluation ({args.test_csv.name})")

    records = [
        {"label": all_labels[i], "score": eval_scores[i], "group": all_groups[i]}
        for i in range(len(all_labels))
    ]
    pg = per_group_metrics(records, threshold=args.threshold)
    print("Per-group FPR/FNR:")
    for group, m in sorted(pg.items()):
        if m["count"] > 0:
            print(f"  {group:25s}: count={m['count']:4d}  FPR={m['fpr']:.4f}  FNR={m['fnr']:.4f}")

    bands = {"C3-likely": 0, "uncertain": 0, "non-C3-likely": 0}
    for score in all_scores:
        if score >= C3_LIKELY_THRESHOLD:
            bands["C3-likely"] += 1
        elif score <= NON_C3_LIKELY_THRESHOLD:
            bands["non-C3-likely"] += 1
        else:
            bands["uncertain"] += 1
    print("\nThree-band score breakdown:")
    for band_name, count in bands.items():
        pct = 100.0 * count / max(1, len(all_scores))
        print(f"  {band_name:20s}: {count:4d} ({pct:.1f}%)")

    if args.out_csv is not None:
        args.out_csv.parent.mkdir(parents=True, exist_ok=True)
        with args.out_csv.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["id", "label", "p_c3", "pred_label", "valid_aa20", "group"])
            for rid, seq, label, raw_s, eval_s, group in zip(
                all_ids, all_seqs, all_labels, all_scores, eval_scores, all_groups
            ):
                valid = int(is_standard_aa20(seq))
                pred = int(eval_s >= args.threshold)
                writer.writerow([rid, label, f"{raw_s:.6f}", pred, valid, group])
        print(f"Saved per-sequence predictions -> {args.out_csv}")

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "checkpoint": str(args.checkpoint),
            "test_csv": str(args.test_csv),
            "threshold": args.threshold,
            "require_standard_aa20": bool(args.require_standard_aa20),
            "metrics": metrics,
            "per_group_metrics": pg,
            "bands": bands,
        }
        args.out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Saved evaluation summary -> {args.out_json}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
