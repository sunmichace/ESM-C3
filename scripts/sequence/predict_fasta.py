#!/usr/bin/env python3
"""Run trained ESM-C3 sequence-only inference on an arbitrary FASTA file.

Supports both full C3Classifier checkpoints (bundled ESM-2 + MLP) and lightweight
MLP head-only checkpoints (auto-loads the frozen ESM-2 backbone).
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import torch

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
from esm_c3.model.classifier import load_c3_classifier
from esm_c3.utils.seq_utils import (
    is_standard_aa20,
    monomerize_sequence,
    parse_fasta_records,
    wrap_sequence,
)


def score_band(score: float, likely_threshold: float, non_c3_threshold: float) -> str:
    if score >= likely_threshold:
        return "C3-likely"
    if score <= non_c3_threshold:
        return "non-C3-likely"
    return "uncertain"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run ESM-C3 sequence-only inference on a FASTA file.")
    parser.add_argument("--fasta", type=Path, required=True, help="Input FASTA file.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Trained full or head-only .pt checkpoint.")
    parser.add_argument("--out-csv", type=Path, required=True, help="Prediction CSV output path.")
    parser.add_argument("--out-keep-fasta", type=Path, required=True, help="FASTA of sequences passing the sequence gate.")
    parser.add_argument("--out-keep-ids", type=Path, required=True, help="Kept sequence IDs (one per line).")
    parser.add_argument("--out-drop-ids", type=Path, required=True, help="Dropped sequence IDs (one per line).")
    parser.add_argument("--threshold", type=float, default=DECISION_THRESHOLD, help="C3 probability threshold (default: 0.5).")
    parser.add_argument("--likely-threshold", type=float, default=C3_LIKELY_THRESHOLD)
    parser.add_argument("--non-c3-threshold", type=float, default=NON_C3_LIKELY_THRESHOLD)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default=DEVICE)
    parser.add_argument(
        "--model-name",
        default=ESM_MODEL_NAME,
        help="ESM-2 model name or local .pt path (used for head-only checkpoints).",
    )
    parser.add_argument("--embed-dim", type=int, default=ESM_EMBED_DIM)
    parser.add_argument("--hidden-dim", type=int, default=HIDDEN_DIM)
    parser.add_argument("--hidden-dim-2", type=int, default=HIDDEN_DIM_2)
    parser.add_argument("--dropout", type=float, default=DROPOUT)
    parser.add_argument(
        "--allow-non-standard-aa",
        action="store_true",
        help="Disable the default standard 20-AA filter during keep/drop decision.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    records = parse_fasta_records(args.fasta)
    if not records:
        raise SystemExit(f"No FASTA records found: {args.fasta}")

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

    rows: list[dict[str, str]] = []
    keep_records: list[tuple[str, str, str]] = []
    keep_ids: list[str] = []
    drop_ids: list[str] = []

    with torch.no_grad():
        for start in range(0, len(records), args.batch_size):
            batch = records[start : start + args.batch_size]
            ids = [item[0] for item in batch]
            headers = [item[1] for item in batch]
            seqs = [monomerize_sequence(item[2]) for item in batch]
            scores = model.predict_proba(seqs).cpu().numpy().flatten().tolist()
            for rid, header, seq, score in zip(ids, headers, seqs, scores):
                valid = is_standard_aa20(seq)
                keep = (valid or args.allow_non_standard_aa) and float(score) >= args.threshold
                pred_band = score_band(float(score), args.likely_threshold, args.non_c3_threshold)
                rows.append(
                    {
                        "id": rid,
                        "sequence": seq,
                        "length": str(len(seq)),
                        "p_c3": f"{float(score):.6f}",
                        "pred_label": "1" if keep else "0",
                        "pred_band": pred_band,
                        "valid_aa20": "1" if valid else "0",
                        "header": header,
                    }
                )
                if keep:
                    keep_records.append((rid, header, seq))
                    keep_ids.append(rid)
                else:
                    drop_ids.append(rid)

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.out_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["id", "sequence", "length", "p_c3", "pred_label", "pred_band", "valid_aa20", "header"],
        )
        writer.writeheader()
        writer.writerows(rows)

    args.out_keep_fasta.parent.mkdir(parents=True, exist_ok=True)
    with args.out_keep_fasta.open("w", encoding="utf-8") as handle:
        for _rid, header, seq in keep_records:
            handle.write(f">{header}\n{wrap_sequence(seq)}\n")

    args.out_keep_ids.parent.mkdir(parents=True, exist_ok=True)
    args.out_drop_ids.parent.mkdir(parents=True, exist_ok=True)
    args.out_keep_ids.write_text("\n".join(keep_ids) + ("\n" if keep_ids else ""), encoding="utf-8")
    args.out_drop_ids.write_text("\n".join(drop_ids) + ("\n" if drop_ids else ""), encoding="utf-8")
    print(f"Sequence-only keep: {len(keep_ids)}/{len(records)} -> {args.out_keep_fasta}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
