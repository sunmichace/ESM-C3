#!/usr/bin/env python3
"""Build deduplicated train/val/test CSV splits from positive and negative FASTA files."""

from __future__ import annotations

import argparse
import csv
import hashlib
import random
import sys
from pathlib import Path
from typing import List, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from esm_c3.config import RANDOM_SEED, TRAIN_RATIO, VAL_RATIO
from esm_c3.utils.seq_utils import is_standard_aa20, parse_fasta_records


def load_fasta_entries(
    fasta_path: Path,
    label: int,
    group: str,
    require_standard_aa20: bool = True,
) -> List[dict]:
    """Load FASTA entries into standardized records."""
    entries: List[dict] = []
    for rid, _header, seq in parse_fasta_records(fasta_path):
        if not seq:
            continue
        if require_standard_aa20 and not is_standard_aa20(seq):
            continue
        entries.append(
            {
                "id": rid,
                "sequence": seq,
                "label": int(label),
                "group": group,
                "length": len(seq),
                "sha1": hashlib.sha1(seq.encode("utf-8")).hexdigest(),
            }
        )
    return entries


def deduplicate_by_sha1(entries: List[dict]) -> List[dict]:
    """Remove exact sequence duplicates, preserving first occurrence."""
    seen: set[str] = set()
    result: List[dict] = []
    for entry in entries:
        if entry["sha1"] not in seen:
            seen.add(entry["sha1"])
            result.append(entry)
    return result


def split_stratified_or_random(
    entries: List[dict],
    train_ratio: float = TRAIN_RATIO,
    val_ratio: float = VAL_RATIO,
    seed: int = RANDOM_SEED,
    stratify: bool = True,
) -> Tuple[List[dict], List[dict], List[dict]]:
    """Split entries into train/val/test lists."""
    rng = random.Random(seed)
    if not stratify:
        shuffled = list(entries)
        rng.shuffle(shuffled)
        n = len(shuffled)
        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)
        return shuffled[:n_train], shuffled[n_train : n_train + n_val], shuffled[n_train + n_val :]

    pos = [e for e in entries if e["label"] == 1]
    neg = [e for e in entries if e["label"] == 0]
    rng.shuffle(pos)
    rng.shuffle(neg)

    def _split_one(items: List[dict]) -> Tuple[List[dict], List[dict], List[dict]]:
        n = len(items)
        n_tr = int(n * train_ratio)
        n_va = int(n * val_ratio)
        return items[:n_tr], items[n_tr : n_tr + n_va], items[n_tr + n_va :]

    pos_tr, pos_va, pos_te = _split_one(pos)
    neg_tr, neg_va, neg_te = _split_one(neg)
    train = pos_tr + neg_tr
    val = pos_va + neg_va
    test = pos_te + neg_te
    rng.shuffle(train)
    rng.shuffle(val)
    rng.shuffle(test)
    return train, val, test


def write_split_csv(entries: List[dict], path: Path) -> None:
    """Write split records to CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "sequence", "label", "group", "length", "sha1"])
        for entry in entries:
            writer.writerow(
                [
                    entry["id"],
                    entry["sequence"],
                    entry["label"],
                    entry["group"],
                    entry["length"],
                    entry["sha1"],
                ]
            )


def main() -> int:
    parser = argparse.ArgumentParser(description="Build train/val/test CSV splits from C3 and non-C3 FASTA files.")
    parser.add_argument("--positive-fasta", type=Path, required=True, help="FASTA of positive C3 sequences.")
    parser.add_argument("--negative-fasta", type=Path, required=True, help="FASTA of negative non-C3 sequences.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory to write train/val/test/all CSVs.")
    parser.add_argument("--train-ratio", type=float, default=TRAIN_RATIO)
    parser.add_argument("--val-ratio", type=float, default=VAL_RATIO)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--allow-non-standard-aa", action="store_true", help="Keep sequences containing non-20AA symbols.")
    parser.add_argument("--no-stratify", action="store_true", help="Use unstratified random split instead of stratified.")
    args = parser.parse_args()

    require_std = not args.allow_non_standard_aa
    pos = load_fasta_entries(args.positive_fasta, label=1, group="c3_positive", require_standard_aa20=require_std)
    neg = load_fasta_entries(args.negative_fasta, label=0, group="non_c3", require_standard_aa20=require_std)

    pos_sha1 = {e["sha1"] for e in pos}
    neg_sha1 = {e["sha1"] for e in neg}
    overlap = pos_sha1 & neg_sha1
    if overlap:
        print(f"WARNING: {len(overlap)} identical sequence(s) appear in both positive and negative sets; removing overlaps.")
        pos = [e for e in pos if e["sha1"] not in overlap]
        neg = [e for e in neg if e["sha1"] not in overlap]

    all_entries = deduplicate_by_sha1(pos + neg)
    train, val, test = split_stratified_or_random(
        all_entries,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        seed=args.seed,
        stratify=not args.no_stratify,
    )

    write_split_csv(train, args.output_dir / "train.csv")
    write_split_csv(val, args.output_dir / "val.csv")
    write_split_csv(test, args.output_dir / "test.csv")
    write_split_csv(all_entries, args.output_dir / "all.csv")

    print(
        f"Wrote splits to {args.output_dir}: "
        f"train={len(train)}, val={len(val)}, test={len(test)}, total={len(all_entries)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
