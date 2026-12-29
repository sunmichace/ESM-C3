#!/usr/bin/env python3
"""Merge ProteinMPNN FASTA files with collision-free unique record IDs."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from esm_c3.utils.seq_utils import parse_fasta_records, wrap_sequence


def main() -> int:
    ap = argparse.ArgumentParser(description="Merge ProteinMPNN FASTA files with unique IDs.")
    ap.add_argument("--in-dir", type=Path, required=True, help="Directory containing ProteinMPNN *.fa files.")
    ap.add_argument("--glob", dest="glob_pat", default="*.fa", help="Glob pattern (default: *.fa).")
    ap.add_argument("--out", type=Path, required=True, help="Merged FASTA output path.")
    args = ap.parse_args()

    fastas = sorted(args.in_dir.glob(args.glob_pat))
    if not fastas:
        raise SystemExit(f"No FASTA files matching '{args.glob_pat}' found in {args.in_dir}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    with args.out.open("w", encoding="utf-8") as fout:
        for fp in fastas:
            records = parse_fasta_records(fp)
            if not records:
                continue
            prefix = fp.stem
            for idx, (_rid, header, seq) in enumerate(records, start=1):
                new_id = f"{prefix}|{idx:04d}"
                fout.write(f">{new_id} {header}\n{wrap_sequence(seq)}\n")
                total += 1

    print(f"Merged {len(fastas)} FASTA files ({total} records) -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
