#!/usr/bin/env python3
"""Collect passing AF3 C3 model.cif and confidences.json files into a flat directory."""

from __future__ import annotations

import argparse
import glob
import os
import shutil
from pathlib import Path


def find_model(results_dir: Path) -> str | None:
    paths = glob.glob(str(results_dir / "**" / "*_model.cif"), recursive=True)
    non_seed = [p for p in paths if "seed-" not in p]
    cand = non_seed if non_seed else paths
    cand = sorted(cand, key=lambda p: (p.count(os.sep), len(p)))
    return cand[0] if cand else None


def find_conf(results_dir: Path) -> str | None:
    paths = glob.glob(str(results_dir / "**" / "*_confidences.json"), recursive=True)
    paths = [p for p in paths if not os.path.basename(p).endswith("_summary_confidences.json")]
    cand = sorted(paths, key=lambda p: (p.count(os.sep), len(p)))
    return cand[0] if cand else None


def main() -> int:
    ap = argparse.ArgumentParser(description="Copy selected AF3 C3 structures and confidences to a flat directory.")
    ap.add_argument("--keep-ids", type=Path, required=True, help="Keep IDs list (one ID per line).")
    ap.add_argument("--af3-complex-out", type=Path, required=True, help="AF3 C3 outputs base directory.")
    ap.add_argument("--out-dir", type=Path, required=True, help="Destination directory for flattened CIF/JSON pairs.")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    kept = [line.strip() for line in args.keep_ids.read_text(encoding="utf-8").splitlines() if line.strip()]
    copied = 0
    for seq_base in kept:
        res_dir = args.af3_complex_out / f"{seq_base}_homomer3_results"
        if not res_dir.is_dir():
            continue
        model = find_model(res_dir)
        if not model:
            continue
        conf = find_conf(res_dir)
        shutil.copy2(model, args.out_dir / f"{seq_base}_homomer3_model.cif")
        if conf:
            shutil.copy2(conf, args.out_dir / f"{seq_base}_homomer3_confidences.json")
        copied += 1

    print(f"Collected {copied} model.cif files into {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
