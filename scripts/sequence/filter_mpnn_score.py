#!/usr/bin/env python3
"""Pre-filter designed sequences by ProteinMPNN global_score or score from FASTA headers."""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from esm_c3.utils.seq_utils import parse_fasta_records, wrap_sequence

SCORE_RE = re.compile(r"(?:^|[\s,])(?P<key>global_score|score)\s*[=:]\s*(?P<val>-?\d+(?:\.\d+)?)")


def extract_score(header: str, prefer: str = "global_score") -> Optional[float]:
    found: Dict[str, float] = {}
    for match in SCORE_RE.finditer(header):
        found[match.group("key")] = float(match.group("val"))
    if prefer in found:
        return found[prefer]
    if "score" in found:
        return found["score"]
    if "global_score" in found:
        return found["global_score"]
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description="Filter FASTA sequences by ProteinMPNN score quantile.")
    ap.add_argument("--fasta", nargs="+", required=True, help="Input FASTA file(s).")
    ap.add_argument("--keep-frac", type=float, default=0.5, help="Fraction of scored sequences to keep (default: 0.5).")
    ap.add_argument(
        "--lower-is-better",
        action="store_true",
        help="Treat score as loss/NLL where lower is better (standard for ProteinMPNN global_score).",
    )
    ap.add_argument("--prefer", choices=["global_score", "score"], default="global_score")
    ap.add_argument("--out-prefix", required=True, help="Output prefix for .kept.fasta, .tsv, .keep_ids.txt, .drop_ids.txt.")
    args = ap.parse_args()

    if not (0.0 < args.keep_frac <= 1.0):
        ap.error("--keep-frac must be in (0, 1].")

    all_recs: List[Tuple[str, str, str, Optional[float], str]] = []
    for fp in args.fasta:
        for rid, header, seq in parse_fasta_records(fp):
            all_recs.append((rid, header, seq, extract_score(header, prefer=args.prefer), fp))

    scored = [rec for rec in all_recs if rec[3] is not None]
    missing = [rec for rec in all_recs if rec[3] is None]
    if not scored:
        ap.error("No sequences had parseable score/global_score in FASTA headers.")

    scored_sorted = sorted(scored, key=lambda rec: float(rec[3]), reverse=not args.lower_is_better)
    keep_n = max(1, int(round(len(scored_sorted) * args.keep_frac)))
    keep_set = {rec[0] for rec in scored_sorted[:keep_n]}

    kept_records: List[Tuple[str, str, str]] = []
    keep_ids: List[str] = []
    drop_ids: List[str] = []
    rows: List[str] = ["\t".join(["id", "score", "keep", "source_fasta", "header"])]

    for rid, header, seq, score, fp in all_recs:
        keep = rid in keep_set
        if keep:
            kept_records.append((rid, header, seq))
            keep_ids.append(rid)
        else:
            drop_ids.append(rid)
        rows.append("\t".join([rid, "" if score is None else str(score), "1" if keep else "0", fp, header]))

    out_prefix = Path(args.out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    out_fa = Path(f"{args.out_prefix}.kept.fasta")
    out_tsv = Path(f"{args.out_prefix}.tsv")
    out_keep = Path(f"{args.out_prefix}.keep_ids.txt")
    out_drop = Path(f"{args.out_prefix}.drop_ids.txt")

    with out_fa.open("w", encoding="utf-8") as handle:
        for _rid, header, seq in kept_records:
            handle.write(f">{header}\n{wrap_sequence(seq)}\n")
    out_tsv.write_text("\n".join(rows) + "\n", encoding="utf-8")
    out_keep.write_text("\n".join(keep_ids) + ("\n" if keep_ids else ""), encoding="utf-8")
    out_drop.write_text("\n".join(drop_ids) + ("\n" if drop_ids else ""), encoding="utf-8")

    if missing:
        print(f"Warning: {len(missing)} record(s) had no parseable score and were dropped.")
    print(f"Kept {len(kept_records)}/{len(all_recs)} sequences -> {out_fa}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
