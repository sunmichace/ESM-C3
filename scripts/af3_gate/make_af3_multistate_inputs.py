#!/usr/bin/env python3
"""Generate AlphaFold 3 JSON inputs for explicit homooligomeric states (C1/C2/C3/C4)."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import List

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from esm_c3.utils.seq_utils import monomerize_sequence, parse_fasta_records


def slugify(text: str) -> str:
    text = text.strip()
    text = re.sub(r"[^A-Za-z0-9_.-]+", "_", text)
    return text.strip("_") or "seq"


def suffix_for_copy_count(copy_count: int) -> str:
    return "monomer" if copy_count == 1 else f"homomer{copy_count}"


def chain_id_for_index(index: int) -> str:
    if index >= 26:
        raise ValueError("AF3 input generator currently supports at most 26 chains.")
    return chr(ord("A") + index)


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate AF3 JSON inputs for an explicit homooligomeric state.")
    ap.add_argument("--fasta", type=Path, required=True, help="Input monomer or tied-chain FASTA.")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for AF3 JSON files.")
    ap.add_argument("--state-name", required=True, help="State label, e.g. c1, c2, c3, c4.")
    ap.add_argument("--copy-count", type=int, required=True, help="Number of identical chains in this state.")
    ap.add_argument("--model-seed", type=int, default=1, help="AF3 model seed (default: 1).")
    ap.add_argument("--max-seqs", type=int, default=0, help="Limit number of sequences (0 = all).")
    ap.add_argument("--manifest", type=Path, default=None, help="Optional TSV manifest path.")
    args = ap.parse_args()

    if args.copy_count < 1:
        raise SystemExit("--copy-count must be >= 1")

    records = parse_fasta_records(args.fasta)
    if args.max_seqs > 0:
        records = records[: args.max_seqs]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    suffix = suffix_for_copy_count(args.copy_count)
    manifest_rows: List[dict[str, str]] = []

    for base_id, _header, seq in records:
        monomer_seq = monomerize_sequence(seq)
        af3_name = f"{slugify(base_id)}_{suffix}"
        payload = {
            "name": af3_name,
            "sequences": [
                {"protein": {"id": chain_id_for_index(i), "sequence": monomer_seq}}
                for i in range(args.copy_count)
            ],
            "modelSeeds": [args.model_seed],
            "dialect": "alphafold3",
            "version": 1,
        }
        out_path = args.out_dir / f"{af3_name}.json"
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        manifest_rows.append(
            {
                "id": base_id,
                "state_name": args.state_name,
                "copy_count": str(args.copy_count),
                "af3_name": af3_name,
                "json_path": str(out_path),
                "monomer_sequence": monomer_seq,
            }
        )

    if args.manifest is not None:
        args.manifest.parent.mkdir(parents=True, exist_ok=True)
        with args.manifest.open("w", encoding="utf-8") as handle:
            handle.write("id\tstate_name\tcopy_count\taf3_name\tjson_path\tmonomer_sequence\n")
            for row in manifest_rows:
                handle.write(
                    "\t".join(
                        row[key]
                        for key in ("id", "state_name", "copy_count", "af3_name", "json_path", "monomer_sequence")
                    )
                    + "\n"
                )

    print(f"Wrote {len(manifest_rows)} AF3 JSON inputs for state={args.state_name} into {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
