#!/usr/bin/env python3
"""Merge C3 state-screen and C3 assembly-filter outputs into a final C3 specificity call."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List


def read_tsv_optional(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def index_by_id(rows: List[Dict[str, str]]) -> Dict[str, Dict[str, str]]:
    out: Dict[str, Dict[str, str]] = {}
    for row in rows:
        design_id = (row.get("id") or "").strip()
        if design_id:
            out[design_id] = row
    return out


def boolish(value: str | None) -> bool:
    if value is None:
        return False
    return value.strip().lower() in {"1", "true", "t", "yes", "y"}


def main() -> int:
    ap = argparse.ArgumentParser(description="Merge Level 3 state screen and Level 4 assembly filter into final C3 summary.")
    ap.add_argument("--state-screen-tsv", required=True)
    ap.add_argument("--level4-tsv", required=True, help="Level 4 TSV path (missing file is allowed).")
    ap.add_argument("--out", required=True, help="Output final summary TSV path.")
    ap.add_argument("--out-prefix", required=True, help="Output prefix for final keep/drop IDs.")
    args = ap.parse_args()

    state_by_id = index_by_id(read_tsv_optional(Path(args.state_screen_tsv)))
    level4_by_id = index_by_id(read_tsv_optional(Path(args.level4_tsv)))

    all_ids = sorted(set(state_by_id) | set(level4_by_id))
    rows: List[Dict[str, str]] = []
    keep_ids: List[str] = []
    drop_ids: List[str] = []

    for design_id in all_ids:
        state = state_by_id.get(design_id, {})
        level4 = level4_by_id.get(design_id, {})

        final_reasons: List[str] = []
        if not boolish(state.get("pass_level3_c3_specific")):
            final_reasons.append("level3_c3_specific_false")
        if boolish(state.get("pass_level3_c3_specific")) and not level4:
            final_reasons.append("level4_missing")
        if level4 and not boolish(level4.get("pass_level4_c3")):
            final_reasons.append("level4_c3_false")

        final_is_c3 = not final_reasons
        if final_is_c3:
            final_call = "c3_specific_protein"
        elif boolish(state.get("pass_level2_c3")) and not boolish(state.get("pass_level3_c3_specific")):
            final_call = "c3_positive_but_alt_state_competitive"
        elif boolish(state.get("pass_level3_c3_specific")) and level4 and not boolish(level4.get("pass_level4_c3")):
            final_call = "c3_specific_but_geometry_or_interface_fail"
        else:
            final_call = "not_c3_specific"

        row = dict(state)
        row.update(
            {
                "level4_pass_c3_geometry": level4.get("pass_c3_geometry", ""),
                "level4_pass_c3_assembly": level4.get("pass_c3_assembly", ""),
                "level4_pass_level4_c3": level4.get("pass_level4_c3", ""),
                "level4_classification": level4.get("classification", ""),
                "level4_reasons": level4.get("reasons", ""),
                "level4_pair_distance_cv": level4.get("pair_distance_cv", ""),
                "level4_chain_radius_cv": level4.get("chain_radius_cv", ""),
                "level4_bsa_chain_cv": level4.get("bsa_chain_cv", ""),
                "level4_interface_plddt_mean": level4.get("interface_plddt_mean", ""),
                "level4_ipae_mean": level4.get("ipae_mean", ""),
                "level4_bsa_per_chain_mean": level4.get("bsa_per_chain_mean", ""),
                "level4_contacts_atom": level4.get("contacts_atom", ""),
                "final_is_c3_specific": "1" if final_is_c3 else "0",
                "final_call": final_call,
                "final_reasons": ",".join(final_reasons),
            }
        )
        rows.append(row)
        (keep_ids if final_is_c3 else drop_ids).append(design_id)

    if not rows:
        raise SystemExit("No rows available to summarize.")

    fieldnames = list(rows[0].keys())
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        handle.write("\t".join(fieldnames) + "\n")
        for row in rows:
            handle.write("\t".join("" if row.get(key) is None else str(row.get(key)) for key in fieldnames) + "\n")

    keep_path = Path(f"{args.out_prefix}.keep_ids.txt")
    drop_path = Path(f"{args.out_prefix}.drop_ids.txt")
    keep_path.parent.mkdir(parents=True, exist_ok=True)
    drop_path.parent.mkdir(parents=True, exist_ok=True)
    keep_path.write_text("\n".join(keep_ids) + ("\n" if keep_ids else ""), encoding="utf-8")
    drop_path.write_text("\n".join(drop_ids) + ("\n" if drop_ids else ""), encoding="utf-8")

    print(f"Wrote {args.out} with {len(rows)} rows")
    print(f"Final C3-specific keep: {len(keep_ids)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
