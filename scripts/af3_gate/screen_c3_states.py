#!/usr/bin/env python3
"""Multi-state C3 specificity screening from C1/C3 target states and C2/C4 competitive states."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple


def read_tsv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def index_by_id(rows: List[Dict[str, str]]) -> Dict[str, Dict[str, str]]:
    out: Dict[str, Dict[str, str]] = {}
    for row in rows:
        design_id = (row.get("id") or "").strip()
        if design_id:
            out[design_id] = row
    return out


def to_float(value: Optional[str]) -> Optional[float]:
    if value is None:
        return None
    text = value.strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def boolish(value: Optional[str]) -> bool:
    if value is None:
        return False
    return value.strip().lower() in {"1", "true", "t", "yes", "y"}


def parse_alt_arg(item: str) -> Tuple[str, Path]:
    if "=" not in item:
        raise ValueError(f"Bad --alt-state value: {item} (expected NAME=path.tsv)")
    name, path = item.split("=", 1)
    name = name.strip().lower()
    path = path.strip()
    if not name or not path:
        raise ValueError(f"Bad --alt-state value: {item} (expected NAME=path.tsv)")
    return name, Path(path)


def write_ids(prefix: str, keep_ids: List[str], drop_ids: List[str]) -> None:
    keep_path = Path(f"{prefix}.keep_ids.txt")
    drop_path = Path(f"{prefix}.drop_ids.txt")
    keep_path.parent.mkdir(parents=True, exist_ok=True)
    drop_path.parent.mkdir(parents=True, exist_ok=True)
    keep_path.write_text("\n".join(keep_ids) + ("\n" if keep_ids else ""), encoding="utf-8")
    drop_path.write_text("\n".join(drop_ids) + ("\n" if drop_ids else ""), encoding="utf-8")


def apply_config_defaults(args: argparse.Namespace) -> argparse.Namespace:
    if not args.config:
        return args
    cfg_raw = json.loads(Path(args.config).read_text(encoding="utf-8"))
    thr = cfg_raw.get("thresholds", cfg_raw)
    mapping = {
        "c1_plddt_min": "c1_plddt_min",
        "c3_plddt_min": "c3_plddt_min",
        "c3_ipae_max": "c3_ipae_max",
        "alt_plddt_max": "alt_plddt_max",
        "alt_ipae_min": "alt_ipae_min",
        "c3_alt_plddt_margin_min": "c3_alt_plddt_margin_min",
    }
    for cfg_key, attr in mapping.items():
        if getattr(args, attr) is None and cfg_key in thr:
            setattr(args, attr, float(thr[cfg_key]))
    if not args.allow_missing_alt_states and thr.get("allow_missing_alt_states"):
        args.allow_missing_alt_states = True
    if not args.ignore_c3_reference_pass and thr.get("ignore_c3_reference_pass"):
        args.ignore_c3_reference_pass = True
    return args


def main() -> int:
    ap = argparse.ArgumentParser(description="Screen explicit C1/C2/C3/C4 AF3 states for C3 specificity.")
    ap.add_argument("--config", type=Path, default=None, help="Optional calibrated_hard_gate_v1.json config.")
    ap.add_argument("--c1-tsv", required=True, help="C1 / monomer AF3 metric TSV.")
    ap.add_argument("--c3-tsv", required=True, help="C3 / trimer AF3 metric TSV.")
    ap.add_argument(
        "--alt-state",
        action="append",
        default=[],
        help="Alternative state TSV as NAME=path.tsv, e.g. c2=... or c4=...",
    )
    ap.add_argument("--c3-reference-tsv", default=None, help="Optional reference-aware C3 validation TSV.")
    ap.add_argument("--out", required=True, help="Output combined state-screen TSV.")
    ap.add_argument("--level1p5-prefix", required=True, help="Output prefix for C1 foldability keep/drop.")
    ap.add_argument("--level2-prefix", required=True, help="Output prefix for C3 positive keep/drop.")
    ap.add_argument("--level3-prefix", required=True, help="Output prefix for C3 specificity keep/drop.")

    ap.add_argument("--c1-plddt-min", type=float, default=None)
    ap.add_argument("--c3-plddt-min", type=float, default=None)
    ap.add_argument("--c3-ipae-max", type=float, default=None)
    ap.add_argument("--c3-reference-pass-col", default="pass_level2")
    ap.add_argument("--c3-reference-rmsd-col", default="complex_rmsd")
    ap.add_argument("--ignore-c3-reference-pass", action="store_true")

    ap.add_argument("--alt-plddt-max", type=float, default=None)
    ap.add_argument("--alt-ipae-min", type=float, default=None)
    ap.add_argument("--c3-alt-plddt-margin-min", type=float, default=None)
    ap.add_argument("--allow-missing-alt-states", action="store_true")
    args = apply_config_defaults(ap.parse_args())

    c1_plddt_min = 80.0 if args.c1_plddt_min is None else args.c1_plddt_min
    c3_plddt_min = 76.282667 if args.c3_plddt_min is None else args.c3_plddt_min
    c3_ipae_max = 14.225889 if args.c3_ipae_max is None else args.c3_ipae_max
    alt_plddt_max = 999.0 if args.alt_plddt_max is None else args.alt_plddt_max
    alt_ipae_min = -999.0 if args.alt_ipae_min is None else args.alt_ipae_min
    c3_alt_margin_min = -6.6628 if args.c3_alt_plddt_margin_min is None else args.c3_alt_plddt_margin_min

    c1_by_id = index_by_id(read_tsv(Path(args.c1_tsv)))
    c3_by_id = index_by_id(read_tsv(Path(args.c3_tsv)))
    alt_tables = [
        (name, index_by_id(read_tsv(path)))
        for name, path in (parse_alt_arg(item) for item in args.alt_state)
    ]
    ref_by_id = index_by_id(read_tsv(Path(args.c3_reference_tsv))) if args.c3_reference_tsv else {}

    all_ids = set(c1_by_id) | set(c3_by_id) | set(ref_by_id)
    for _name, table in alt_tables:
        all_ids |= set(table)

    rows: List[Dict[str, object]] = []
    level1_keep: List[str] = []
    level1_drop: List[str] = []
    level2_keep: List[str] = []
    level2_drop: List[str] = []
    level3_keep: List[str] = []
    level3_drop: List[str] = []

    alt_names = [name for name, _table in alt_tables]

    for design_id in sorted(all_ids):
        c1 = c1_by_id.get(design_id, {})
        c3 = c3_by_id.get(design_id, {})
        ref = ref_by_id.get(design_id, {})

        c1_plddt = to_float(c1.get("complex_plddt"))
        c3_plddt = to_float(c3.get("complex_plddt"))
        c3_ipae = to_float(c3.get("ipae_mean"))
        c3_ref_rmsd = to_float(ref.get(args.c3_reference_rmsd_col))

        reasons_level1: List[str] = []
        if not c1:
            reasons_level1.append("c1_missing")
        elif not boolish(c1.get("basic_ok")):
            reasons_level1.append("c1_basic_fail")
        if c1_plddt is None:
            reasons_level1.append("c1_plddt_missing")
        elif c1_plddt < c1_plddt_min:
            reasons_level1.append(f"c1_plddt<{c1_plddt_min}")
        pass_level1 = not reasons_level1

        reasons_level2: List[str] = []
        if not pass_level1:
            reasons_level2.append("level1p5_false")
        if not c3:
            reasons_level2.append("c3_missing")
        elif not boolish(c3.get("basic_ok")):
            reasons_level2.append("c3_basic_fail")
        if c3_plddt is None:
            reasons_level2.append("c3_plddt_missing")
        elif c3_plddt < c3_plddt_min:
            reasons_level2.append(f"c3_plddt<{c3_plddt_min}")
        if c3_ipae is None:
            reasons_level2.append("c3_ipae_missing")
        elif c3_ipae > c3_ipae_max:
            reasons_level2.append(f"c3_ipae>{c3_ipae_max}")
        if args.c3_reference_tsv and not args.ignore_c3_reference_pass:
            if not ref:
                reasons_level2.append("c3_reference_missing")
            elif not boolish(ref.get(args.c3_reference_pass_col)):
                reasons_level2.append("c3_reference_false")
        pass_level2 = not reasons_level2

        missing_alt_states: List[str] = []
        unstable_alt_states: List[str] = []
        competitive_alt_states: List[str] = []
        best_alt_state = ""
        best_alt_plddt: Optional[float] = None
        best_alt_ipae: Optional[float] = None
        alt_field_values: Dict[str, object] = {}

        for alt_name, alt_by_id in alt_tables:
            alt = alt_by_id.get(design_id, {})
            alt_prefix = alt_name.lower()
            alt_plddt = to_float(alt.get("complex_plddt"))
            alt_ipae = to_float(alt.get("ipae_mean"))
            alt_basic_ok = boolish(alt.get("basic_ok")) if alt else False

            alt_field_values[f"{alt_prefix}_plddt"] = None if alt_plddt is None else round(alt_plddt, 3)
            alt_field_values[f"{alt_prefix}_ipae"] = None if alt_ipae is None else round(alt_ipae, 3)
            alt_field_values[f"{alt_prefix}_basic_ok"] = int(alt_basic_ok) if alt else 0

            alt_unstable: Optional[int] = None
            if not alt:
                missing_alt_states.append(alt_name)
            elif not alt_basic_ok:
                missing_alt_states.append(f"{alt_name}:basic_fail")
            elif alt_plddt is None and alt_ipae is None:
                missing_alt_states.append(f"{alt_name}:metrics_missing")
            else:
                unstable = False
                if alt_plddt is not None and alt_plddt <= alt_plddt_max:
                    unstable = True
                if alt_ipae is not None and alt_ipae >= alt_ipae_min:
                    unstable = True
                alt_unstable = int(unstable)
                if unstable:
                    unstable_alt_states.append(alt_name)
                else:
                    competitive_alt_states.append(alt_name)
                if alt_plddt is not None and (best_alt_plddt is None or alt_plddt > best_alt_plddt):
                    best_alt_plddt = alt_plddt
                    best_alt_ipae = alt_ipae
                    best_alt_state = alt_name

            alt_field_values[f"{alt_prefix}_unstable"] = alt_unstable

        c3_minus_best_alt_plddt = None
        if c3_plddt is not None and best_alt_plddt is not None:
            c3_minus_best_alt_plddt = round(c3_plddt - best_alt_plddt, 3)

        reasons_level3: List[str] = []
        if not pass_level2:
            reasons_level3.append("level2_false")
        if alt_names and missing_alt_states and not args.allow_missing_alt_states:
            reasons_level3.append("alt_missing:" + ",".join(missing_alt_states))
        if alt_names and not best_alt_state and not args.allow_missing_alt_states:
            reasons_level3.append("best_alt_missing")
        if c3_minus_best_alt_plddt is None:
            if not args.allow_missing_alt_states:
                reasons_level3.append("c3_alt_margin_missing")
        elif c3_minus_best_alt_plddt < c3_alt_margin_min:
            reasons_level3.append(f"c3_alt_margin<{c3_alt_margin_min}")
        if competitive_alt_states:
            reasons_level3.append("alt_competitive:" + ",".join(competitive_alt_states))
        pass_level3 = not reasons_level3

        if pass_level3:
            classification = "c3_specific_candidate"
        elif pass_level2:
            classification = "c3_positive_but_alt_competitive"
        elif pass_level1:
            classification = "folded_monomer_but_c3_not_proven"
        else:
            classification = "not_c3_candidate"

        row: Dict[str, object] = {
            "id": design_id,
            "c1_plddt": None if c1_plddt is None else round(c1_plddt, 3),
            "c1_basic_ok": int(boolish(c1.get("basic_ok"))) if c1 else 0,
            "c3_plddt": None if c3_plddt is None else round(c3_plddt, 3),
            "c3_ipae": None if c3_ipae is None else round(c3_ipae, 3),
            "c3_basic_ok": int(boolish(c3.get("basic_ok"))) if c3 else 0,
            "c3_reference_pass": "" if not ref else int(boolish(ref.get(args.c3_reference_pass_col))),
            "c3_reference_rmsd": None if c3_ref_rmsd is None else round(c3_ref_rmsd, 3),
            "pass_level1p5_c1": int(pass_level1),
            "reasons_level1p5": ",".join(reasons_level1),
            "pass_level2_c3": int(pass_level2),
            "reasons_level2": ",".join(reasons_level2),
            "best_alt_state": best_alt_state,
            "best_alt_plddt": None if best_alt_plddt is None else round(best_alt_plddt, 3),
            "best_alt_ipae": None if best_alt_ipae is None else round(best_alt_ipae, 3),
            "c3_minus_best_alt_plddt": c3_minus_best_alt_plddt,
            "alt_states_considered": ",".join(alt_names),
            "alt_states_missing": ",".join(missing_alt_states),
            "alt_states_unstable": ",".join(unstable_alt_states),
            "alt_states_competitive": ",".join(competitive_alt_states),
            "pass_level3_c3_specific": int(pass_level3),
            "reasons_level3": ",".join(reasons_level3),
            "classification": classification,
        }
        row.update(alt_field_values)
        rows.append(row)

        (level1_keep if pass_level1 else level1_drop).append(design_id)
        (level2_keep if pass_level2 else level2_drop).append(design_id)
        (level3_keep if pass_level3 else level3_drop).append(design_id)

    rows.sort(
        key=lambda row: (
            -int(row["pass_level3_c3_specific"]),
            -int(row["pass_level2_c3"]),
            -int(row["pass_level1p5_c1"]),
            row["id"],
        )
    )

    fieldnames = [
        "id",
        "c1_plddt",
        "c1_basic_ok",
        "c3_plddt",
        "c3_ipae",
        "c3_basic_ok",
        "c3_reference_pass",
        "c3_reference_rmsd",
        "pass_level1p5_c1",
        "reasons_level1p5",
        "pass_level2_c3",
        "reasons_level2",
    ]
    for alt_name in alt_names:
        alt_prefix = alt_name.lower()
        fieldnames.extend(
            [
                f"{alt_prefix}_plddt",
                f"{alt_prefix}_ipae",
                f"{alt_prefix}_basic_ok",
                f"{alt_prefix}_unstable",
            ]
        )
    fieldnames.extend(
        [
            "best_alt_state",
            "best_alt_plddt",
            "best_alt_ipae",
            "c3_minus_best_alt_plddt",
            "alt_states_considered",
            "alt_states_missing",
            "alt_states_unstable",
            "alt_states_competitive",
            "pass_level3_c3_specific",
            "reasons_level3",
            "classification",
        ]
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        handle.write("\t".join(fieldnames) + "\n")
        for row in rows:
            handle.write("\t".join("" if row.get(key) is None else str(row.get(key)) for key in fieldnames) + "\n")

    write_ids(args.level1p5_prefix, level1_keep, level1_drop)
    write_ids(args.level2_prefix, level2_keep, level2_drop)
    write_ids(args.level3_prefix, level3_keep, level3_drop)

    print(f"Wrote {args.out} with {len(rows)} rows")
    print(f"Level1.5 keep: {len(level1_keep)}")
    print(f"Level2 keep: {len(level2_keep)}")
    print(f"Level3 keep: {len(level3_keep)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
