#!/usr/bin/env python3
"""Collect AlphaFold 3 confidence metrics (pLDDT, ipAE, chain checks) for one oligomeric state."""

from __future__ import annotations

import argparse
import glob
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from esm_c3.structure.struct_utils import (
    chain_ids_in_order,
    compute_ipae_mean_from_token_chains,
    is_homomeric,
    load_model,
    mean_bfactor,
    read_af3_confidences_json,
    sequences_from_atoms,
    write_tsv,
)


def _pick_best(paths: List[str]) -> Optional[str]:
    if not paths:
        return None
    non_seed = [path for path in paths if "seed-" not in path]
    candidates = non_seed if non_seed else paths
    candidates = sorted(candidates, key=lambda path: (path.count(os.sep), len(path)))
    return candidates[0]


def _find_model(results_dir: str) -> Optional[str]:
    return _pick_best(glob.glob(os.path.join(results_dir, "**", "*_model.cif"), recursive=True))


def _find_conf(results_dir: str) -> Optional[str]:
    hits = glob.glob(os.path.join(results_dir, "**", "*_confidences.json"), recursive=True)
    hits = [path for path in hits if not os.path.basename(path).endswith("_summary_confidences.json")]
    return _pick_best(hits)


def suffix_for_copy_count(copy_count: int) -> str:
    return "monomer" if copy_count == 1 else f"homomer{copy_count}"


def strip_state_suffix(name: str, copy_count: int) -> str:
    suffix = f"_{suffix_for_copy_count(copy_count)}"
    if name.endswith("_results"):
        name = name[: -len("_results")]
    if name.endswith(suffix):
        return name[: -len(suffix)]
    return name


def main() -> int:
    ap = argparse.ArgumentParser(description="Collect AF3 confidence and basic chain checks for one state.")
    ap.add_argument("--af3-out", required=True, help="AF3 output directory containing *_results subdirectories.")
    ap.add_argument("--state-name", required=True, help="State label, e.g. c1, c2, c3, c4.")
    ap.add_argument("--copy-count", type=int, required=True, help="Expected number of identical chains.")
    ap.add_argument("--out", required=True, help="Output TSV path.")
    args = ap.parse_args()

    results_dirs = sorted(glob.glob(os.path.join(args.af3_out, "*_results")))
    rows: List[Dict[str, object]] = []

    for results_dir in results_dirs:
        raw_id = os.path.basename(results_dir)
        design_id = strip_state_suffix(raw_id, args.copy_count)

        pred_model = _find_model(results_dir)
        pred_conf = _find_conf(results_dir)

        n_chains = None
        chain_ids = ""
        chain_lengths = ""
        homomeric_by_atoms = None
        basic_reasons: List[str] = []
        complex_plddt = None
        ipae_mean = None

        if pred_model is None:
            basic_reasons.append("model_missing")
        else:
            try:
                model = load_model(pred_model)
            except Exception:
                model = None
                basic_reasons.append("model_parse_failed")

            if model is not None:
                chain_id_list = chain_ids_in_order(model)
                n_chains = len(chain_id_list)
                chain_ids = ",".join(chain_id_list)
                seqs = sequences_from_atoms(model)
                chain_lengths = ",".join(str(len(seqs.get(cid, ""))) for cid in chain_id_list)
                homomeric_by_atoms = True if args.copy_count == 1 else is_homomeric(seqs)

                if n_chains != args.copy_count:
                    basic_reasons.append(f"n_chains!={args.copy_count}")
                if args.copy_count > 1 and homomeric_by_atoms is not True:
                    basic_reasons.append("not_homomeric_by_atoms")

                try:
                    complex_plddt = mean_bfactor(model, ca_only=True)
                except Exception:
                    complex_plddt = None

        if pred_conf is not None:
            try:
                conf = read_af3_confidences_json(pred_conf)
                ipae_mean = compute_ipae_mean_from_token_chains(conf["pae"], conf["token_chain_ids"])
            except Exception:
                ipae_mean = None

        rows.append(
            {
                "id": design_id,
                "state_name": args.state_name,
                "copy_count": args.copy_count,
                "results_dir": results_dir,
                "pred_model": pred_model,
                "pred_conf": pred_conf,
                "n_chains_model": n_chains,
                "chain_ids": chain_ids,
                "chain_lengths": chain_lengths,
                "homomeric_by_atoms": "" if homomeric_by_atoms is None else int(homomeric_by_atoms),
                "complex_plddt": None if complex_plddt is None else round(float(complex_plddt), 3),
                "ipae_mean": None if ipae_mean is None else round(float(ipae_mean), 3),
                "basic_ok": 0 if basic_reasons else 1,
                "reasons": ",".join(basic_reasons),
            }
        )

    fieldnames = [
        "id",
        "state_name",
        "copy_count",
        "results_dir",
        "pred_model",
        "pred_conf",
        "n_chains_model",
        "chain_ids",
        "chain_lengths",
        "homomeric_by_atoms",
        "complex_plddt",
        "ipae_mean",
        "basic_ok",
        "reasons",
    ]
    write_tsv(args.out, rows, fieldnames)
    print(f"Wrote {args.out} with {len(rows)} rows for state={args.state_name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
