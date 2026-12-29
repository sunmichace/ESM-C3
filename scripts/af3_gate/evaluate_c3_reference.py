#!/usr/bin/env python3
"""Optional reference-aware C3 positive validation against target backbone PDBs."""

from __future__ import annotations

import argparse
import glob
import itertools
import math
import os
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from Bio.PDB import Superimposer

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from esm_c3.structure.struct_utils import (
    chain_ids_in_order,
    compute_ipae_mean_from_token_chains,
    load_model,
    mean_bfactor,
    read_af3_confidences_json,
    write_tsv,
)


def _chain_ca_atoms(model) -> Dict[str, List]:
    out: Dict[str, List] = {}
    for chain in model.get_chains():
        atoms = [
            res["CA"]
            for res in chain.get_residues()
            if res.id[0] == " " and "CA" in res
        ]
        out[chain.id] = atoms
    return out


def _assemble_ca_atoms(
    ref_ca: Dict[str, List],
    pred_ca: Dict[str, List],
    ref_chain_order: List[str],
    pred_chain_order: List[str],
    require_same_len: bool,
) -> Optional[Tuple[List, List]]:
    fixed_atoms: List = []
    moving_atoms: List = []
    for ref_cid, pred_cid in zip(ref_chain_order, pred_chain_order):
        a = ref_ca.get(ref_cid, [])
        b = pred_ca.get(pred_cid, [])
        if not a or not b:
            return None
        if require_same_len and len(a) != len(b):
            return None
        n = min(len(a), len(b))
        fixed_atoms.extend(a[:n])
        moving_atoms.extend(b[:n])
    if not fixed_atoms or len(fixed_atoms) != len(moving_atoms):
        return None
    return fixed_atoms, moving_atoms


def complex_ca_rmsd(
    ref_path: str,
    pred_path: str,
    require_same_len: bool = True,
    chain_mapping: str = "auto",
    permute_max_chains: int = 6,
    max_permutations: int = 5000,
) -> Tuple[Optional[float], Optional[str], str]:
    ref = load_model(ref_path)
    pred = load_model(pred_path)

    ref_ca = _chain_ca_atoms(ref)
    pred_ca = _chain_ca_atoms(pred)

    ref_chain_ids = chain_ids_in_order(ref)
    pred_chain_ids = chain_ids_in_order(pred)
    if not ref_chain_ids or not pred_chain_ids:
        return None, None, chain_mapping
    if len(ref_chain_ids) != len(pred_chain_ids):
        return None, None, "n_chains_mismatch"

    mode = chain_mapping if chain_mapping in {"auto", "id", "permute"} else "auto"

    if mode in {"auto", "permute"}:
        n = len(ref_chain_ids)
        if n <= permute_max_chains and math.factorial(n) <= max_permutations:
            best = None
            for perm in itertools.permutations(pred_chain_ids):
                atoms = _assemble_ca_atoms(ref_ca, pred_ca, ref_chain_ids, list(perm), require_same_len)
                if atoms is None:
                    continue
                fixed_atoms, moving_atoms = atoms
                sup = Superimposer()
                sup.set_atoms(fixed_atoms, moving_atoms)
                rmsd = float(sup.rms)
                if best is None or rmsd < best[0]:
                    best = (rmsd, perm)
            if best is not None:
                rmsd, perm = best
                mapping = ",".join(f"{r}<-{p}" for r, p in zip(ref_chain_ids, perm))
                return rmsd, mapping, "permute"
            if mode == "permute":
                return None, None, "permute_failed"
        elif mode == "permute":
            return None, None, "permute_too_many"

    if mode == "id" or (mode in {"auto", "permute"} and set(ref_chain_ids) == set(pred_chain_ids)):
        if set(ref_chain_ids) != set(pred_chain_ids):
            return None, None, "id_mismatch"
        atoms = _assemble_ca_atoms(ref_ca, pred_ca, ref_chain_ids, ref_chain_ids, require_same_len)
        if atoms is not None:
            fixed_atoms, moving_atoms = atoms
            sup = Superimposer()
            sup.set_atoms(fixed_atoms, moving_atoms)
            mapping = ",".join(f"{c}<-{c}" for c in ref_chain_ids)
            return float(sup.rms), mapping, "id"
        if mode == "id":
            return None, None, "id_failed"

    atoms = _assemble_ca_atoms(ref_ca, pred_ca, ref_chain_ids, pred_chain_ids, require_same_len)
    if atoms is None:
        return None, None, "order_failed"
    fixed_atoms, moving_atoms = atoms
    sup = Superimposer()
    sup.set_atoms(fixed_atoms, moving_atoms)
    mapping = ",".join(f"{r}<-{p}" for r, p in zip(ref_chain_ids, pred_chain_ids))
    return float(sup.rms), mapping, "order"


def _pick_best(paths: List[str]) -> Optional[str]:
    if not paths:
        return None
    non_seed = [p for p in paths if "seed-" not in p]
    cand = non_seed if non_seed else paths
    cand = sorted(cand, key=lambda p: (p.count(os.sep), len(p)))
    return cand[0]


def _find_af3_model(results_dir: str) -> Optional[str]:
    return _pick_best(glob.glob(os.path.join(results_dir, "**", "*_model.cif"), recursive=True))


def _find_af3_conf(results_dir: str) -> Optional[str]:
    paths = glob.glob(os.path.join(results_dir, "**", "*_confidences.json"), recursive=True)
    paths2 = [p for p in paths if not os.path.basename(p).endswith("_summary_confidences.json")]
    return _pick_best(paths2 or paths)


def main() -> int:
    ap = argparse.ArgumentParser(description="Compute chain-permutation-invariant C3 CA RMSD vs reference backbones.")
    ap.add_argument("--target-complex-dir", required=True)
    ap.add_argument("--af3-complex-out", required=True)
    ap.add_argument("--af3-monomer-out", required=True)
    ap.add_argument("--monomer-plddt-min", type=float, default=80.0)
    ap.add_argument("--complex-plddt-min", type=float, default=85.0)
    ap.add_argument("--complex-rmsd-max", type=float, default=2.0)
    ap.add_argument("--ipae-max", type=float, default=10.0)
    ap.add_argument("--skip-monomer", action="store_true")
    ap.add_argument("--skip-ipae", action="store_true")
    ap.add_argument("--require-same-length", action="store_true")
    ap.add_argument("--chain-mapping", choices=["auto", "id", "permute"], default="auto")
    ap.add_argument("--permute-max-chains", type=int, default=6)
    ap.add_argument("--max-permutations", type=int, default=5000)
    ap.add_argument("--out", required=True)
    ap.add_argument("--out-prefix", required=True)
    args = ap.parse_args()

    complex_dirs = sorted(glob.glob(os.path.join(args.af3_complex_out, "*_results")))
    rows: List[Dict[str, object]] = []
    keep_ids: List[str] = []
    drop_ids: List[str] = []

    for res_dir in complex_dirs:
        seq_id = os.path.basename(res_dir)
        if seq_id.endswith("_results"):
            seq_id = seq_id[: -len("_results")]
        seq_base = seq_id[: -len("_homomer3")] if seq_id.endswith("_homomer3") else seq_id

        match = re.match(r"^(.*)_\d{4}$", seq_base)
        backbone_id = match.group(1) if match else None
        target_path = os.path.join(args.target_complex_dir, f"{backbone_id}.pdb") if backbone_id else None

        reasons: List[str] = []
        if not backbone_id:
            reasons.append("backbone_id_parse_failed")
        if target_path is None or not os.path.exists(target_path):
            reasons.append("target_complex_missing")

        pred_complex_model = _find_af3_model(res_dir) if os.path.isdir(res_dir) else None
        pred_complex_conf = _find_af3_conf(res_dir) if os.path.isdir(res_dir) else None

        if pred_complex_model is None:
            reasons.append("af3_complex_model_missing")
        if not args.skip_ipae and pred_complex_conf is None:
            reasons.append("af3_complex_conf_missing")

        monomer_results = os.path.join(args.af3_monomer_out, f"{seq_base}_monomer_results")
        pred_monomer_model = None
        pred_monomer_conf = None
        if not args.skip_monomer:
            if os.path.isdir(monomer_results):
                pred_monomer_model = _find_af3_model(monomer_results)
                pred_monomer_conf = _find_af3_conf(monomer_results)
            else:
                reasons.append("af3_monomer_results_missing")

        mon_plddt = None
        if not args.skip_monomer:
            if pred_monomer_model is None:
                reasons.append("af3_monomer_model_missing")
            else:
                try:
                    mon_plddt = mean_bfactor(load_model(pred_monomer_model), ca_only=True)
                except Exception:
                    mon_plddt = None
                if mon_plddt is None:
                    reasons.append("monomer_plddt_missing")
                elif mon_plddt < args.monomer_plddt_min:
                    reasons.append(f"monomer_plddt<{args.monomer_plddt_min}")

        complex_plddt = None
        if pred_complex_model is not None:
            try:
                complex_plddt = mean_bfactor(load_model(pred_complex_model), ca_only=True)
            except Exception:
                complex_plddt = None
            if complex_plddt is None:
                reasons.append("complex_plddt_missing")
            elif complex_plddt < args.complex_plddt_min:
                reasons.append(f"complex_plddt<{args.complex_plddt_min}")

        rmsd = None
        chain_map = None
        chain_map_mode = args.chain_mapping
        if pred_complex_model is not None and target_path and os.path.exists(target_path):
            rmsd, chain_map, chain_map_mode = complex_ca_rmsd(
                target_path,
                pred_complex_model,
                require_same_len=args.require_same_length,
                chain_mapping=args.chain_mapping,
                permute_max_chains=args.permute_max_chains,
                max_permutations=args.max_permutations,
            )
        if rmsd is None:
            reasons.append("complex_rmsd_missing")
        elif rmsd >= args.complex_rmsd_max:
            reasons.append(f"complex_rmsd>={args.complex_rmsd_max}")

        ipae = None
        if not args.skip_ipae:
            if pred_complex_conf is not None:
                try:
                    conf = read_af3_confidences_json(pred_complex_conf)
                    ipae = compute_ipae_mean_from_token_chains(conf["pae"], conf["token_chain_ids"])
                except Exception:
                    ipae = None
                    reasons.append("af3_conf_parse_failed")
            if ipae is None:
                reasons.append("ipae_missing")
            elif ipae >= args.ipae_max:
                reasons.append(f"ipae>={args.ipae_max}")

        passed = not reasons
        (keep_ids if passed else drop_ids).append(seq_base)
        rows.append(
            {
                "id": seq_base,
                "backbone_id": backbone_id,
                "target_complex_path": target_path,
                "af3_complex_results_dir": res_dir,
                "af3_monomer_results_dir": monomer_results,
                "pred_complex_model": pred_complex_model,
                "pred_complex_conf": pred_complex_conf,
                "pred_monomer_model": pred_monomer_model,
                "pred_monomer_conf": pred_monomer_conf,
                "monomer_plddt": None if mon_plddt is None else round(float(mon_plddt), 3),
                "complex_plddt": None if complex_plddt is None else round(float(complex_plddt), 3),
                "complex_rmsd": None if rmsd is None else round(float(rmsd), 3),
                "complex_chain_mapping_mode": chain_map_mode,
                "complex_chain_mapping": chain_map,
                "ipae_mean": None if ipae is None else round(float(ipae), 3),
                "pass_level2": passed,
                "reasons": ",".join(reasons),
            }
        )

    fieldnames = [
        "id",
        "backbone_id",
        "target_complex_path",
        "af3_complex_results_dir",
        "af3_monomer_results_dir",
        "pred_complex_model",
        "pred_complex_conf",
        "pred_monomer_model",
        "pred_monomer_conf",
        "monomer_plddt",
        "complex_plddt",
        "complex_rmsd",
        "complex_chain_mapping_mode",
        "complex_chain_mapping",
        "ipae_mean",
        "pass_level2",
        "reasons",
    ]
    write_tsv(args.out, rows, fieldnames)

    keep_path = Path(f"{args.out_prefix}.keep_ids.txt")
    drop_path = Path(f"{args.out_prefix}.drop_ids.txt")
    keep_path.parent.mkdir(parents=True, exist_ok=True)
    drop_path.parent.mkdir(parents=True, exist_ok=True)
    keep_path.write_text("\n".join(keep_ids) + ("\n" if keep_ids else ""), encoding="utf-8")
    drop_path.write_text("\n".join(drop_ids) + ("\n" if drop_ids else ""), encoding="utf-8")
    print(f"Wrote {args.out} ({len(rows)} designs). Kept {len(keep_ids)}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
