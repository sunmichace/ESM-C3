#!/usr/bin/env python3
"""Level 4 filter for C3 homotrimer geometry and interface assembly quality."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from itertools import combinations
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from esm_c3.structure.struct_utils import (
    chain_ids_in_order,
    compute_bsa,
    compute_interchain_contacts,
    compute_ipae_mean_from_token_chains,
    interface_residue_ids,
    is_homomeric,
    load_model,
    mean_bfactor,
    read_af3_confidences_json,
    sequences_from_atoms,
    write_tsv,
)


def mean_or_none(values: Iterable[float]) -> Optional[float]:
    xs = [float(v) for v in values]
    return statistics.fmean(xs) if xs else None


def cv_or_none(values: Iterable[float]) -> Optional[float]:
    xs = [float(v) for v in values]
    if not xs:
        return None
    mu = statistics.fmean(xs)
    if abs(mu) < 1e-8:
        return None
    return statistics.pstdev(xs) / mu


def dist(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> float:
    return math.sqrt(sum((a[i] - b[i]) ** 2 for i in range(3)))


def chain_ca_centroids(model) -> Dict[str, Tuple[float, float, float]]:
    out: Dict[str, Tuple[float, float, float]] = {}
    for chain in model.get_chains():
        coords: List[Tuple[float, float, float]] = []
        for residue in chain.get_residues():
            if residue.id[0] != " " or "CA" not in residue:
                continue
            atom = residue["CA"]
            coords.append((float(atom.coord[0]), float(atom.coord[1]), float(atom.coord[2])))
        if coords:
            out[chain.id] = tuple(sum(v[i] for v in coords) / len(coords) for i in range(3))
    return out


def extract_design_id(path: Path) -> str:
    stem = path.stem
    if stem.endswith("_homomer3_model"):
        return stem[: -len("_homomer3_model")]
    if stem.endswith("_model"):
        return stem[: -len("_model")]
    return stem


def sibling_conf(path: Path) -> Optional[Path]:
    candidate = path.with_name(path.name.replace("_model.cif", "_confidences.json"))
    if candidate.exists():
        return candidate
    hits = [
        hit
        for hit in sorted(path.parent.glob("*_confidences.json"))
        if not hit.name.endswith("_summary_confidences.json")
    ]
    return hits[0] if hits else None


def read_keep_ids(path: Optional[str]) -> Optional[set[str]]:
    if not path:
        return None
    keep_path = Path(path)
    if not keep_path.exists():
        return None
    return {line.strip() for line in keep_path.read_text(encoding="utf-8").splitlines() if line.strip()}


def apply_config_defaults(args: argparse.Namespace) -> argparse.Namespace:
    if not args.config:
        return args
    cfg_raw = json.loads(Path(args.config).read_text(encoding="utf-8"))
    thr = cfg_raw.get("thresholds", cfg_raw)
    if args.ipae_max is None and "assembly_ipae_max" in thr:
        args.ipae_max = float(thr["assembly_ipae_max"])
    if args.bsa_per_chain_min is None and "bsa_per_chain_min" in thr:
        args.bsa_per_chain_min = float(thr["bsa_per_chain_min"])
    if args.interface_plddt_min is None and "interface_plddt_min" in thr:
        args.interface_plddt_min = float(thr["interface_plddt_min"])
    if args.contact_min is None and "contacts_atom_min" in thr:
        args.contact_min = int(thr["contacts_atom_min"])
    if not args.ignore_cv_filters and thr.get("ignore_cv_filters"):
        args.ignore_cv_filters = True
    return args


def main() -> int:
    ap = argparse.ArgumentParser(description="Level 4 C3 geometry and interface assembly quality filter.")
    ap.add_argument("--config", type=Path, default=None, help="Optional calibrated_hard_gate_v1.json config.")
    ap.add_argument("--pdb-dir", required=True, help="Directory containing flattened C3 model CIF/PDB files.")
    ap.add_argument("--glob", dest="glob_pat", default="*.cif")
    ap.add_argument("--keep-ids", default=None, help="Optional keep_ids.txt to subset models before filtering.")
    ap.add_argument("--out", required=True, help="Output TSV path.")
    ap.add_argument("--out-prefix", required=True, help="Output prefix for keep/drop ID lists.")

    ap.add_argument("--ipae-max", type=float, default=None)
    ap.add_argument("--bsa-per-chain-min", type=float, default=None)
    ap.add_argument("--interface-plddt-min", type=float, default=None)
    ap.add_argument("--contact-min", type=int, default=None)
    ap.add_argument("--pair-distance-cv-max", type=float, default=0.12)
    ap.add_argument("--chain-radius-cv-max", type=float, default=0.10)
    ap.add_argument("--bsa-chain-cv-max", type=float, default=0.25)
    ap.add_argument(
        "--ignore-cv-filters",
        action="store_true",
        help="Report CV symmetry metrics as diagnostics only without failing pass_c3_geometry.",
    )
    args = apply_config_defaults(ap.parse_args())

    ipae_max = 24.0 if args.ipae_max is None else args.ipae_max
    bsa_per_chain_min = 500.0 if args.bsa_per_chain_min is None else args.bsa_per_chain_min
    interface_plddt_min = 79.4442 if args.interface_plddt_min is None else args.interface_plddt_min
    contact_min = 100 if args.contact_min is None else args.contact_min

    keep_ids = read_keep_ids(args.keep_ids)
    structure_paths = sorted(Path(args.pdb_dir).glob(args.glob_pat))

    rows: List[Dict[str, object]] = []
    keep_out: List[str] = []
    drop_out: List[str] = []

    for structure_path in structure_paths:
        design_id = extract_design_id(structure_path)
        if keep_ids is not None and design_id not in keep_ids:
            continue

        reasons_geometry: List[str] = []
        reasons_assembly: List[str] = []

        model = load_model(str(structure_path))
        chain_ids = chain_ids_in_order(model)
        n_chains = len(chain_ids)
        seqs = sequences_from_atoms(model)
        homomeric_by_atoms = is_homomeric(seqs) if n_chains >= 2 else False

        if n_chains != 3:
            reasons_geometry.append("n_chains!=3")
        if not homomeric_by_atoms:
            reasons_geometry.append("not_homomeric_by_atoms")

        bsa = compute_bsa(model)
        contacts = compute_interchain_contacts(model, cutoff=5.0)
        iface_ids = interface_residue_ids(model, cutoff=8.0)
        interface_plddt = mean_bfactor(model, ca_only=True, residue_filter=iface_ids)

        conf_path = sibling_conf(structure_path)
        ipae_mean = None
        if conf_path is not None:
            try:
                conf = read_af3_confidences_json(str(conf_path))
                ipae_mean = compute_ipae_mean_from_token_chains(conf["pae"], conf["token_chain_ids"])
            except Exception:
                ipae_mean = None

        centroids = chain_ca_centroids(model)
        radius_mean = None
        radius_cv = None
        pair_mean = None
        pair_cv = None
        if len(centroids) == 3:
            center = tuple(sum(v[i] for v in centroids.values()) / 3.0 for i in range(3))
            radii = [dist(point, center) for point in centroids.values()]
            pairs = [dist(centroids[a], centroids[b]) for a, b in combinations(sorted(centroids), 2)]
            radius_mean = mean_or_none(radii)
            radius_cv = cv_or_none(radii)
            pair_mean = mean_or_none(pairs)
            pair_cv = cv_or_none(pairs)

            if not args.ignore_cv_filters:
                if radius_cv is None:
                    reasons_geometry.append("chain_radius_cv_missing")
                elif radius_cv > args.chain_radius_cv_max:
                    reasons_geometry.append(f"chain_radius_cv>{args.chain_radius_cv_max}")
                if pair_cv is None:
                    reasons_geometry.append("pair_distance_cv_missing")
                elif pair_cv > args.pair_distance_cv_max:
                    reasons_geometry.append(f"pair_distance_cv>{args.pair_distance_cv_max}")
        elif not args.ignore_cv_filters:
            reasons_geometry.append("centroid_geometry_missing")

        bsa_chain_values = [float(value) for value in bsa.chain_buried_sasa.values()]
        bsa_chain_cv = cv_or_none(bsa_chain_values)
        if not args.ignore_cv_filters:
            if bsa_chain_cv is None:
                reasons_geometry.append("bsa_chain_cv_missing")
            elif bsa_chain_cv > args.bsa_chain_cv_max:
                reasons_geometry.append(f"bsa_chain_cv>{args.bsa_chain_cv_max}")

        if bsa.bsa_per_chain_mean < bsa_per_chain_min:
            reasons_assembly.append(f"bsa_per_chain<{bsa_per_chain_min}")
        if contacts.atom_contacts < contact_min:
            reasons_assembly.append(f"contacts<{contact_min}")
        if ipae_mean is None:
            reasons_assembly.append("ipae_missing")
        elif ipae_mean > ipae_max:
            reasons_assembly.append(f"ipae>{ipae_max}")
        if interface_plddt is None:
            reasons_assembly.append("interface_plddt_missing")
        elif interface_plddt < interface_plddt_min:
            reasons_assembly.append(f"interface_plddt<{interface_plddt_min}")

        pass_c3_geometry = not reasons_geometry
        pass_c3_assembly = not reasons_assembly
        pass_level4_c3 = pass_c3_geometry and pass_c3_assembly

        if pass_level4_c3:
            classification = "c3_high_confidence"
        elif not pass_c3_geometry:
            classification = "geometry_not_c3_like"
        elif not pass_c3_assembly:
            classification = "c3_geometry_ok_but_interface_weak"
        else:
            classification = "unknown"

        rows.append(
            {
                "id": design_id,
                "path": str(structure_path),
                "n_chains": n_chains,
                "chain_ids": ",".join(chain_ids),
                "homomeric_by_atoms": int(homomeric_by_atoms),
                "bsa_total": round(float(bsa.bsa_total), 3),
                "bsa_per_chain_mean": round(float(bsa.bsa_per_chain_mean), 3),
                "bsa_chain_cv": None if bsa_chain_cv is None else round(float(bsa_chain_cv), 4),
                "contacts_atom": contacts.atom_contacts,
                "contacts_residue": contacts.residue_contacts,
                "ipae_mean": None if ipae_mean is None else round(float(ipae_mean), 3),
                "interface_plddt_mean": None if interface_plddt is None else round(float(interface_plddt), 3),
                "chain_radius_mean_A": None if radius_mean is None else round(float(radius_mean), 3),
                "chain_radius_cv": None if radius_cv is None else round(float(radius_cv), 4),
                "pair_distance_mean_A": None if pair_mean is None else round(float(pair_mean), 3),
                "pair_distance_cv": None if pair_cv is None else round(float(pair_cv), 4),
                "pass_c3_geometry": int(pass_c3_geometry),
                "pass_c3_assembly": int(pass_c3_assembly),
                "pass_level4_c3": int(pass_level4_c3),
                "classification": classification,
                "reasons": ",".join(reasons_geometry + reasons_assembly),
            }
        )
        (keep_out if pass_level4_c3 else drop_out).append(design_id)

    fieldnames = [
        "id",
        "path",
        "n_chains",
        "chain_ids",
        "homomeric_by_atoms",
        "bsa_total",
        "bsa_per_chain_mean",
        "bsa_chain_cv",
        "contacts_atom",
        "contacts_residue",
        "ipae_mean",
        "interface_plddt_mean",
        "chain_radius_mean_A",
        "chain_radius_cv",
        "pair_distance_mean_A",
        "pair_distance_cv",
        "pass_c3_geometry",
        "pass_c3_assembly",
        "pass_level4_c3",
        "classification",
        "reasons",
    ]
    write_tsv(args.out, rows, fieldnames)

    keep_path = Path(f"{args.out_prefix}.keep_ids.txt")
    drop_path = Path(f"{args.out_prefix}.drop_ids.txt")
    keep_path.parent.mkdir(parents=True, exist_ok=True)
    drop_path.parent.mkdir(parents=True, exist_ok=True)
    keep_path.write_text("\n".join(keep_out) + ("\n" if keep_out else ""), encoding="utf-8")
    drop_path.write_text("\n".join(drop_out) + ("\n" if drop_out else ""), encoding="utf-8")

    print(f"Wrote {args.out} with {len(rows)} rows")
    print(f"Level4 keep: {len(keep_out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
