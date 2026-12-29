#!/usr/bin/env python3
"""Shared structural utilities for AlphaFold 3 C3 multi-state screening and assembly analysis."""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from Bio.PDB import MMCIFParser, NeighborSearch, PDBParser, PPBuilder
from Bio.PDB.SASA import ShrakeRupley


AA3_TO_1: Dict[str, str] = {
    "ALA": "A",
    "ARG": "R",
    "ASN": "N",
    "ASP": "D",
    "CYS": "C",
    "GLN": "Q",
    "GLU": "E",
    "GLY": "G",
    "HIS": "H",
    "ILE": "I",
    "LEU": "L",
    "LYS": "K",
    "MET": "M",
    "PHE": "F",
    "PRO": "P",
    "SER": "S",
    "THR": "T",
    "TRP": "W",
    "TYR": "Y",
    "VAL": "V",
    "MSE": "M",
    "SEC": "U",
    "PYL": "O",
    "ASX": "B",
    "GLX": "Z",
    "XLE": "J",
    "UNK": "X",
    "HSD": "H",
    "HSE": "H",
    "HSP": "H",
    "HID": "H",
    "HIE": "H",
    "HIP": "H",
    "CYX": "C",
    "CYM": "C",
    "CYN": "C",
    "ASH": "D",
    "GLH": "E",
    "LYN": "K",
}


def load_model(path: str):
    """Load a PDB or mmCIF structure file and return model 0."""
    if not os.path.exists(path):
        raise FileNotFoundError(path)

    lower = path.lower()
    if lower.endswith(".cif") or lower.endswith(".mmcif"):
        parser = MMCIFParser(QUIET=True)
    else:
        parser = PDBParser(QUIET=True)

    structure = parser.get_structure(os.path.basename(path), path)
    return structure[0]


def chain_ids_in_order(model) -> List[str]:
    return [c.id for c in model.get_chains()]


def iter_protein_atoms(model, ca_only: bool = False):
    """Yield heavy protein atoms from standard residues."""
    for atom in model.get_atoms():
        if atom.element == "H" or atom.get_name().startswith("H"):
            continue
        res = atom.get_parent()
        if res.id[0] != " ":
            continue
        if ca_only and atom.get_name() != "CA":
            continue
        yield atom


def sequences_from_atoms(model) -> Dict[str, str]:
    """Derive per-chain sequences from ATOM records."""
    ppb = PPBuilder()
    out: Dict[str, str] = {}
    for chain in model.get_chains():
        seq = "".join(str(pp.get_sequence()) for pp in ppb.build_peptides(chain))
        if not seq:
            seq_chars: List[str] = []
            for res in chain.get_residues():
                if res.id[0] != " ":
                    continue
                seq_chars.append(AA3_TO_1.get(res.get_resname().strip(), "X"))
            seq = "".join(seq_chars)
        out[chain.id] = seq
    return out


def is_homomeric(seqs: Dict[str, str]) -> bool:
    """Return True if all chains share an identical primary sequence."""
    uniq = {s for s in seqs.values() if s}
    return len(uniq) == 1 and len(seqs) >= 2


def _sasa_sum(entity) -> float:
    sr = ShrakeRupley()
    sr.compute(entity, level="A")
    return sum(getattr(a, "sasa", 0.0) for a in entity.get_atoms())


@dataclass(frozen=True)
class BsaResult:
    complex_sasa: float
    chain_sasa_in_complex: Dict[str, float]
    chain_sasa_alone: Dict[str, float]
    chain_buried_sasa: Dict[str, float]
    bsa_total: float
    bsa_per_chain_mean: float


def compute_bsa(model) -> BsaResult:
    """Compute buried surface area (BSA) via Shrake-Rupley SASA."""
    sr = ShrakeRupley()
    sr.compute(model, level="A")

    chain_sasa_in_complex: Dict[str, float] = {}
    for chain in model.get_chains():
        chain_sasa_in_complex[chain.id] = sum(getattr(a, "sasa", 0.0) for a in chain.get_atoms())
    complex_sasa = sum(chain_sasa_in_complex.values())

    chain_sasa_alone: Dict[str, float] = {}
    chain_buried: Dict[str, float] = {}
    for chain in model.get_chains():
        chain_sasa_alone[chain.id] = _sasa_sum(chain)
        chain_buried[chain.id] = chain_sasa_alone[chain.id] - chain_sasa_in_complex.get(chain.id, 0.0)

    bsa_total = sum(chain_buried.values())
    n = max(1, len(chain_buried))
    return BsaResult(
        complex_sasa=complex_sasa,
        chain_sasa_in_complex=chain_sasa_in_complex,
        chain_sasa_alone=chain_sasa_alone,
        chain_buried_sasa=chain_buried,
        bsa_total=bsa_total,
        bsa_per_chain_mean=bsa_total / n,
    )


@dataclass(frozen=True)
class ContactResult:
    atom_contacts: int
    residue_contacts: int


def compute_interchain_contacts(model, cutoff: float = 5.0) -> ContactResult:
    """Count unique inter-chain heavy atom and residue contacts within cutoff Angstrom."""
    atoms = list(iter_protein_atoms(model, ca_only=False))
    if not atoms:
        return ContactResult(atom_contacts=0, residue_contacts=0)

    ns = NeighborSearch(atoms)
    atom_pairs = set()
    res_pairs = set()

    for atom in atoms:
        for other in ns.search(atom.coord, cutoff, level="A"):
            if other is atom:
                continue
            c1 = atom.get_parent().get_parent().id
            c2 = other.get_parent().get_parent().id
            if c1 == c2:
                continue

            a1 = id(atom)
            a2 = id(other)
            atom_pairs.add((a1, a2) if a1 < a2 else (a2, a1))

            r1 = atom.get_parent()
            r2 = other.get_parent()
            key = (c1, r1.id, c2, r2.id) if (c1, r1.id) <= (c2, r2.id) else (c2, r2.id, c1, r1.id)
            res_pairs.add(key)

    return ContactResult(atom_contacts=len(atom_pairs), residue_contacts=len(res_pairs))


def interface_residue_ids(model, cutoff: float = 8.0) -> Dict[str, set]:
    """Return {chain_id: set(residue.id)} for residues within cutoff Angstrom of another chain."""
    atoms = list(iter_protein_atoms(model, ca_only=False))
    if not atoms:
        return {}
    ns = NeighborSearch(atoms)

    iface: Dict[str, set] = {}
    for atom in atoms:
        c1 = atom.get_parent().get_parent().id
        r1 = atom.get_parent().id
        for other in ns.search(atom.coord, cutoff, level="A"):
            if other is atom:
                continue
            c2 = other.get_parent().get_parent().id
            if c1 == c2:
                continue
            iface.setdefault(c1, set()).add(r1)
            break
    return iface


def mean_bfactor(
    model,
    ca_only: bool = True,
    residue_filter: Optional[Dict[str, set]] = None,
) -> Optional[float]:
    """Compute mean B-factor (pLDDT in AF3/AF2 structures) over selected atoms."""
    vals: List[float] = []
    for atom in iter_protein_atoms(model, ca_only=ca_only):
        chain_id = atom.get_parent().get_parent().id
        if residue_filter is not None:
            keep_ids = residue_filter.get(chain_id)
            if not keep_ids or atom.get_parent().id not in keep_ids:
                continue
        vals.append(float(atom.get_bfactor()))
    if not vals:
        return None
    return sum(vals) / len(vals)


def read_af3_confidences_json(path: str) -> Dict[str, object]:
    """Load an AlphaFold 3 '*_confidences.json' file."""
    with open(path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict) or "pae" not in data or "token_chain_ids" not in data:
        raise ValueError(f"Unrecognized AF3 confidences JSON format: {path}")
    data["pae"] = [[float(x) for x in row] for row in data["pae"]]
    return data


def compute_ipae_mean_from_token_chains(
    pae: Sequence[Sequence[float]],
    token_chain_ids: Sequence[str],
) -> Optional[float]:
    """Mean inter-chain PAE (ipAE) over all cross-chain token pairs."""
    n = len(token_chain_ids)
    if n == 0:
        return None
    if len(pae) != n or any(len(row) != n for row in pae):
        raise ValueError(
            f"PAE matrix shape {len(pae)}x{len(pae[0]) if pae else 0} does not match token count {n}"
        )

    total = 0.0
    count = 0
    for i in range(n):
        ci = token_chain_ids[i]
        row = pae[i]
        for j in range(n):
            if ci == token_chain_ids[j]:
                continue
            total += float(row[j])
            count += 1
    if count == 0:
        return None
    return total / count


def compute_ipae_mean(pae: Sequence[Sequence[float]], chain_lengths: Sequence[int]) -> Optional[float]:
    """Mean inter-chain PAE given contiguous chain lengths."""
    n = sum(chain_lengths)
    if n == 0:
        return None
    if len(pae) != n or any(len(row) != n for row in pae):
        raise ValueError(
            f"PAE matrix shape {len(pae)}x{len(pae[0]) if pae else 0} does not match total length {n}"
        )

    chain_of: List[int] = []
    for chain_idx, length in enumerate(chain_lengths):
        chain_of.extend([chain_idx] * length)

    total = 0.0
    count = 0
    for i in range(n):
        ci = chain_of[i]
        row = pae[i]
        for j in range(n):
            if ci == chain_of[j]:
                continue
            total += float(row[j])
            count += 1
    if count == 0:
        return None
    return total / count


def sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def write_tsv(path: str, rows: List[Dict[str, object]], fieldnames: List[str]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\t".join(fieldnames) + "\n")
        for row in rows:
            handle.write("\t".join("" if row.get(k) is None else str(row.get(k)) for k in fieldnames) + "\n")
