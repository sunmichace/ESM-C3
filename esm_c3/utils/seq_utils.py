"""Sequence utilities: FASTA parsing, standard 20-AA checks, monomerization, composition."""

from __future__ import annotations

from pathlib import Path

import numpy as np

AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
AA20 = set(AMINO_ACIDS)
AA_TO_IDX = {aa: i for i, aa in enumerate(AMINO_ACIDS)}


def is_standard_aa20(seq: str) -> bool:
    """Return True if seq is non-empty and contains only the 20 standard amino acids."""
    cleaned = seq.strip().upper()
    return bool(cleaned) and set(cleaned).issubset(AA20)


def monomerize_sequence(seq: str) -> str:
    """Extract the monomer sequence from a possibly multi-chain ('A/B/C') FASTA string."""
    parts = [part.strip().upper() for part in seq.split("/") if part.strip()]
    return parts[0] if parts else seq.strip().upper()


def wrap_sequence(seq: str, width: int = 80) -> str:
    """Wrap a sequence string to fixed line width for FASTA output."""
    return "\n".join(seq[i : i + width] for i in range(0, len(seq), width))


def parse_fasta_records(path: Path | str) -> list[tuple[str, str, str]]:
    """Parse FASTA file into list of (record_id, full_header, sequence)."""
    records: list[tuple[str, str, str]] = []
    cur_header: str | None = None
    seq_parts: list[str] = []
    with Path(path).open("r", encoding="utf-8", errors="ignore") as handle:
        for raw in handle:
            line = raw.strip()
            if not line:
                continue
            if line.startswith(">"):
                if cur_header is not None:
                    rid = cur_header.split()[0] if cur_header else f"record_{len(records) + 1}"
                    records.append((rid, cur_header, "".join(seq_parts).upper()))
                cur_header = line[1:].strip()
                seq_parts = []
            else:
                seq_parts.append(line)
    if cur_header is not None:
        rid = cur_header.split()[0] if cur_header else f"record_{len(records) + 1}"
        records.append((rid, cur_header, "".join(seq_parts).upper()))
    return records


def parse_fasta_dict(path: Path | str) -> dict[str, str]:
    """Parse FASTA file into {record_id: uppercase_sequence}."""
    return {rid: seq for rid, _header, seq in parse_fasta_records(path)}


def chunk_sequence(seq: str, chunk_size: int = 1022, overlap: int = 256) -> list[str]:
    """Split long sequence into overlapping chunks."""
    if len(seq) <= chunk_size:
        return [seq]
    step = chunk_size - overlap
    chunks = [seq[start : start + chunk_size] for start in range(0, len(seq) - chunk_size + 1, step)]
    remaining = len(seq) % step
    if 0 < remaining < chunk_size and len(seq) - chunk_size > 0:
        chunks.append(seq[-chunk_size:])
    return chunks


def aa_composition(seq: str) -> np.ndarray:
    """20-dim amino acid composition frequency vector."""
    comp = np.zeros(20, dtype=np.float32)
    for aa in seq.upper():
        if aa in AA_TO_IDX:
            comp[AA_TO_IDX[aa]] += 1.0
    total = comp.sum()
    if total > 0:
        comp /= total
    return comp


def dipeptide_frequency(seq: str) -> np.ndarray:
    """400-dim dipeptide frequency vector."""
    freq = np.zeros(400, dtype=np.float32)
    seq = seq.upper()
    for i in range(len(seq) - 1):
        a1 = seq[i]
        a2 = seq[i + 1]
        if a1 in AA_TO_IDX and a2 in AA_TO_IDX:
            freq[AA_TO_IDX[a1] * 20 + AA_TO_IDX[a2]] += 1.0
    total = freq.sum()
    if total > 0:
        freq /= total
    return freq
