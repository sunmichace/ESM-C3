#!/usr/bin/env python3
"""Build C2/C3/C4 AF3 JSON inputs by reusing precomputed C1 *_data.json MSAs and templates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable


def suffix_for_copy_count(copy_count: int) -> str:
    return "monomer" if copy_count == 1 else f"homomer{copy_count}"


def chain_ids(copy_count: int) -> list[str]:
    if copy_count < 1 or copy_count > 26:
        raise ValueError("copy_count must be between 1 and 26")
    return [chr(ord("A") + idx) for idx in range(copy_count)]


def strip_monomer_suffix(name: str) -> str:
    return name[: -len("_monomer")] if name.endswith("_monomer") else name


def iter_c1_data_json(c1_out: Path) -> Iterable[Path]:
    return sorted(c1_out.glob("*_monomer_results/*_monomer/*_monomer_data.json"))


def read_design_id(data_json: Path) -> str:
    suffix = "_monomer_data.json"
    if data_json.name.endswith(suffix):
        return data_json.name[: -len(suffix)]
    return strip_monomer_suffix(data_json.stem)


def make_state_payload(c1_payload: dict, design_id: str, copy_count: int, model_seed: int | None) -> dict:
    sequences = c1_payload.get("sequences") or []
    if len(sequences) != 1 or "protein" not in sequences[0]:
        raise ValueError("Expected C1 data JSON with exactly one protein sequence entry")

    protein = dict(sequences[0]["protein"])
    protein["id"] = chain_ids(copy_count)[0] if copy_count == 1 else chain_ids(copy_count)

    state_suffix = suffix_for_copy_count(copy_count)
    payload = {
        "name": f"{design_id}_{state_suffix}",
        "sequences": [{"protein": protein}],
        "modelSeeds": [model_seed] if model_seed is not None else c1_payload.get("modelSeeds", [1]),
        "dialect": "alphafold3",
        "version": 3,
    }
    for key in ("bondedAtomPairs", "userCCD"):
        if key in c1_payload:
            payload[key] = c1_payload[key]
    return payload


def main() -> int:
    ap = argparse.ArgumentParser(description="Reuse C1 AF3 *_data.json outputs to create C2/C3/C4 inputs.")
    ap.add_argument("--c1-out", type=Path, required=True, help="C1 AF3 output dir containing *_monomer_results.")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for generated state JSON files.")
    ap.add_argument("--copy-count", type=int, required=True, help="Target copy count, e.g. 2, 3, or 4.")
    ap.add_argument("--model-seed", type=int, default=1)
    ap.add_argument("--manifest", type=Path, default=None)
    ap.add_argument("--clear-existing", action="store_true", help="Remove existing *.json files from out-dir first.")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.clear_existing:
        for old_json in args.out_dir.glob("*.json"):
            old_json.unlink()

    rows: list[tuple[str, str, str]] = []
    for data_json in iter_c1_data_json(args.c1_out):
        design_id = read_design_id(data_json)
        c1_payload = json.loads(data_json.read_text(encoding="utf-8"))
        payload = make_state_payload(c1_payload, design_id, args.copy_count, args.model_seed)
        out_path = args.out_dir / f"{payload['name']}.json"
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        rows.append((design_id, payload["name"], str(out_path)))

    if args.manifest is not None:
        args.manifest.parent.mkdir(parents=True, exist_ok=True)
        with args.manifest.open("w", encoding="utf-8") as handle:
            handle.write("id\taf3_name\tjson_path\n")
            for row in rows:
                handle.write("\t".join(row) + "\n")

    print(f"Wrote {len(rows)} {suffix_for_copy_count(args.copy_count)} AF3 JSON inputs from C1 data into {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
