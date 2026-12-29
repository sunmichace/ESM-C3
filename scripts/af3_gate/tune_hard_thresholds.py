#!/usr/bin/env python3
"""Calibrate interpretable AlphaFold 3 C3 hard-gate thresholds via constrained coordinate search and 5-fold OOF evaluation."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ParamSpec:
    name: str
    old_value: float
    current_value: float
    direction: str
    column: str
    extra: tuple[float, ...] = ()


PARAMS = [
    ParamSpec("c1_plddt_min", 80.0, 80.0, "min", "c1_plddt", (60, 70, 75, 85, 90, 95)),
    ParamSpec("c3_plddt_min", 85.0, 68.0, "min", "c3_plddt", (50, 60, 65, 70, 75, 80, 90, 95)),
    ParamSpec("c3_ipae_max", 10.0, 24.0, "max", "c3_ipae", (5, 8, 12, 15, 18, 20, 28, 30)),
    ParamSpec("delta_plddt_min", 5.0, -10.0, "min", "c3_minus_best_alt_plddt", (-30, -20, -15, -5, 0, 3, 8, 10, 15, 20)),
    ParamSpec("decoy_plddt_max", 80.0, 96.5, "max", "best_alt_plddt", (60, 70, 75, 85, 90, 95, 100)),
    ParamSpec("decoy_ipae_min", 12.0, 10.0, "min", "best_alt_ipae", (5, 8, 15, 18, 20, 24, 28, 30)),
    ParamSpec("bsa_per_chain_min", 800.0, 500.0, "min", "bsa_per_chain_mean", (0, 300, 700, 1000, 1200, 1500, 2000, 2500)),
    ParamSpec("contacts_atom_min", 100.0, 100.0, "min", "contacts_atom", (0, 50, 200, 300, 500, 800, 1000, 1500, 2000)),
    ParamSpec("interface_plddt_min", 80.0, 69.0, "min", "interface_plddt_mean", (50, 60, 65, 75, 85, 90, 95)),
    ParamSpec("assembly_ipae_max", 9.0, 24.0, "max", "ipae_mean", (5, 8, 10, 12, 15, 18, 20, 28, 30)),
]

# Design-reasonable biophysical constraints used for calibrated_hard_gate_v1.json
CONSTRAINED_DESIGN_PRESET: Dict[str, tuple[float | None, float | None]] = {
    "c1_plddt_min": (80.0, None),
    "bsa_per_chain_min": (500.0, None),
    "contacts_atom_min": (100.0, None),
    "interface_plddt_min": (69.0, None),
    "assembly_ipae_max": (None, 24.0),
}


def read_table(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".tsv":
        return pd.read_csv(path, sep="\t")
    return pd.read_csv(path)


def load_frame(args: argparse.Namespace) -> pd.DataFrame:
    seq = read_table(Path(args.seq_predictions))
    stage = read_table(Path(args.stage_table))
    level4 = read_table(Path(args.level4_table))
    for df in (seq, stage, level4):
        df["id"] = df["id"].astype(str)

    l4_cols = [
        "id",
        "n_chains",
        "homomeric_by_atoms",
        "bsa_per_chain_mean",
        "contacts_atom",
        "ipae_mean",
        "interface_plddt_mean",
        "chain_radius_cv",
        "pair_distance_cv",
        "bsa_chain_cv",
    ]
    present_l4_cols = [c for c in l4_cols if c in level4.columns]
    df = seq.merge(stage, on="id", how="inner").merge(level4[present_l4_cols], on="id", how="left")

    numeric_cols = {spec.column for spec in PARAMS} | {
        "score",
        "label",
        "pred",
        "fold",
        "c3_reference_rmsd",
        "c3_reference_pass",
        "n_chains",
        "homomeric_by_atoms",
        "chain_radius_cv",
        "pair_distance_cv",
        "bsa_chain_cv",
    }
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df["label"] = df["label"].fillna(0).astype(int)
    df["pred"] = df["pred"].fillna(0).astype(int)
    df["fold"] = df["fold"].fillna(0).astype(int)
    return df


def metric_table(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=bool)
    tp = int(((y_true == 1) & y_pred).sum())
    tn = int(((y_true == 0) & ~y_pred).sum())
    fp = int(((y_true == 0) & y_pred).sum())
    fn = int(((y_true == 1) & ~y_pred).sum())
    n = int(len(y_true))
    accuracy = (tp + tn) / n if n else float("nan")
    precision = tp / (tp + fp) if tp + fp else float("nan")
    recall = tp / (tp + fn) if tp + fn else float("nan")
    specificity = tn / (tn + fp) if tn + fp else float("nan")
    balanced = (recall + specificity) / 2 if np.isfinite(recall) and np.isfinite(specificity) else float("nan")
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else float("nan")
    mcc_denom = (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)
    mcc = ((tp * tn - fp * fn) / np.sqrt(mcc_denom)) if mcc_denom else float("nan")
    return {
        "n": n,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "specificity": float(specificity),
        "balanced_accuracy": float(balanced),
        "f1": float(f1),
        "mcc": float(mcc),
    }


def objective_key(metrics: Mapping[str, float], objective: str) -> tuple[float, float, float, float]:
    if objective == "accuracy":
        return (
            float(metrics["accuracy"]),
            float(metrics["balanced_accuracy"]),
            float(metrics["f1"]),
            float(metrics["recall"]),
        )
    return (
        float(metrics["balanced_accuracy"]),
        float(metrics["accuracy"]),
        float(metrics["f1"]),
        float(metrics["recall"]),
    )


def finite_values(df: pd.DataFrame, col: str) -> np.ndarray:
    if col not in df.columns:
        return np.array([], dtype=float)
    values = pd.to_numeric(df[col], errors="coerce").dropna().to_numpy(dtype=float)
    return values[np.isfinite(values)]


def candidates_for(df: pd.DataFrame, spec: ParamSpec) -> List[float]:
    values = finite_values(df, spec.column)
    candidates = {spec.old_value, spec.current_value, *spec.extra}
    if values.size:
        quantiles = [0.01, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 0.99]
        candidates.update(float(v) for v in np.quantile(values, quantiles))
        candidates.update(float(v) for v in np.linspace(values.min(), values.max(), 10))
    return sorted(round(float(v), 6) for v in candidates if np.isfinite(v))


def constraint_bounds(args: argparse.Namespace) -> Dict[str, tuple[float | None, float | None]]:
    bounds: Dict[str, tuple[float | None, float | None]] = {}
    preset = CONSTRAINED_DESIGN_PRESET if args.preset == "constrained_design_reasonable" else {}
    for spec in PARAMS:
        p_low, p_high = preset.get(spec.name, (None, None))
        cli_low = getattr(args, f"{spec.name}_lower", None)
        cli_high = getattr(args, f"{spec.name}_upper", None)
        bounds[spec.name] = (
            cli_low if cli_low is not None else p_low,
            cli_high if cli_high is not None else p_high,
        )
    return bounds


def apply_candidate_bounds(
    candidates: Mapping[str, List[float]],
    bounds: Mapping[str, tuple[float | None, float | None]],
    required_values: Iterable[Mapping[str, float]],
) -> Dict[str, List[float]]:
    required_by_name: Dict[str, set[float]] = {name: set() for name in candidates}
    for mapping in required_values:
        for name, value in mapping.items():
            if name in required_by_name and np.isfinite(value):
                required_by_name[name].add(round(float(value), 6))

    out: Dict[str, List[float]] = {}
    for name, values in candidates.items():
        lower, upper = bounds.get(name, (None, None))
        kept = [
            v
            for v in values
            if (lower is None or v >= lower) and (upper is None or v <= upper)
        ]
        kept.extend(required_by_name[name])
        kept = sorted(set(kept))
        if not kept:
            raise ValueError(f"No candidate values remain for {name} after applying bounds lower={lower} upper={upper}")
        out[name] = kept
    return out


def apply_threshold_bounds(
    thresholds: Mapping[str, float],
    bounds: Mapping[str, tuple[float | None, float | None]],
) -> Dict[str, float]:
    out = dict(thresholds)
    for name, value in list(out.items()):
        lower, upper = bounds.get(name, (None, None))
        if lower is not None and value < lower:
            value = lower
        if upper is not None and value > upper:
            value = upper
        out[name] = float(value)
    return out


def default_thresholds(kind: str) -> Dict[str, float]:
    if kind == "current":
        return {spec.name: spec.current_value for spec in PARAMS}
    return {spec.name: spec.old_value for spec in PARAMS}


def predict_hard(df: pd.DataFrame, thresholds: Mapping[str, float], sequence_mode: str) -> np.ndarray:
    n = len(df)
    if sequence_mode == "fixed_pred":
        seq_pass = df["pred"].fillna(0).astype(int).eq(1).to_numpy()
    elif sequence_mode == "af3_only":
        seq_pass = np.ones(n, dtype=bool)
    else:
        raise ValueError(f"Unsupported sequence_mode: {sequence_mode}")

    c1 = df["c1_plddt"].to_numpy(dtype=float) >= thresholds["c1_plddt_min"]
    c3 = (
        (df["c3_plddt"].to_numpy(dtype=float) >= thresholds["c3_plddt_min"])
        & (df["c3_ipae"].to_numpy(dtype=float) <= thresholds["c3_ipae_max"])
    )

    delta = df["c3_minus_best_alt_plddt"].to_numpy(dtype=float)
    best_alt_plddt = df["best_alt_plddt"].to_numpy(dtype=float)
    best_alt_ipae = df["best_alt_ipae"].to_numpy(dtype=float)
    alt_missing = np.isnan(best_alt_plddt) & np.isnan(best_alt_ipae)
    delta_pass = alt_missing | (delta >= thresholds["delta_plddt_min"])
    decoy_weak = alt_missing | (best_alt_plddt <= thresholds["decoy_plddt_max"]) | (
        best_alt_ipae >= thresholds["decoy_ipae_min"]
    )

    assembly = (
        (df["bsa_per_chain_mean"].to_numpy(dtype=float) >= thresholds["bsa_per_chain_min"])
        & (df["contacts_atom"].to_numpy(dtype=float) >= thresholds["contacts_atom_min"])
        & (df["interface_plddt_mean"].to_numpy(dtype=float) >= thresholds["interface_plddt_min"])
        & (df["ipae_mean"].to_numpy(dtype=float) <= thresholds["assembly_ipae_max"])
    )
    basic = (
        df["n_chains"].fillna(0).astype(float).eq(3).to_numpy()
        & df["homomeric_by_atoms"].fillna(0).astype(int).eq(1).to_numpy()
    )
    return seq_pass & c1 & c3 & delta_pass & decoy_weak & assembly & basic


def evaluate(df: pd.DataFrame, thresholds: Mapping[str, float], sequence_mode: str) -> Dict[str, float]:
    return metric_table(df["label"].to_numpy(dtype=int), predict_hard(df, thresholds, sequence_mode))


def tune_thresholds(
    df: pd.DataFrame,
    sequence_mode: str,
    objective: str,
    random_iter: int,
    seed: int,
    bounds: Mapping[str, tuple[float | None, float | None]],
) -> tuple[Dict[str, float], Dict[str, float]]:
    rng = np.random.default_rng(seed)
    old_thresholds = apply_threshold_bounds(default_thresholds("old"), bounds)
    current_thresholds = apply_threshold_bounds(default_thresholds("current"), bounds)
    candidates = apply_candidate_bounds(
        {spec.name: candidates_for(df, spec) for spec in PARAMS},
        bounds,
        [old_thresholds, current_thresholds],
    )

    permissive = apply_threshold_bounds(
        {
            "c1_plddt_min": 0.0,
            "c3_plddt_min": 0.0,
            "c3_ipae_max": 999.0,
            "delta_plddt_min": -999.0,
            "decoy_plddt_max": 999.0,
            "decoy_ipae_min": -999.0,
            "bsa_per_chain_min": 0.0,
            "contacts_atom_min": 0.0,
            "interface_plddt_min": 0.0,
            "assembly_ipae_max": 999.0,
        },
        bounds,
    )
    starts = [old_thresholds, current_thresholds, permissive]

    def score(thr: Mapping[str, float]) -> tuple[tuple[float, float, float, float], Dict[str, float]]:
        metrics = evaluate(df, thr, sequence_mode)
        return objective_key(metrics, objective), metrics

    best_thr = starts[0]
    best_key, best_metrics = score(best_thr)
    for thr in starts[1:]:
        key, metrics = score(thr)
        if key > best_key:
            best_key, best_metrics, best_thr = key, metrics, dict(thr)

    top: List[tuple[tuple[float, float, float, float], Dict[str, float]]] = [(best_key, dict(best_thr))]
    for _ in range(random_iter):
        thr = {name: float(rng.choice(vals)) for name, vals in candidates.items()}
        key, _metrics = score(thr)
        if key > best_key:
            best_key, best_metrics, best_thr = key, evaluate(df, thr, sequence_mode), dict(thr)
        top.append((key, thr))
    top = sorted(top, key=lambda item: item[0], reverse=True)[:12]

    for _key, start in top:
        thr = dict(start)
        improved = True
        while improved:
            improved = False
            for spec in PARAMS:
                local_best_thr = dict(thr)
                local_best_key, _ = score(thr)
                for value in candidates[spec.name]:
                    trial = dict(thr)
                    trial[spec.name] = float(value)
                    key, _metrics = score(trial)
                    if key > local_best_key:
                        local_best_key = key
                        local_best_thr = trial
                if local_best_thr != thr:
                    thr = local_best_thr
                    improved = True
        key, metrics = score(thr)
        if key > best_key:
            best_key, best_metrics, best_thr = key, metrics, dict(thr)

    return dict(best_thr), dict(best_metrics)


def thresholds_row(
    name: str,
    sequence_mode: str,
    thresholds: Mapping[str, float],
    metrics: Mapping[str, float],
) -> Dict[str, object]:
    return {"name": name, "sequence_mode": sequence_mode, **thresholds, **metrics}


def main() -> int:
    parser = argparse.ArgumentParser(description="Tune interpretable AF3 C3 hard-gate thresholds with 5-fold OOF validation.")
    parser.add_argument("--seq-predictions", required=True, help="CSV/TSV with columns id,label,pred,fold.")
    parser.add_argument("--stage-table", required=True, help="Multi-state AF3 screen TSV (stepF_level3_c3_state_screen.tsv).")
    parser.add_argument("--level4-table", required=True, help="Level 4 C3 assembly TSV (stepG_level4_c3_assembly.tsv).")
    parser.add_argument("--outdir", required=True, help="Output directory for calibrated thresholds and 5-fold OOF metrics.")
    parser.add_argument("--objective", choices=["balanced", "accuracy"], default="balanced")
    parser.add_argument(
        "--preset",
        choices=["none", "constrained_design_reasonable"],
        default="constrained_design_reasonable",
        help="Biophysical constraint preset (default: constrained_design_reasonable).",
    )
    parser.add_argument("--random-iter", type=int, default=40000)
    parser.add_argument("--seed", type=int, default=42)
    for spec in PARAMS:
        parser.add_argument(f"--{spec.name.replace('_', '-')}-lower", dest=f"{spec.name}_lower", type=float, default=None)
        parser.add_argument(f"--{spec.name.replace('_', '-')}-upper", dest=f"{spec.name}_upper", type=float, default=None)
    args = parser.parse_args()

    df = load_frame(args)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    bounds = constraint_bounds(args)

    modes = ["fixed_pred", "af3_only"]
    full_rows: List[Dict[str, object]] = []
    tuned_thresholds: Dict[str, Dict[str, float]] = {}
    for mode in modes:
        for name, thresholds in [
            ("old_user_hard", default_thresholds("old")),
            ("current_script_hard", default_thresholds("current")),
        ]:
            full_rows.append(thresholds_row(name, mode, thresholds, evaluate(df, thresholds, mode)))
        best_thr, best_metrics = tune_thresholds(df, mode, args.objective, args.random_iter, args.seed, bounds)
        tuned_thresholds[mode] = best_thr
        full_rows.append(thresholds_row("tuned_full_hard", mode, best_thr, best_metrics))

    fold_rows: List[Dict[str, object]] = []
    fold_threshold_rows: List[Dict[str, object]] = []
    oof_pred_rows: List[pd.DataFrame] = []
    oof_metric_rows: List[Dict[str, object]] = []
    for mode in modes:
        mode_pred_parts = []
        for fold in sorted(df["fold"].dropna().astype(int).unique()):
            train = df[df["fold"] != fold].copy()
            test = df[df["fold"] == fold].copy()
            thr, _train_metrics = tune_thresholds(
                train,
                mode,
                args.objective,
                max(8000, args.random_iter // 5),
                args.seed + int(fold),
                bounds,
            )
            pred = predict_hard(test, thr, mode)
            metrics = metric_table(test["label"].to_numpy(dtype=int), pred)
            fold_rows.append({"sequence_mode": mode, "fold": int(fold), **metrics})
            fold_threshold_rows.append({"sequence_mode": mode, "fold": int(fold), **thr})
            part = test[["id", "label", "fold"]].copy()
            part["sequence_mode"] = mode
            part["pred"] = pred.astype(int)
            mode_pred_parts.append(part)
        mode_oof = pd.concat(mode_pred_parts, ignore_index=True)
        oof_pred_rows.append(mode_oof)
        oof_metric_rows.append(
            {
                "sequence_mode": mode,
                **metric_table(mode_oof["label"].to_numpy(dtype=int), mode_oof["pred"].to_numpy(dtype=bool)),
            }
        )

    pd.DataFrame(full_rows).to_csv(outdir / "hard_threshold_full_summary.csv", index=False)
    pd.DataFrame(fold_rows).to_csv(outdir / "hard_threshold_fold_metrics.csv", index=False)
    pd.DataFrame(fold_threshold_rows).to_csv(outdir / "hard_threshold_fold_thresholds.csv", index=False)
    pd.concat(oof_pred_rows, ignore_index=True).to_csv(outdir / "hard_threshold_oof_predictions.csv", index=False)
    pd.DataFrame(oof_metric_rows).to_csv(outdir / "hard_threshold_oof_metrics.csv", index=False)
    (outdir / "hard_threshold_tuned_full_thresholds.json").write_text(
        json.dumps(tuned_thresholds, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    (outdir / "hard_threshold_search_constraints.json").write_text(
        json.dumps({name: {"lower": lower, "upper": upper} for name, (lower, upper) in bounds.items()}, indent=2),
        encoding="utf-8",
    )

    print(f"Wrote hard-threshold tuning outputs to {outdir}")
    print(pd.DataFrame(full_rows).sort_values(["balanced_accuracy", "accuracy"], ascending=False).head(8).to_string(index=False))
    print("\n5-fold OOF:")
    print(pd.DataFrame(oof_metric_rows).sort_values(["balanced_accuracy", "accuracy"], ascending=False).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
