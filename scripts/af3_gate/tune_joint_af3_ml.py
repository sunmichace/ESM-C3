#!/usr/bin/env python3
"""Optional baseline: Joint AF3 staged Logistic Regression calibration with 5-fold OOF threshold search."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def boolish(value: object) -> int:
    if value is None:
        return 0
    return int(str(value).strip().lower() in {"1", "true", "t", "yes", "y"})


def read_table(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    return pd.read_csv(path, sep="\t")


def metric_table(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred.astype(bool), labels=[0, 1]).ravel()
    n = int(len(y_true))
    acc = (tp + tn) / n
    prec = tp / (tp + fp) if tp + fp else float("nan")
    rec = tp / (tp + fn) if tp + fn else float("nan")
    spec = tn / (tn + fp) if tn + fp else float("nan")
    bal = (rec + spec) / 2 if np.isfinite(rec) and np.isfinite(spec) else float("nan")
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else float("nan")
    return {
        "TP": int(tp),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "N": n,
        "Accuracy": float(acc),
        "Precision": float(prec),
        "Recall": float(rec),
        "Specificity": float(spec),
        "BalancedAccuracy": float(bal),
        "F1": float(f1),
    }


def count_set(y_true: np.ndarray, mask: np.ndarray) -> Dict[str, int]:
    mask = np.asarray(mask, dtype=bool)
    return {
        "N": int(mask.sum()),
        "pos": int((y_true[mask] == 1).sum()),
        "neg": int((y_true[mask] == 0).sum()),
    }


def stage_row(name: str, y_true: np.ndarray, inn: np.ndarray, out: np.ndarray) -> Dict[str, object]:
    inn = np.asarray(inn, dtype=bool)
    out = np.asarray(out, dtype=bool)
    return {
        "stage": name,
        "in": count_set(y_true, inn),
        "keep": count_set(y_true, out),
        "drop": count_set(y_true, inn & ~out),
    }


def build_pipeline(seed: int = 42):
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(class_weight="balanced", max_iter=5000, random_state=seed),
    )


def oof_scores(df: pd.DataFrame, y: np.ndarray, cols: Sequence[str], seed: int = 42) -> np.ndarray:
    usable = [c for c in cols if c in df.columns and df[c].notna().any()]
    if not usable:
        raise ValueError(f"No usable columns found for feature set: {cols}")
    model = build_pipeline(seed=seed)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    return cross_val_predict(model, df[usable], y, cv=cv, method="predict_proba")[:, 1]


def best_threshold(
    scores: np.ndarray,
    y_true: np.ndarray,
    seq_gate: np.ndarray,
    objective: str = "balanced",
) -> Dict[str, object]:
    scores = np.asarray(scores, dtype=float)
    candidates = np.unique(np.r_[0.0, 1.0, scores])
    best_key = None
    best_row = None
    for t in candidates:
        met = metric_table(y_true, seq_gate & (scores >= t))
        key = (
            (met["BalancedAccuracy"], met["Accuracy"], met["F1"], met["Recall"])
            if objective == "balanced"
            else (met["Accuracy"], met["BalancedAccuracy"], met["F1"], met["Recall"])
        )
        if best_key is None or key > best_key:
            best_key = key
            best_row = {"threshold": float(t), **met}
    assert best_row is not None
    return best_row


def coordinate_descent(
    score_map: Dict[str, np.ndarray],
    y_true: np.ndarray,
    seq_gate: np.ndarray,
    initial: Dict[str, float],
    max_iter: int = 12,
) -> Dict[str, object]:
    thresholds = dict(initial)
    stage_names = list(score_map.keys())

    def predict(thr: Dict[str, float]) -> np.ndarray:
        pred = np.asarray(seq_gate, dtype=bool).copy()
        for stage in stage_names:
            pred &= score_map[stage] >= thr[stage]
        return pred

    for _ in range(max_iter):
        changed = False
        for stage in stage_names:
            current_met = metric_table(y_true, predict(thresholds))
            best_key = (
                current_met["BalancedAccuracy"],
                current_met["Accuracy"],
                current_met["F1"],
                current_met["Recall"],
            )
            best_t = thresholds[stage]
            for cand in np.unique(np.r_[0.0, 1.0, score_map[stage]]):
                trial = dict(thresholds)
                trial[stage] = float(cand)
                met = metric_table(y_true, predict(trial))
                key = (met["BalancedAccuracy"], met["Accuracy"], met["F1"], met["Recall"])
                if key > best_key:
                    best_key = key
                    best_t = float(cand)
            if best_t != thresholds[stage]:
                thresholds[stage] = best_t
                changed = True
        if not changed:
            break

    final_pred = predict(thresholds)
    return {"thresholds": thresholds, "metrics": metric_table(y_true, final_pred), "pred": final_pred}


def main() -> int:
    ap = argparse.ArgumentParser(description="Calibrate optional joint AF3 staged Logistic Regression gate.")
    ap.add_argument("--seq-predictions", type=Path, required=True)
    ap.add_argument("--stage-table", type=Path, required=True)
    ap.add_argument("--level4-table", type=Path, required=True)
    ap.add_argument("--outdir", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    seq = read_table(args.seq_predictions)
    stage = read_table(args.stage_table)
    level4 = read_table(args.level4_table)
    for df in (seq, stage, level4):
        df["id"] = df["id"].astype(str)

    l4_cols = [
        "id",
        "pass_c3_geometry",
        "pass_c3_assembly",
        "pass_level4_c3",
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
        "n_chains",
    ]
    present_l4 = [c for c in l4_cols if c in level4.columns]
    df = seq.merge(stage, on="id", how="inner").merge(level4[present_l4], on="id", how="left")

    y = df["label"].astype(int).to_numpy()
    seq_gate = df["pred"].astype(int).eq(1).to_numpy()

    numeric_cols = [
        "score",
        "c1_plddt",
        "c3_plddt",
        "c3_ipae",
        "c2_plddt",
        "c2_ipae",
        "c4_plddt",
        "c4_ipae",
        "best_alt_plddt",
        "best_alt_ipae",
        "c3_minus_best_alt_plddt",
        "c3_reference_rmsd",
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
        "n_chains",
    ]
    bool_cols = [
        "c1_basic_ok",
        "c3_basic_ok",
        "c2_basic_ok",
        "c2_unstable",
        "c4_basic_ok",
        "c4_unstable",
        "pass_level1p5_c1",
        "pass_level2_c3",
        "pass_level3_c3_specific",
        "c3_reference_pass",
        "pass_c3_geometry",
        "pass_c3_assembly",
        "pass_level4_c3",
        "homomeric_by_atoms",
    ]

    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in bool_cols:
        if col in df.columns:
            df[col] = df[col].map(boolish).astype(int)

    def text_series(col: str) -> pd.Series:
        return df[col].fillna("").astype(str) if col in df.columns else pd.Series([""] * len(df), index=df.index)

    alt_missing = text_series("alt_states_missing")
    alt_unstable = text_series("alt_states_unstable")
    alt_competitive = text_series("alt_states_competitive")
    best_alt = text_series("best_alt_state")

    df["has_missing_alt"] = alt_missing.str.len().gt(0).astype(int)
    df["has_unstable_alt"] = alt_unstable.str.len().gt(0).astype(int)
    df["has_competitive_alt"] = alt_competitive.str.len().gt(0).astype(int)
    df["best_alt_is_c2"] = (best_alt == "c2").astype(int)
    df["best_alt_is_c4"] = (best_alt == "c4").astype(int)
    df["alt_missing_count"] = alt_missing.str.count(",") + df["has_missing_alt"]
    df["alt_unstable_count"] = alt_unstable.str.count(",") + df["has_unstable_alt"]
    df["alt_competitive_count"] = alt_competitive.str.count(",") + df["has_competitive_alt"]

    stage_features = {
        "level1p5": ["score", "c1_plddt", "c1_basic_ok"],
        "level2": [
            "score",
            "c1_plddt",
            "c1_basic_ok",
            "c3_plddt",
            "c3_ipae",
            "c3_basic_ok",
            "c3_reference_pass",
            "c3_reference_rmsd",
        ],
        "level3": [
            "score",
            "c1_plddt",
            "c1_basic_ok",
            "c3_plddt",
            "c3_ipae",
            "c3_basic_ok",
            "best_alt_plddt",
            "best_alt_ipae",
            "c3_minus_best_alt_plddt",
            "has_missing_alt",
            "has_unstable_alt",
            "has_competitive_alt",
            "best_alt_is_c2",
            "best_alt_is_c4",
            "alt_missing_count",
            "alt_unstable_count",
            "alt_competitive_count",
        ],
        "level4": [
            "score",
            "c1_plddt",
            "c1_basic_ok",
            "c3_plddt",
            "c3_ipae",
            "c3_basic_ok",
            "c2_plddt",
            "c2_ipae",
            "c2_basic_ok",
            "c2_unstable",
            "c4_plddt",
            "c4_ipae",
            "c4_basic_ok",
            "c4_unstable",
            "best_alt_plddt",
            "best_alt_ipae",
            "c3_minus_best_alt_plddt",
            "has_missing_alt",
            "has_unstable_alt",
            "has_competitive_alt",
            "best_alt_is_c2",
            "best_alt_is_c4",
            "alt_missing_count",
            "alt_unstable_count",
            "alt_competitive_count",
            "pass_c3_geometry",
            "pass_c3_assembly",
            "pass_level4_c3",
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
            "n_chains",
        ],
    }

    stage_scores: Dict[str, np.ndarray] = {}
    stage_oof_rows: List[pd.DataFrame] = []
    for stage_name, features in stage_features.items():
        scores = oof_scores(df, y, features, seed=args.seed)
        stage_scores[stage_name] = scores
        stage_oof_rows.append(pd.DataFrame({"id": df["id"], "label": y, "stage": stage_name, "score": scores}))

    initial_thresholds = {
        stage_name: best_threshold(stage_scores[stage_name], y, seq_gate)["threshold"]
        for stage_name in stage_features
    }
    joint = coordinate_descent(stage_scores, y, seq_gate, initial_thresholds)
    joint_metrics = joint["metrics"]

    pred1 = seq_gate & (stage_scores["level1p5"] >= joint["thresholds"]["level1p5"])
    pred2 = pred1 & (stage_scores["level2"] >= joint["thresholds"]["level2"])
    pred3 = pred2 & (stage_scores["level3"] >= joint["thresholds"]["level3"])
    pred4 = pred3 & (stage_scores["level4"] >= joint["thresholds"]["level4"])
    stage_counts = [
        stage_row("sequence_only", y, np.ones(len(y), dtype=bool), seq_gate),
        stage_row("level1p5", y, seq_gate, pred1),
        stage_row("level2", y, pred1, pred2),
        stage_row("level3", y, pred2, pred3),
        stage_row("level4", y, pred3, pred4),
    ]

    full_scores = oof_scores(df, y, stage_features["level4"], seed=args.seed)
    full_best = best_threshold(full_scores, y, seq_gate)
    full_metrics = metric_table(y, seq_gate & (full_scores >= full_best["threshold"]))

    args.outdir.mkdir(parents=True, exist_ok=True)
    summary = {
        "joint_staged_model": {"thresholds": joint["thresholds"], "metrics": joint_metrics},
        "full_joint_model": {"threshold": full_best["threshold"], "metrics": full_metrics},
        "stage_counts": stage_counts,
    }
    (args.outdir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    pd.concat(stage_oof_rows, ignore_index=True).to_csv(args.outdir / "stage_oof_scores.csv", index=False)
    pd.DataFrame(stage_counts).to_csv(args.outdir / "stage_counts.csv", index=False)
    pd.DataFrame([joint["thresholds"]]).to_csv(args.outdir / "joint_thresholds.csv", index=False)
    pd.DataFrame([joint_metrics]).to_csv(args.outdir / "joint_metrics.csv", index=False)
    pd.DataFrame([full_best | full_metrics]).to_csv(args.outdir / "full_model_metrics.csv", index=False)

    print(json.dumps(summary, indent=2))
    print(f"Wrote {args.outdir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
