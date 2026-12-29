#!/usr/bin/env python3
"""Optional baseline: Apply the benchmark-trained joint AF3 ML gate to a screening run."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


NUMERIC_COLS = [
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

BOOL_COLS = [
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

STAGE_FEATURES: Dict[str, List[str]] = {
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


def boolish(value: object) -> int:
    if value is None:
        return 0
    return int(str(value).strip().lower() in {"1", "1.0", "true", "t", "yes", "y"})


def canonical_design_id(value: object) -> str:
    text = str(value)
    if "|" not in text:
        return text
    prefix, sample = text.rsplit("|", 1)
    return f"{prefix}_{sample}" if sample.isdigit() else text


def read_table(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.suffix.lower() == ".csv" else pd.read_csv(path, sep="\t")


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


def build_pipeline():
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(class_weight="balanced", max_iter=5000, random_state=42),
    )


def normalize_sequence_table(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["id"] = out["id"].map(canonical_design_id)
    if "p_c3" in out.columns and "score" not in out.columns:
        out = out.rename(columns={"p_c3": "score"})
    if "pred_label" in out.columns and "pred" not in out.columns:
        out = out.rename(columns={"pred_label": "pred"})
    if "pred" in out.columns:
        out["pred"] = pd.to_numeric(out["pred"], errors="coerce").fillna(0).astype(int)
    if "score" in out.columns:
        out["score"] = pd.to_numeric(out["score"], errors="coerce")
    return out


def normalize_feature_table(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["id"] = out["id"].map(canonical_design_id)
    for col in NUMERIC_COLS:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    for col in BOOL_COLS:
        if col in out.columns:
            out[col] = out[col].map(boolish).astype(int)

    def text_series(col: str) -> pd.Series:
        return out[col].fillna("").astype(str) if col in out.columns else pd.Series([""] * len(out), index=out.index)

    alt_missing = text_series("alt_states_missing")
    alt_unstable = text_series("alt_states_unstable")
    alt_competitive = text_series("alt_states_competitive")
    best_alt = text_series("best_alt_state")

    out["has_missing_alt"] = alt_missing.str.len().gt(0).astype(int)
    out["has_unstable_alt"] = alt_unstable.str.len().gt(0).astype(int)
    out["has_competitive_alt"] = alt_competitive.str.len().gt(0).astype(int)
    out["best_alt_is_c2"] = (best_alt == "c2").astype(int)
    out["best_alt_is_c4"] = (best_alt == "c4").astype(int)
    out["alt_missing_count"] = alt_missing.str.count(",") + out["has_missing_alt"]
    out["alt_unstable_count"] = alt_unstable.str.count(",") + out["has_unstable_alt"]
    out["alt_competitive_count"] = alt_competitive.str.count(",") + out["has_competitive_alt"]
    return out


def build_joint_frame(seq_path: Path, stage_path: Path, level4_path: Path) -> pd.DataFrame:
    seq = normalize_sequence_table(read_table(seq_path))
    stage = normalize_feature_table(read_table(stage_path))
    level4 = normalize_feature_table(read_table(level4_path))

    level4_cols = ["id"] + [c for c in ["path", *STAGE_FEATURES["level4"]] if c in level4.columns and c != "id"]
    level4 = level4[level4_cols].copy()

    df = seq.merge(stage, on="id", how="left", suffixes=("", "_stage"))
    df = df.merge(level4, on="id", how="left")
    return df


def fit_stage_models(df: pd.DataFrame) -> Dict[str, Dict[str, object]]:
    if "label" not in df.columns:
        raise ValueError("Training data must contain a label column.")
    y = pd.to_numeric(df["label"], errors="coerce").fillna(0).astype(int).to_numpy()
    models: Dict[str, Dict[str, object]] = {}
    for stage_name, features in STAGE_FEATURES.items():
        usable = [c for c in features if c in df.columns and df[c].notna().any()]
        if not usable:
            raise ValueError(f"No usable columns found for stage {stage_name}")
        model = build_pipeline()
        model.fit(df[usable], y)
        models[stage_name] = {"model": model, "features": usable}
    return models


def load_thresholds(path: Path) -> Dict[str, float]:
    table = read_table(path)
    if table.empty:
        raise ValueError(f"Threshold file is empty: {path}")
    row = table.iloc[0].to_dict()
    return {stage: float(row[stage]) for stage in ("level1p5", "level2", "level3", "level4")}


def score_joint_frame(
    df: pd.DataFrame,
    models: Dict[str, Dict[str, object]],
    thresholds: Dict[str, float],
) -> pd.DataFrame:
    scored = df.copy()
    seq_gate = scored["pred"].astype(int).eq(1).to_numpy() if "pred" in scored.columns else np.zeros(len(scored), dtype=bool)
    level4_present = (
        scored["path"].fillna("").astype(str).str.len().gt(0).to_numpy()
        if "path" in scored.columns
        else np.zeros(len(scored), dtype=bool)
    )
    stage_scores: Dict[str, np.ndarray] = {}

    for stage_name, model_info in models.items():
        features = list(model_info["features"])
        for col in features:
            if col not in scored.columns:
                scored[col] = np.nan
        stage_scores[stage_name] = model_info["model"].predict_proba(scored[features])[:, 1]
        scored[f"ml_{stage_name}_score"] = stage_scores[stage_name]

    gate1 = seq_gate & (stage_scores["level1p5"] >= thresholds["level1p5"])
    gate2 = gate1 & (stage_scores["level2"] >= thresholds["level2"])
    gate3 = gate2 & (stage_scores["level3"] >= thresholds["level3"])
    gate4 = gate3 & (stage_scores["level4"] >= thresholds["level4"]) & level4_present

    scored["ml_pass_level1p5_c1"] = gate1.astype(int)
    scored["ml_pass_level2_c3"] = gate2.astype(int)
    scored["ml_pass_level3_c3_specific"] = gate3.astype(int)
    scored["ml_pass_level4_c3"] = gate4.astype(int)

    final_reasons: List[str] = []
    final_call: List[str] = []
    for idx in range(len(scored)):
        if not seq_gate[idx]:
            final_reasons.append("sequence_only_false")
            final_call.append("not_c3_specific")
        elif not gate1[idx]:
            final_reasons.append("level1p5_ml_false")
            final_call.append("not_c3_specific")
        elif not gate2[idx]:
            final_reasons.append("level2_ml_false")
            final_call.append("c3_positive_but_alt_state_competitive")
        elif not gate3[idx]:
            final_reasons.append("level3_ml_false")
            final_call.append("c3_specific_but_geometry_or_interface_fail")
        elif not level4_present[idx]:
            final_reasons.append("level4_missing")
            final_call.append("c3_specific_but_geometry_or_interface_fail")
        elif not gate4[idx]:
            final_reasons.append("level4_ml_false")
            final_call.append("c3_specific_but_geometry_or_interface_fail")
        else:
            final_reasons.append("")
            final_call.append("c3_specific_protein")

    scored["decision_mode"] = "joint_ml"
    scored["final_is_c3_specific"] = gate4.astype(int)
    scored["final_call"] = final_call
    scored["final_reasons"] = final_reasons
    return scored


def main() -> int:
    ap = argparse.ArgumentParser(description="Apply optional joint AF3 ML gate using benchmark training tables.")
    ap.add_argument("--seq-predictions", type=Path, required=True)
    ap.add_argument("--stage-table", type=Path, required=True)
    ap.add_argument("--level4-table", type=Path, required=True)
    ap.add_argument("--train-seq-predictions", type=Path, required=True)
    ap.add_argument("--train-stage-table", type=Path, required=True)
    ap.add_argument("--train-level4-table", type=Path, required=True)
    ap.add_argument("--thresholds-csv", type=Path, required=True)
    ap.add_argument("--hard-summary", type=Path, default=None)
    ap.add_argument("--out-summary", type=Path, required=True)
    ap.add_argument("--out-prefix", required=True)
    ap.add_argument("--out-summary-json", type=Path, default=None)
    args = ap.parse_args()

    train_df = build_joint_frame(args.train_seq_predictions, args.train_stage_table, args.train_level4_table)
    models = fit_stage_models(train_df)
    thresholds = load_thresholds(args.thresholds_csv)

    run_df = build_joint_frame(args.seq_predictions, args.stage_table, args.level4_table)
    scored = score_joint_frame(run_df, models, thresholds)

    if args.hard_summary is not None and args.hard_summary.exists():
        hard_df = read_table(args.hard_summary)
        rename_map = {
            col: f"hard_{col}"
            for col in ("final_is_c3_specific", "final_call", "final_reasons")
            if col in hard_df.columns
        }
        if rename_map:
            hard_df = hard_df.rename(columns=rename_map)
        subset_cols = ["id"] + [
            col for col in hard_df.columns if col != "id" and (col.startswith("hard_") or col not in scored.columns)
        ]
        final_df = scored.merge(hard_df[subset_cols], on="id", how="left")
    else:
        final_df = scored.copy()

    args.out_summary.parent.mkdir(parents=True, exist_ok=True)
    final_df.to_csv(args.out_summary, sep="\t", index=False)

    keep_ids = final_df.loc[final_df["final_is_c3_specific"].astype(int).eq(1), "id"].astype(str).tolist()
    drop_ids = final_df.loc[final_df["final_is_c3_specific"].astype(int).eq(0), "id"].astype(str).tolist()
    keep_path = Path(f"{args.out_prefix}.keep_ids.txt")
    drop_path = Path(f"{args.out_prefix}.drop_ids.txt")
    keep_path.parent.mkdir(parents=True, exist_ok=True)
    drop_path.parent.mkdir(parents=True, exist_ok=True)
    keep_path.write_text("\n".join(keep_ids) + ("\n" if keep_ids else ""), encoding="utf-8")
    drop_path.write_text("\n".join(drop_ids) + ("\n" if drop_ids else ""), encoding="utf-8")

    summary: Dict[str, object] = {
        "decision_mode": "joint_ml",
        "thresholds": thresholds,
        "ml_keep": len(keep_ids),
        "ml_drop": len(drop_ids),
    }
    if "label" in run_df.columns:
        y_true = pd.to_numeric(run_df["label"], errors="coerce").fillna(0).astype(int).to_numpy()
        summary["ml_metrics"] = metric_table(y_true, final_df["final_is_c3_specific"].astype(int).eq(1).to_numpy())

    out_json = args.out_summary_json if args.out_summary_json else args.out_summary.with_suffix(".json")
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote {args.out_summary} (keep={len(keep_ids)}, drop={len(drop_ids)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
