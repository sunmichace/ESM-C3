#!/usr/bin/env python3
"""5-fold cross-validation OOF training and evaluation for ESM-C3 (ESM-2 150M + MLP).

Supports two input modes:
  1. Fixed-fold CSV (`--splits-csv` with columns `id,label,fold` plus `--positive-fasta` and `--negative-fasta`,
     or a CSV that already includes a `sequence` column).
  2. Stratified 5-fold generation directly from `--positive-fasta` and `--negative-fasta`.

Optionally evaluates the 5-fold OOF predictions jointly with a calibrated Step04 hard gate
when `--stage-table`, `--level4-table`, and `--hard-gate-config` are supplied.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    matthews_corrcoef,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from esm_c3.config import (
    BATCH_SIZE,
    DEFAULT_HARD_GATE_CONFIG,
    DROPOUT,
    EMBED_BATCH_SIZE,
    EPOCHS,
    ESM_EMBED_DIM,
    ESM_MODEL_NAME,
    HIDDEN_DIM,
    HIDDEN_DIM_2,
    LR,
    RANDOM_SEED,
    WEIGHT_DECAY,
)
from esm_c3.model.classifier import C3Classifier, MLPClassifier
from esm_c3.model.encoder import has_encoder_weights
from esm_c3.utils.seed import seed_everything
from esm_c3.utils.seq_utils import is_standard_aa20, parse_fasta_dict


class WarmupCosineSchedule:
    def __init__(self, optimizer: torch.optim.Optimizer, warmup_steps: int, total_steps: int):
        self.optimizer = optimizer
        self.warmup_steps = warmup_steps
        self.total_steps = max(1, total_steps)
        self.current_step = 0
        self.base_lrs = [group["lr"] for group in optimizer.param_groups]

    def step(self) -> None:
        self.current_step += 1
        if self.current_step <= self.warmup_steps:
            scale = self.current_step / max(1, self.warmup_steps)
        else:
            progress = (self.current_step - self.warmup_steps) / max(
                1, self.total_steps - self.warmup_steps
            )
            progress = min(1.0, max(0.0, progress))
            scale = 0.5 * (1.0 + math.cos(progress * math.pi))
        for i, param_group in enumerate(self.optimizer.param_groups):
            param_group["lr"] = self.base_lrs[i] * scale


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    scores: np.ndarray | None = None,
) -> dict[str, float | int]:
    y_true = y_true.astype(int)
    y_pred = y_pred.astype(int)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    n = len(y_true)
    acc = (tp + tn) / n if n else 0.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    spec = tn / (tn + fp) if (tn + fp) else 0.0
    bal = (rec + spec) / 2.0
    f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    mcc = float(matthews_corrcoef(y_true, y_pred)) if len(np.unique(y_pred)) > 1 else 0.0
    out: dict[str, float | int] = {
        "n": n,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "accuracy": round(acc, 6),
        "precision": round(prec, 6),
        "recall": round(rec, 6),
        "specificity": round(spec, 6),
        "balanced_accuracy": round(bal, 6),
        "f1": round(f1, 6),
        "mcc": round(mcc, 6),
    }
    if scores is not None and len(np.unique(y_true)) == 2:
        out["auroc"] = round(float(roc_auc_score(y_true, scores)), 6)
        out["auprc"] = round(float(average_precision_score(y_true, scores)), 6)
    return out


def evaluate_fixed_hard_gate(
    seq_df: pd.DataFrame,
    stage_tsv: Path,
    level4_tsv: Path,
    thresholds_json: Path,
    pred_col: str,
) -> dict[str, float | int]:
    thr_cfg = json.loads(thresholds_json.read_text(encoding="utf-8"))
    thr = thr_cfg["thresholds"] if "thresholds" in thr_cfg else thr_cfg

    stage = pd.read_csv(stage_tsv, sep="\t")
    l4 = pd.read_csv(level4_tsv, sep="\t")
    stage["id"] = stage["id"].astype(str)
    l4["id"] = l4["id"].astype(str)
    merged = seq_df.copy()
    merged["id"] = merged["id"].astype(str)
    df = merged.merge(stage, on="id", how="left").merge(
        l4[
            [
                "id",
                "n_chains",
                "homomeric_by_atoms",
                "bsa_per_chain_mean",
                "contacts_atom",
                "interface_plddt_mean",
                "ipae_mean",
            ]
        ].rename(columns={"ipae_mean": "assembly_ipae"}),
        on="id",
        how="left",
    )

    def num(col: str) -> np.ndarray:
        return pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)

    seq_ok = df[pred_col].to_numpy(dtype=int) == 1
    c1_plddt = num("c1_plddt")
    c3_plddt = num("c3_plddt")
    c3_ipae = num("c3_ipae")
    delta = num("c3_minus_best_alt_plddt")
    bsa = num("bsa_per_chain_mean")
    contacts = num("contacts_atom")
    iface_plddt = num("interface_plddt_mean")
    assembly_ipae = num("assembly_ipae")
    n_chains = num("n_chains")
    homo = num("homomeric_by_atoms")

    delta_ok = np.isnan(delta) | (delta >= float(thr["c3_alt_plddt_margin_min"]))
    pred = (
        seq_ok
        & np.isfinite(c1_plddt)
        & (c1_plddt >= float(thr["c1_plddt_min"]))
        & np.isfinite(c3_plddt)
        & (c3_plddt >= float(thr["c3_plddt_min"]))
        & np.isfinite(c3_ipae)
        & (c3_ipae <= float(thr["c3_ipae_max"]))
        & delta_ok
        & np.isfinite(bsa)
        & (bsa >= float(thr["bsa_per_chain_min"]))
        & np.isfinite(contacts)
        & (contacts >= float(thr["contacts_atom_min"]))
        & np.isfinite(iface_plddt)
        & (iface_plddt >= float(thr["interface_plddt_min"]))
        & np.isfinite(assembly_ipae)
        & (assembly_ipae <= float(thr["assembly_ipae_max"]))
        & (n_chains == 3)
        & (homo == 1)
    ).astype(int)
    return compute_metrics(df["label"].to_numpy(dtype=int), pred)


def load_benchmark_table(args: argparse.Namespace) -> tuple[pd.DataFrame, list[str]]:
    all_seqs: dict[str, str] = {}
    if args.positive_fasta:
        all_seqs.update(parse_fasta_dict(args.positive_fasta))
    if args.negative_fasta:
        all_seqs.update(parse_fasta_dict(args.negative_fasta))

    if args.splits_csv is not None:
        df = pd.read_csv(args.splits_csv)
        if "id" not in df.columns or "label" not in df.columns:
            raise ValueError("--splits-csv must contain 'id' and 'label' columns.")
        df["id"] = df["id"].astype(str)
        if "fold" not in df.columns:
            skf = StratifiedKFold(n_splits=args.n_folds, shuffle=True, random_state=args.seed)
            folds = np.zeros(len(df), dtype=int)
            for fold_idx, (_tr, te) in enumerate(skf.split(df, df["label"].to_numpy(dtype=int)), start=1):
                folds[te] = fold_idx
            df["fold"] = folds

        seqs: list[str] = []
        if "sequence" in df.columns:
            for row in df.itertuples(index=False):
                seq = str(row.sequence).strip().upper()
                seqs.append(seq)
        else:
            if not all_seqs:
                raise ValueError("Provide --positive-fasta and --negative-fasta when --splits-csv lacks a 'sequence' column.")
            for row in df.itertuples(index=False):
                seq = all_seqs.get(str(row.id))
                if not seq:
                    raise KeyError(f"Sequence not found in FASTA files for id={row.id}")
                seqs.append(seq)
        return df[["id", "label", "fold"]].copy(), seqs

    if not args.positive_fasta or not args.negative_fasta:
        raise ValueError("Specify either --splits-csv or both --positive-fasta and --negative-fasta.")

    pos_map = parse_fasta_dict(args.positive_fasta)
    neg_map = parse_fasta_dict(args.negative_fasta)
    rows = [{"id": pid, "label": 1, "sequence": seq} for pid, seq in pos_map.items() if seq]
    rows.extend({"id": nid, "label": 0, "sequence": seq} for nid, seq in neg_map.items() if seq)
    df = pd.DataFrame(rows)
    skf = StratifiedKFold(n_splits=args.n_folds, shuffle=True, random_state=args.seed)
    folds = np.zeros(len(df), dtype=int)
    for fold_idx, (_tr, te) in enumerate(skf.split(df, df["label"].to_numpy(dtype=int)), start=1):
        folds[te] = fold_idx
    df["fold"] = folds
    return df[["id", "label", "fold"]].copy(), df["sequence"].tolist()


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="5-fold OOF cross-validation for ESM-C3 (frozen ESM-2 + MLP).")
    ap.add_argument("--splits-csv", type=Path, default=None, help="Optional CSV with columns id,label[,fold,sequence].")
    ap.add_argument("--positive-fasta", type=Path, default=None, help="FASTA of positive C3 sequences.")
    ap.add_argument("--negative-fasta", type=Path, default=None, help="FASTA of negative non-C3 sequences.")
    ap.add_argument("--output-dir", type=Path, required=True, help="Directory for OOF predictions and metrics.")
    ap.add_argument("--model-name", default=ESM_MODEL_NAME, help="ESM-2 model name or local .pt path.")
    ap.add_argument("--encoder-checkpoint", type=Path, default=None, help="Optional full C3Classifier .pt containing bundled ESM-2 weights for offline extraction.")
    ap.add_argument("--embed-dim", type=int, default=ESM_EMBED_DIM)
    ap.add_argument("--hidden-dim", type=int, default=HIDDEN_DIM)
    ap.add_argument("--hidden-dim-2", type=int, default=HIDDEN_DIM_2)
    ap.add_argument("--dropout", type=float, default=DROPOUT)
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    ap.add_argument("--embed-batch-size", type=int, default=EMBED_BATCH_SIZE)
    ap.add_argument("--lr", type=float, default=LR)
    ap.add_argument("--weight-decay", type=float, default=WEIGHT_DECAY)
    ap.add_argument("--val-fraction", type=float, default=0.111, help="Internal stratified validation split within each training fold.")
    ap.add_argument("--seed", type=int, default=RANDOM_SEED)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--save-fold-heads", action="store_true", help="Save each fold's best MLP head checkpoint.")
    ap.add_argument("--stage-table", type=Path, default=None, help="Optional Step04 state screen TSV for joint hard-gate evaluation.")
    ap.add_argument("--level4-table", type=Path, default=None, help="Optional Step04 assembly TSV for joint hard-gate evaluation.")
    ap.add_argument("--hard-gate-config", type=Path, default=DEFAULT_HARD_GATE_CONFIG)
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(args.seed)

    ref_df, seqs = load_benchmark_table(args)
    std20_flags = [1 if is_standard_aa20(seq) else 0 for seq in seqs]
    print(
        f"Loaded {len(ref_df)} sequences "
        f"({sum(std20_flags)} standard-20AA, {len(ref_df) - sum(std20_flags)} with non-standard residues)"
    )

    t0 = time.time()
    checkpoint_sd = None
    if args.encoder_checkpoint is not None:
        loaded = torch.load(args.encoder_checkpoint, map_location=args.device, weights_only=True)
        if has_encoder_weights(loaded):
            checkpoint_sd = loaded

    model = C3Classifier(
        model_name=args.model_name,
        embed_dim=args.embed_dim,
        hidden_dim=args.hidden_dim,
        hidden_dim_2=args.hidden_dim_2,
        dropout=args.dropout,
        device=args.device,
        checkpoint_state_dict=checkpoint_sd,
    )
    model.eval()

    embs: list[torch.Tensor] = []
    with torch.no_grad():
        for start in range(0, len(seqs), args.embed_batch_size):
            batch = seqs[start : start + args.embed_batch_size]
            pooled = model.encode_pooled(batch)
            embs.append(pooled.cpu())
    X = torch.cat(embs, dim=0).numpy().astype(np.float32)
    y = ref_df["label"].to_numpy(dtype=int)
    folds = ref_df["fold"].to_numpy(dtype=int)
    std20 = np.array(std20_flags, dtype=int)
    print(f"Extracted pooled embeddings {X.shape} in {time.time() - t0:.1f}s")

    oof_scores = np.zeros(len(ref_df), dtype=np.float64)
    oof_pred_raw = np.zeros(len(ref_df), dtype=int)
    oof_pred_std20 = np.zeros(len(ref_df), dtype=int)
    fold_metric_rows: list[dict[str, object]] = []
    epoch_rows: list[dict[str, object]] = []

    for fold in sorted(np.unique(folds)):
        seed_everything(args.seed + int(fold))
        test_mask = folds == fold
        train_idx = np.where(~test_mask)[0]
        test_idx = np.where(test_mask)[0]

        splitter = StratifiedShuffleSplit(
            n_splits=1,
            test_size=args.val_fraction,
            random_state=args.seed + int(fold),
        )
        tr_rel, val_rel = next(splitter.split(train_idx, y[train_idx]))
        tr_idx = train_idx[tr_rel]
        val_idx = train_idx[val_rel]

        mlp = MLPClassifier(
            input_dim=X.shape[1],
            hidden_dim=args.hidden_dim,
            hidden_dim_2=args.hidden_dim_2,
            dropout=args.dropout,
        ).to(args.device)
        opt = torch.optim.AdamW(mlp.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        n_batches = max(1, math.ceil(len(tr_idx) / args.batch_size))
        scheduler = WarmupCosineSchedule(
            opt,
            warmup_steps=min(50, n_batches * 2),
            total_steps=args.epochs * n_batches,
        )
        criterion = nn.BCEWithLogitsLoss()

        X_tr = torch.from_numpy(X[tr_idx]).to(args.device)
        y_tr = torch.from_numpy(y[tr_idx].astype(np.float32)).unsqueeze(1).to(args.device)
        X_val = torch.from_numpy(X[val_idx]).to(args.device)
        y_val_np = y[val_idx]
        X_te = torch.from_numpy(X[test_idx]).to(args.device)

        best_val_auroc = -1.0
        best_state = None
        best_epoch = 0

        for ep in range(1, args.epochs + 1):
            mlp.train()
            perm = torch.randperm(len(X_tr), device=args.device)
            loss_sum = 0.0
            steps = 0
            for start in range(0, len(X_tr), args.batch_size):
                batch_idx = perm[start : start + args.batch_size]
                logits = mlp(X_tr[batch_idx])
                loss = criterion(logits, y_tr[batch_idx])
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(mlp.parameters(), 1.0)
                opt.step()
                scheduler.step()
                loss_sum += float(loss.item())
                steps += 1

            mlp.eval()
            with torch.no_grad():
                val_scores = torch.sigmoid(mlp(X_val)).cpu().numpy().flatten()
            val_auroc = float(roc_auc_score(y_val_np, val_scores))
            val_bal = float(balanced_accuracy_score(y_val_np, (val_scores >= 0.5).astype(int)))
            epoch_rows.append(
                {
                    "fold": int(fold),
                    "epoch": ep,
                    "train_loss": round(loss_sum / max(1, steps), 6),
                    "val_auroc": round(val_auroc, 6),
                    "val_balanced_accuracy": round(val_bal, 6),
                }
            )
            if val_auroc > best_val_auroc:
                best_val_auroc = val_auroc
                best_state = copy.deepcopy(mlp.state_dict())
                best_epoch = ep

        assert best_state is not None
        mlp.load_state_dict(best_state)
        if args.save_fold_heads:
            head_sd = {f"classifier.{k}": v.cpu() for k, v in mlp.state_dict().items()}
            torch.save(head_sd, args.output_dir / f"fold{int(fold)}_mlp_head.pt")

        mlp.eval()
        with torch.no_grad():
            te_scores = torch.sigmoid(mlp(X_te)).cpu().numpy().flatten()

        te_pred_raw = (te_scores >= 0.5).astype(int)
        te_pred_std20 = ((te_scores >= 0.5) & (std20[test_idx] == 1)).astype(int)

        oof_scores[test_idx] = te_scores
        oof_pred_raw[test_idx] = te_pred_raw
        oof_pred_std20[test_idx] = te_pred_std20

        m_raw = compute_metrics(y[test_idx], te_pred_raw, te_scores)
        m_std20 = compute_metrics(y[test_idx], te_pred_std20, te_scores)
        fold_metric_rows.append(
            {"fold": int(fold), "mode": "score_only", "best_epoch": best_epoch, "best_val_auroc": round(best_val_auroc, 6), **m_raw}
        )
        fold_metric_rows.append(
            {"fold": int(fold), "mode": "production_std20", "best_epoch": best_epoch, "best_val_auroc": round(best_val_auroc, 6), **m_std20}
        )
        print(
            f"Fold {fold}: best_ep={best_epoch:2d} val_auroc={best_val_auroc:.4f} | "
            f"OOF(score>=0.5) BA={m_raw['balanced_accuracy']:.4f} Rec={m_raw['recall']:.4f} Spec={m_raw['specificity']:.4f} | "
            f"OOF(std20) BA={m_std20['balanced_accuracy']:.4f}"
        )

    pred_raw_df = pd.DataFrame(
        {
            "id": ref_df["id"],
            "label": y,
            "score": np.round(oof_scores, 6),
            "pred": oof_pred_raw,
            "fold": folds,
            "is_standard_20aa": std20,
            "pred_std20": oof_pred_std20,
        }
    )
    pred_raw_df.to_csv(args.output_dir / "sequence_only_oof_predictions.csv", index=False)

    pred_std20_df = pred_raw_df.copy()
    pred_std20_df["pred"] = oof_pred_std20
    pred_std20_df.to_csv(args.output_dir / "sequence_only_oof_std20_predictions.csv", index=False)

    pd.DataFrame(fold_metric_rows).to_csv(args.output_dir / "fold_metrics.csv", index=False)
    pd.DataFrame(epoch_rows).to_csv(args.output_dir / "epoch_history.csv", index=False)

    pure20_mask = std20 == 1
    summary_rows: list[dict[str, object]] = [
        {"eval_name": "sequence_only_5fold_oof_all_score_only", **compute_metrics(y, oof_pred_raw, oof_scores)},
        {"eval_name": "sequence_only_5fold_oof_all_production_std20", **compute_metrics(y, oof_pred_std20, oof_scores)},
    ]
    if pure20_mask.any() and not pure20_mask.all():
        summary_rows.append(
            {
                "eval_name": "sequence_only_5fold_oof_pure20aa",
                **compute_metrics(y[pure20_mask], oof_pred_raw[pure20_mask], oof_scores[pure20_mask]),
            }
        )

    if args.stage_table and args.level4_table and args.hard_gate_config.exists():
        summary_rows.append(
            {
                "eval_name": "joint_sequence_score_only_plus_hard_gate_all",
                **evaluate_fixed_hard_gate(pred_raw_df, args.stage_table, args.level4_table, args.hard_gate_config, "pred"),
            }
        )
        summary_rows.append(
            {
                "eval_name": "joint_sequence_std20_plus_hard_gate_all",
                **evaluate_fixed_hard_gate(pred_raw_df, args.stage_table, args.level4_table, args.hard_gate_config, "pred_std20"),
            }
        )
        if pure20_mask.any() and not pure20_mask.all():
            summary_rows.append(
                {
                    "eval_name": "joint_sequence_plus_hard_gate_pure20aa",
                    **evaluate_fixed_hard_gate(pred_raw_df[pure20_mask].copy(), args.stage_table, args.level4_table, args.hard_gate_config, "pred"),
                }
            )

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(args.output_dir / "summary.csv", index=False)
    print("\n=== Pooled 5-Fold Summary ===")
    print(
        summary_df[
            ["eval_name", "n", "tp", "tn", "fp", "fn", "accuracy", "precision", "recall", "specificity", "balanced_accuracy", "f1", "mcc"]
        ].to_string(index=False)
    )
    print(f"\nSaved outputs to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
