#!/usr/bin/env python3
"""Train the ESM-C3 sequence classifier (frozen ESM-2 encoder + MLP head).

Usage:
    python scripts/sequence/train.py \
        --splits-dir data/splits \
        --output-dir outputs/esm_c3_mlp \
        --device cuda

    # Fast training with cached frozen ESM-2 embeddings and lightweight (~9 MB) head checkpoint:
    python scripts/sequence/train.py \
        --splits-dir data/splits \
        --output-dir outputs/esm_c3_mlp \
        --precompute-embeddings \
        --save-head-only
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from esm_c3.config import (
    BATCH_SIZE,
    DEVICE,
    DROPOUT,
    EARLY_STOP_PATIENCE,
    EMBED_BATCH_SIZE,
    EPOCHS,
    ESM_EMBED_DIM,
    ESM_MODEL_NAME,
    HIDDEN_DIM,
    HIDDEN_DIM_2,
    LR,
    RANDOM_SEED,
    WARMUP_STEPS,
    WEIGHT_DECAY,
)
from esm_c3.data.dataset import C3SequenceDataset, collate_fn
from esm_c3.model.classifier import C3Classifier
from esm_c3.utils.metrics import compute_metrics, per_group_metrics, print_metrics
from esm_c3.utils.seed import seed_everything


class WarmupCosineSchedule:
    """Linear warmup followed by cosine decay."""

    def __init__(self, optimizer: optim.Optimizer, warmup_steps: int, total_steps: int):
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


@torch.no_grad()
def extract_dataset_embeddings(
    model: C3Classifier,
    dataset: C3SequenceDataset,
    batch_size: int,
) -> tuple[torch.Tensor, torch.Tensor, list[str], list[str]]:
    """Precompute frozen [mean; max; BOS] ESM-2 embeddings for a C3SequenceDataset."""
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
    embs: list[torch.Tensor] = []
    labels_all: list[torch.Tensor] = []
    ids_all: list[str] = []
    groups_all: list[str] = []
    for batch_ids, sequences, labels, groups in loader:
        pooled = model.encode_pooled(sequences).cpu()
        embs.append(pooled)
        labels_all.append(labels)
        ids_all.extend(batch_ids)
        groups_all.extend(groups)
    return torch.cat(embs, dim=0), torch.cat(labels_all, dim=0), ids_all, groups_all


def train_epoch_end_to_end(
    model: C3Classifier,
    dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    scheduler: WarmupCosineSchedule,
    device: str,
) -> float:
    model.train()
    total_loss = 0.0
    steps = 0
    for _batch_ids, sequences, labels, _groups in dataloader:
        labels = labels.to(device).unsqueeze(1)
        logits = model(sequences)
        loss = criterion(logits, labels)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.classifier.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        total_loss += float(loss.item())
        steps += 1
    return total_loss / max(1, steps)


def train_epoch_cached(
    head: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    scheduler: WarmupCosineSchedule,
    device: str,
) -> float:
    head.train()
    total_loss = 0.0
    steps = 0
    for x_batch, y_batch in dataloader:
        x_batch = x_batch.to(device)
        y_batch = y_batch.to(device).unsqueeze(1)
        logits = head(x_batch)
        loss = criterion(logits, y_batch)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        total_loss += float(loss.item())
        steps += 1
    return total_loss / max(1, steps)


@torch.no_grad()
def evaluate_end_to_end(
    model: C3Classifier,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: str,
) -> tuple[dict, list[str], list[float], list[float], list[str]]:
    model.eval()
    total_loss = 0.0
    all_labels: list[float] = []
    all_scores: list[float] = []
    all_ids: list[str] = []
    all_groups: list[str] = []
    steps = 0
    for batch_ids, sequences, labels, groups in dataloader:
        labels_dev = labels.to(device).unsqueeze(1)
        logits = model(sequences)
        loss = criterion(logits, labels_dev)
        scores = torch.sigmoid(logits).cpu().numpy().flatten().tolist()
        total_loss += float(loss.item())
        all_labels.extend(labels.numpy().flatten().tolist())
        all_scores.extend(scores)
        all_ids.extend(batch_ids)
        all_groups.extend(groups)
        steps += 1
    metrics = compute_metrics(all_labels, all_scores)
    metrics["loss"] = round(total_loss / max(1, steps), 6)
    return metrics, all_ids, all_labels, all_scores, all_groups


@torch.no_grad()
def evaluate_cached(
    head: nn.Module,
    features: torch.Tensor,
    labels: torch.Tensor,
    ids: list[str],
    groups: list[str],
    criterion: nn.Module,
    device: str,
) -> tuple[dict, list[str], list[float], list[float], list[str]]:
    head.eval()
    logits = head(features.to(device))
    loss = float(criterion(logits, labels.to(device).unsqueeze(1)).item())
    scores = torch.sigmoid(logits).cpu().numpy().flatten().tolist()
    labels_list = labels.numpy().flatten().tolist()
    metrics = compute_metrics(labels_list, scores)
    metrics["loss"] = round(loss, 6)
    return metrics, ids, labels_list, scores, groups


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train ESM-C3 sequence classifier (frozen ESM-2 + MLP).")
    parser.add_argument("--splits-dir", type=Path, required=True, help="Directory containing train.csv, val.csv, test.csv.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for checkpoints and evaluation outputs.")
    parser.add_argument("--model-name", default=ESM_MODEL_NAME, help="ESM-2 model name or local .pt weights path.")
    parser.add_argument("--embed-dim", type=int, default=ESM_EMBED_DIM)
    parser.add_argument("--hidden-dim", type=int, default=HIDDEN_DIM)
    parser.add_argument("--hidden-dim-2", type=int, default=HIDDEN_DIM_2)
    parser.add_argument("--dropout", type=float, default=DROPOUT)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--embed-batch-size", type=int, default=EMBED_BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=LR)
    parser.add_argument("--weight-decay", type=float, default=WEIGHT_DECAY)
    parser.add_argument("--warmup-steps", type=int, default=WARMUP_STEPS)
    parser.add_argument("--patience", type=int, default=EARLY_STOP_PATIENCE)
    parser.add_argument("--eval-every", type=int, default=1, help="Run validation every N epochs (default: 1).")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--device", default=DEVICE)
    parser.add_argument(
        "--precompute-embeddings",
        action="store_true",
        help="Cache frozen ESM-2 pooled embeddings once before MLP epochs (identical math, much faster).",
    )
    parser.add_argument(
        "--save-head-only",
        action="store_true",
        help="Save only the trainable MLP head weights (~9 MB) instead of bundling the frozen ESM-2 encoder.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    seed_everything(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    device = args.device
    if device == "cpu" and torch.cuda.is_available():
        device = "cuda"
    print(f"Using device: {device}")

    train_ds = C3SequenceDataset(args.splits_dir / "train.csv")
    val_ds = C3SequenceDataset(args.splits_dir / "val.csv")
    test_ds = C3SequenceDataset(args.splits_dir / "test.csv")

    model = C3Classifier(
        model_name=args.model_name,
        embed_dim=args.embed_dim,
        hidden_dim=args.hidden_dim,
        hidden_dim_2=args.hidden_dim_2,
        dropout=args.dropout,
        device=device,
    )

    optimizer = optim.AdamW(
        model.classifier.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    criterion = nn.BCEWithLogitsLoss()

    if args.precompute_embeddings:
        t_emb = time.time()
        print("Precomputing frozen ESM-2 pooled embeddings...")
        x_train, y_train, _tr_ids, _tr_groups = extract_dataset_embeddings(model, train_ds, args.embed_batch_size)
        x_val, y_val, val_ids, val_groups = extract_dataset_embeddings(model, val_ds, args.embed_batch_size)
        x_test, y_test, test_ids, test_groups = extract_dataset_embeddings(model, test_ds, args.embed_batch_size)
        print(f"Precomputed embeddings in {time.time() - t_emb:.1f}s (dim={x_train.shape[1]})")
        train_loader = DataLoader(TensorDataset(x_train, y_train), batch_size=args.batch_size, shuffle=True)
        val_loader = None
        test_loader = None
    else:
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)
        val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)
        test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)

    total_steps = args.epochs * max(1, len(train_loader))
    scheduler = WarmupCosineSchedule(optimizer, warmup_steps=min(args.warmup_steps, total_steps), total_steps=total_steps)

    best_val_auroc = -1.0
    best_epoch = 0
    best_head_state = None
    patience_counter = 0
    start_time = time.time()

    print(f"\nTraining for up to {args.epochs} epochs (train={len(train_ds)}, val={len(val_ds)}, test={len(test_ds)})...")

    for epoch in range(1, args.epochs + 1):
        if args.precompute_embeddings:
            train_loss = train_epoch_cached(model.classifier, train_loader, criterion, optimizer, scheduler, device)
        else:
            train_loss = train_epoch_end_to_end(model, train_loader, criterion, optimizer, scheduler, device)

        if epoch % args.eval_every == 0 or epoch == 1 or epoch == args.epochs:
            if args.precompute_embeddings:
                val_metrics, _, _, _, _ = evaluate_cached(
                    model.classifier, x_val, y_val, val_ids, val_groups, criterion, device
                )
            else:
                val_metrics, _, _, _, _ = evaluate_end_to_end(model, val_loader, criterion, device)

            val_auroc = float(val_metrics["auroc"])
            val_loss = float(val_metrics["loss"])
            elapsed = time.time() - start_time
            print(
                f"  Epoch {epoch:3d}/{args.epochs} | "
                f"Train loss: {train_loss:.4f} | "
                f"Val loss: {val_loss:.4f} | "
                f"Val AUROC: {val_auroc:.4f} | "
                f"Val BalancedAcc: {val_metrics['balanced_acc']:.4f} | "
                f"LR: {optimizer.param_groups[0]['lr']:.2e} | "
                f"Time: {elapsed:.0f}s"
            )

            if val_auroc > best_val_auroc:
                best_val_auroc = val_auroc
                best_epoch = epoch
                patience_counter = 0
                best_head_state = copy.deepcopy(model.classifier.state_dict())
            else:
                patience_counter += 1
                if patience_counter >= args.patience:
                    print(f"  Early stopping at epoch {epoch} (best epoch: {best_epoch}, Val AUROC: {best_val_auroc:.4f})")
                    break

    if best_head_state is not None:
        model.classifier.load_state_dict(best_head_state)

    ckpt_name = "best_mlp_head.pt" if args.save_head_only else "best_model.pt"
    ckpt_path = args.output_dir / ckpt_name
    if args.save_head_only:
        head_sd = {f"classifier.{k}": v.cpu() for k, v in model.classifier.state_dict().items()}
        torch.save(head_sd, ckpt_path)
    else:
        torch.save(model.state_dict(), ckpt_path)
    print(f"\nSaved best checkpoint (epoch {best_epoch}) -> {ckpt_path}")

    if args.precompute_embeddings:
        test_metrics, test_ids, test_labels, test_scores, test_groups = evaluate_cached(
            model.classifier, x_test, y_test, test_ids, test_groups, criterion, device
        )
    else:
        test_metrics, test_ids, test_labels, test_scores, test_groups = evaluate_end_to_end(
            model, test_loader, criterion, device
        )

    print_metrics(test_metrics, "Test (best model)")

    records = [
        {"label": int(test_labels[i]), "score": float(test_scores[i]), "group": test_groups[i]}
        for i in range(len(test_labels))
    ]
    pg = per_group_metrics(records)
    print("Per-group Test FPR/FNR:")
    for group, m in sorted(pg.items()):
        if m["count"] > 0:
            print(f"  {group:25s}: count={m['count']:4d}  FPR={m['fpr']:.4f}  FNR={m['fnr']:.4f}")

    pred_path = args.output_dir / "test_predictions.csv"
    with pred_path.open("w", encoding="utf-8") as handle:
        handle.write("id,label,score,group\n")
        for i in range(len(test_ids)):
            handle.write(f"{test_ids[i]},{int(test_labels[i])},{test_scores[i]:.6f},{test_groups[i]}\n")

    summary = {
        "model_name": args.model_name,
        "embed_dim": model.embed_dim,
        "hidden_dim": args.hidden_dim,
        "hidden_dim_2": args.hidden_dim_2,
        "dropout": args.dropout,
        "seed": args.seed,
        "best_epoch": best_epoch,
        "best_val_auroc": best_val_auroc,
        "checkpoint": str(ckpt_path),
        "save_head_only": bool(args.save_head_only),
        "test_metrics": test_metrics,
        "per_group_metrics": pg,
    }
    (args.output_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Test predictions saved -> {pred_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
