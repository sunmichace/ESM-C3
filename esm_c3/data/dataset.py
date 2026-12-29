"""PyTorch Dataset for C3 binary sequence classification."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Tuple

import torch
from torch.utils.data import Dataset


class C3SequenceDataset(Dataset):
    """Dataset loading sequences from CSV files with columns: id, sequence, label[, group]."""

    def __init__(self, csv_path: Path | str):
        self.entries: list[dict] = []
        with Path(csv_path).open("r", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                self.entries.append(
                    {
                        "id": str(row["id"]).strip(),
                        "sequence": str(row["sequence"]).strip().upper(),
                        "label": int(row["label"]),
                        "group": str(row.get("group") or ("c3_positive" if int(row["label"]) == 1 else "non_c3")),
                    }
                )

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, idx: int) -> Tuple[str, str, torch.Tensor, str]:
        entry = self.entries[idx]
        return (
            entry["id"],
            entry["sequence"],
            torch.tensor(entry["label"], dtype=torch.float32),
            entry["group"],
        )


def collate_fn(batch):
    """Collate batch of (id, sequence, label, group)."""
    ids = [item[0] for item in batch]
    sequences = [item[1] for item in batch]
    labels = torch.stack([item[2] for item in batch])
    groups = [item[3] for item in batch]
    return ids, sequences, labels, groups


def load_splits(split_dir: Path | str) -> Tuple[C3SequenceDataset, C3SequenceDataset, C3SequenceDataset]:
    """Load train/val/test CSV splits from split_dir."""
    root = Path(split_dir)
    train = C3SequenceDataset(root / "train.csv")
    val = C3SequenceDataset(root / "val.csv")
    test = C3SequenceDataset(root / "test.csv")
    print(f"Dataset loaded: train={len(train)}, val={len(val)}, test={len(test)}")
    return train, val, test
