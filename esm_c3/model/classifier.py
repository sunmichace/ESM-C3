"""MLP classification head and full ESM-C3 sequence classifier."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn

from esm_c3.config import (
    DROPOUT,
    ESM_EMBED_DIM,
    ESM_MODEL_NAME,
    HIDDEN_DIM,
    HIDDEN_DIM_2,
)
from esm_c3.model.encoder import ESM2Encoder, has_encoder_weights
from esm_c3.model.pooling import ProteinPooling


class MLPClassifier(nn.Module):
    """Binary MLP head operating on concatenated [mean; max; BOS] ESM-2 embeddings.

    Architecture:
        LayerNorm(3 * D) -> Linear(3 * D, 1024) -> GELU -> Dropout(0.2)
                         -> Linear(1024, 256) -> GELU -> Dropout(0.2)
                         -> Linear(256, 1)
    """

    def __init__(
        self,
        input_dim: int = ESM_EMBED_DIM * 3,
        hidden_dim: int = HIDDEN_DIM,
        hidden_dim_2: int = HIDDEN_DIM_2,
        dropout: float = DROPOUT,
    ):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim_2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim_2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute binary logits of shape (batch, 1)."""
        return self.net(x)


class C3Classifier(nn.Module):
    """Full ESM-C3 sequence classifier: frozen ESM-2 encoder + pooling + MLP head."""

    def __init__(
        self,
        model_name: str = ESM_MODEL_NAME,
        embed_dim: Optional[int] = ESM_EMBED_DIM,
        hidden_dim: int = HIDDEN_DIM,
        hidden_dim_2: int = HIDDEN_DIM_2,
        dropout: float = DROPOUT,
        device: str = "cpu",
        checkpoint_state_dict: Optional[dict[str, torch.Tensor]] = None,
    ):
        super().__init__()
        self.encoder = ESM2Encoder(
            model_name=model_name,
            device=device,
            checkpoint_state_dict=checkpoint_state_dict,
        )
        resolved_embed_dim = int(self.encoder.embed_dim)
        if embed_dim is not None and int(embed_dim) != resolved_embed_dim:
            resolved_embed_dim = int(self.encoder.embed_dim)
        self.embed_dim = resolved_embed_dim
        self.pooling = ProteinPooling(embed_dim=resolved_embed_dim)
        self.classifier = MLPClassifier(
            input_dim=resolved_embed_dim * 3,
            hidden_dim=hidden_dim,
            hidden_dim_2=hidden_dim_2,
            dropout=dropout,
        ).to(device)

    def train(self, mode: bool = True) -> "C3Classifier":
        """Toggle training mode for the MLP head while keeping ESM-2 frozen in eval mode."""
        super().train(mode)
        self.encoder.eval()
        return self

    def encode_pooled(self, sequences: list[str]) -> torch.Tensor:
        """Extract frozen [mean; max; BOS] protein embeddings."""
        token_embeddings, mask = self.encoder(sequences)
        return self.pooling(token_embeddings, mask)

    def forward(self, sequences: list[str]) -> torch.Tensor:
        """Compute C3 probability logits of shape (batch, 1)."""
        pooled = self.encode_pooled(sequences)
        return self.classifier(pooled)

    def predict_proba(self, sequences: list[str]) -> torch.Tensor:
        """Compute C3 probabilities P(C3 | sequence) of shape (batch, 1)."""
        return torch.sigmoid(self.forward(sequences))


def infer_head_dims(
    state_dict: dict[str, torch.Tensor],
    fallback_embed_dim: int = ESM_EMBED_DIM,
    fallback_hidden_dim: int = HIDDEN_DIM,
    fallback_hidden_dim_2: int = HIDDEN_DIM_2,
) -> tuple[int, int, int]:
    """Infer (embed_dim, hidden_dim, hidden_dim_2) from either a full or head-only state_dict."""
    if "encoder.model.embed_tokens.weight" in state_dict:
        embed_dim = int(state_dict["encoder.model.embed_tokens.weight"].shape[1])
    elif "classifier.net.0.weight" in state_dict:
        embed_dim = int(state_dict["classifier.net.0.weight"].shape[0]) // 3
    elif "net.0.weight" in state_dict:
        embed_dim = int(state_dict["net.0.weight"].shape[0]) // 3
    else:
        embed_dim = fallback_embed_dim

    w1 = state_dict.get("classifier.net.1.weight", state_dict.get("net.1.weight"))
    w4 = state_dict.get("classifier.net.4.weight", state_dict.get("net.4.weight"))
    hidden_dim = int(w1.shape[0]) if w1 is not None else fallback_hidden_dim
    hidden_dim_2 = int(w4.shape[0]) if w4 is not None else fallback_hidden_dim_2
    return embed_dim, hidden_dim, hidden_dim_2


def extract_classifier_state_dict(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Normalize a full or head-only state_dict to keys matching MLPClassifier ('net.*')."""
    if any(k.startswith("classifier.") for k in state_dict):
        prefix = "classifier."
        return {k[len(prefix) :]: v for k, v in state_dict.items() if k.startswith(prefix)}
    if any(k.startswith("net.") for k in state_dict):
        return {k: v for k, v in state_dict.items() if k.startswith("net.")}
    if any(k.startswith("0.") or k.startswith("1.") for k in state_dict):
        return {f"net.{k}": v for k, v in state_dict.items()}
    raise ValueError("Checkpoint does not contain recognizable MLP classifier weights.")


def load_c3_classifier(
    checkpoint_path: Path | str,
    model_name: str = ESM_MODEL_NAME,
    embed_dim: int = ESM_EMBED_DIM,
    hidden_dim: int = HIDDEN_DIM,
    hidden_dim_2: int = HIDDEN_DIM_2,
    dropout: float = DROPOUT,
    device: str = "cpu",
) -> C3Classifier:
    """Load C3Classifier from either a full checkpoint or a lightweight MLP head-only checkpoint."""
    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Missing checkpoint: {ckpt_path}")

    raw_ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    if isinstance(raw_ckpt, dict) and "state_dict" in raw_ckpt and isinstance(raw_ckpt["state_dict"], dict):
        state_dict = raw_ckpt["state_dict"]
    else:
        state_dict = raw_ckpt

    inferred_embed, inferred_h1, inferred_h2 = infer_head_dims(
        state_dict,
        fallback_embed_dim=embed_dim,
        fallback_hidden_dim=hidden_dim,
        fallback_hidden_dim_2=hidden_dim_2,
    )

    if has_encoder_weights(state_dict):
        model = C3Classifier(
            model_name=model_name,
            embed_dim=inferred_embed,
            hidden_dim=inferred_h1,
            hidden_dim_2=inferred_h2,
            dropout=dropout,
            device=device,
            checkpoint_state_dict=state_dict,
        )
        model.load_state_dict(state_dict, strict=True)
    else:
        model = C3Classifier(
            model_name=model_name,
            embed_dim=inferred_embed,
            hidden_dim=inferred_h1,
            hidden_dim_2=inferred_h2,
            dropout=dropout,
            device=device,
            checkpoint_state_dict=None,
        )
        head_sd = extract_classifier_state_dict(state_dict)
        model.classifier.load_state_dict(head_sd, strict=True)

    model.to(device)
    model.eval()
    return model
