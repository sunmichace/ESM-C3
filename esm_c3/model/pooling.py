"""Protein-level pooling strategies for per-residue ESM-2 embeddings."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ProteinPooling(nn.Module):
    """Pool per-residue embeddings into a concatenated [mean; max; BOS] vector."""

    def __init__(self, embed_dim: int):
        super().__init__()
        self.embed_dim = embed_dim

    def forward(
        self,
        token_embeddings: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Pool token representations to a fixed protein vector.

        Args:
            token_embeddings: (batch, seq_len, embed_dim)
            attention_mask: (batch, seq_len), 1 for real tokens and 0 for padding

        Returns:
            (batch, embed_dim * 3) concatenated [mean; max; bos]
        """
        mask = attention_mask.unsqueeze(-1)
        masked_emb = token_embeddings * mask
        mean_pool = masked_emb.sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        max_pool = (masked_emb + (1.0 - mask) * (-1e10)).max(dim=1).values
        bos = token_embeddings[:, 0, :]
        return torch.cat([mean_pool, max_pool, bos], dim=-1)


class AttentionPooling(nn.Module):
    """Optional learnable attention-weighted pooling."""

    def __init__(self, embed_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        token_embeddings: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        mask = attention_mask.unsqueeze(-1)
        scores = self.attention(token_embeddings) + (1.0 - mask) * (-1e10)
        weights = F.softmax(scores, dim=1)
        return (weights * token_embeddings).sum(dim=1)
