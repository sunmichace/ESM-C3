"""Frozen ESM-2 encoder wrapper for ESM-C3."""

from __future__ import annotations

import re
from typing import Optional, Tuple

import torch
import torch.nn as nn


def has_encoder_weights(state_dict: dict[str, torch.Tensor]) -> bool:
    """Return True if a checkpoint state_dict contains bundled ESM-2 encoder weights."""
    return "encoder.model.embed_tokens.weight" in state_dict


def infer_esm2_arch_from_state_dict(state_dict: dict[str, torch.Tensor]) -> tuple[int, int, int]:
    """Infer (num_layers, embed_dim, attention_heads) from a full C3Classifier state_dict."""
    embed_dim = int(state_dict["encoder.model.embed_tokens.weight"].shape[1])
    layer_re = re.compile(r"^encoder\.model\.layers\.(\d+)\.")
    layer_ids = sorted(
        {int(match.group(1)) for key in state_dict for match in [layer_re.match(key)] if match}
    )
    if not layer_ids:
        raise ValueError("Could not infer ESM-2 layer count from checkpoint state_dict.")
    inv_freq = state_dict.get("encoder.model.layers.0.self_attn.rot_emb.inv_freq")
    if inv_freq is None:
        raise ValueError("Could not infer ESM-2 attention heads from checkpoint state_dict.")
    head_dim = int(inv_freq.shape[0]) * 2
    attention_heads = embed_dim // head_dim
    return max(layer_ids) + 1, embed_dim, attention_heads


def _strip_encoder_prefix(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    prefix = "encoder.model."
    return {key[len(prefix) :]: value for key, value in state_dict.items() if key.startswith(prefix)}


class ESM2Encoder(nn.Module):
    """Frozen ESM-2 encoder that outputs per-residue token representations."""

    def __init__(
        self,
        model_name: str = "esm2_t30_150M_UR50D",
        device: Optional[str] = None,
        checkpoint_state_dict: Optional[dict[str, torch.Tensor]] = None,
    ):
        super().__init__()
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device

        try:
            import esm
        except ImportError as exc:
            raise ImportError(
                "fair-esm is not installed. Install it with: pip install fair-esm"
            ) from exc

        if checkpoint_state_dict is not None and has_encoder_weights(checkpoint_state_dict):
            from esm.data import Alphabet
            from esm.model.esm2 import ESM2

            num_layers, embed_dim, attention_heads = infer_esm2_arch_from_state_dict(checkpoint_state_dict)
            self.alphabet = Alphabet.from_architecture("ESM-1b")
            self.model = ESM2(
                num_layers=num_layers,
                embed_dim=embed_dim,
                attention_heads=attention_heads,
                alphabet=self.alphabet,
                token_dropout=True,
            )
            self.model.load_state_dict(_strip_encoder_prefix(checkpoint_state_dict), strict=True)
        elif str(model_name).endswith(".pt"):
            # fair-esm local checkpoints include argparse.Namespace metadata; PyTorch 2.6+
            # defaults torch.load(..., weights_only=True), which rejects that metadata.
            original_torch_load = torch.load

            def _torch_load_compat(*args, **kwargs):
                kwargs.setdefault("weights_only", False)
                return original_torch_load(*args, **kwargs)

            torch.load = _torch_load_compat
            try:
                self.model, self.alphabet = esm.pretrained.load_model_and_alphabet(model_name)
            finally:
                torch.load = original_torch_load
        else:
            self.model, self.alphabet = esm.pretrained.load_model_and_alphabet(model_name)

        self.model = self.model.to(self.device)
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad = False

        self.batch_converter = self.alphabet.get_batch_converter()
        self.embed_dim = int(self.model.embed_dim)

    def train(self, mode: bool = True) -> "ESM2Encoder":
        """Keep the frozen ESM-2 backbone permanently in eval mode."""
        super().train(False)
        self.model.eval()
        return self

    def forward(self, sequences: list[str]) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute per-residue ESM-2 embeddings and non-padding mask.

        Args:
            sequences: List of uppercase amino acid strings.

        Returns:
            token_embeddings: (batch, seq_len_with_specials, embed_dim)
            attention_mask: (batch, seq_len_with_specials) with 1 for real tokens, 0 for padding
        """
        data = [(str(i), seq) for i, seq in enumerate(sequences)]
        _batch_labels, _batch_strs, batch_tokens = self.batch_converter(data)
        target_device = next(self.model.parameters()).device
        batch_tokens = batch_tokens.to(target_device)

        if batch_tokens.shape[1] > 1024:
            batch_tokens = batch_tokens[:, :1024]

        attention_mask = (batch_tokens != self.alphabet.padding_idx).float()

        with torch.no_grad():
            results = self.model(
                batch_tokens,
                repr_layers=[self.model.num_layers],
                return_contacts=False,
            )
        token_embeddings = results["representations"][self.model.num_layers]
        return token_embeddings, attention_mask
