from __future__ import annotations
import torch
import torch.nn as nn


class MacBERTPostEncoder(nn.Module):
    """Eq. 1: contextualized [CLS] post representation.

    The model accepts either token IDs or pre-computed `inputs_embeds`; the latter is
    used by the FGM helper to perturb the input embedding tensor rather than silently
    modifying arbitrary model parameters.
    """
    def __init__(self, name_or_path: str):
        super().__init__()
        from transformers import AutoModel, AutoTokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(name_or_path, use_fast=True)
        self.encoder = AutoModel.from_pretrained(name_or_path)
        self.output_dim = int(self.encoder.config.hidden_size)

    def tokenize(self, texts: list[str], max_length: int = 128):
        return self.tokenizer(texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt")

    def input_embeddings(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.encoder.get_input_embeddings()(input_ids)

    def forward(self, attention_mask: torch.Tensor, input_ids: torch.Tensor | None = None, inputs_embeds: torch.Tensor | None = None):
        out = self.encoder(input_ids=input_ids, inputs_embeds=inputs_embeds, attention_mask=attention_mask, return_dict=True)
        return out.last_hidden_state[:, 0, :]


def masked_mean_post_pool(post_repr: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Eq. 2. `post_repr`: [B,K,D], `mask`: [B,K]."""
    w = mask.to(post_repr.dtype).unsqueeze(-1)
    denom = w.sum(dim=1).clamp_min(1.0)
    return (post_repr * w).sum(dim=1) / denom
