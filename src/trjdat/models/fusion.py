from __future__ import annotations
import torch
import torch.nn as nn


class GatedFusion(nn.Module):
    """Eqs. 6–7: element-wise per-account gate."""
    def __init__(self, text_dim: int = 768, graph_dim: int = 256, fusion_dim: int = 256):
        super().__init__()
        self.text_proj = nn.Linear(text_dim, fusion_dim)
        self.graph_proj = nn.Linear(graph_dim, fusion_dim)
        self.gate = nn.Linear(2 * fusion_dim, fusion_dim)

    def forward(self, h_text: torch.Tensor, h_graph: torch.Tensor):
        t = self.text_proj(h_text)
        g = self.graph_proj(h_graph)
        gate = torch.sigmoid(self.gate(torch.cat([t, g], dim=-1)))
        fused = gate * t + (1.0 - gate) * g
        return fused, gate
