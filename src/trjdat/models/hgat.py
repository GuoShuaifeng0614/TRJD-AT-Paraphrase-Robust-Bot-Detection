from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


RELATIONS = [
    ("user", "publish", "post"),
    ("post", "published_by", "user"),
    ("user", "follow", "user"),
    ("user", "followed_by", "user"),
]


def _relation_key(rel: tuple[str, str, str]) -> str:
    return "__".join(rel)


def _segment_softmax(scores: torch.Tensor, dst: torch.Tensor, n_dst: int) -> torch.Tensor:
    if scores.numel() == 0:
        return scores
    max_per = torch.full((n_dst,), -torch.inf, dtype=scores.dtype, device=scores.device)
    max_per.scatter_reduce_(0, dst, scores, reduce="amax", include_self=True)
    exp = torch.exp(scores - max_per[dst])
    denom = torch.zeros((n_dst,), dtype=scores.dtype, device=scores.device)
    denom.index_add_(0, dst, exp)
    return exp / denom[dst].clamp_min(1e-12)


class ReferenceHeteroGATLayer(nn.Module):
    """Dependency-light relation-specific heterogeneous attention layer.

    This is a direct PyTorch reference implementation for verification and small runs.
    It follows the manuscript's relation-specific transformation/attention idea and is
    intentionally not optimized for million-node training. The PyG backend remains the
    recommended full-scale backend.
    """

    def __init__(self, hidden: int = 256, dropout: float = 0.3):
        super().__init__()
        self.hidden = hidden
        self.dropout = float(dropout)
        self.src_lin = nn.ModuleDict({_relation_key(r): nn.Linear(hidden, hidden, bias=False) for r in RELATIONS})
        self.dst_lin = nn.ModuleDict({_relation_key(r): nn.Linear(hidden, hidden, bias=False) for r in RELATIONS})
        self.attn_src = nn.ParameterDict({_relation_key(r): nn.Parameter(torch.empty(hidden)) for r in RELATIONS})
        self.attn_dst = nn.ParameterDict({_relation_key(r): nn.Parameter(torch.empty(hidden)) for r in RELATIONS})
        self.reset_parameters()

    def reset_parameters(self):
        for module in list(self.src_lin.values()) + list(self.dst_lin.values()):
            nn.init.xavier_uniform_(module.weight)
        for p in list(self.attn_src.values()) + list(self.attn_dst.values()):
            nn.init.uniform_(p, -1.0 / math.sqrt(self.hidden), 1.0 / math.sqrt(self.hidden))

    def forward(self, x: dict[str, torch.Tensor], edge_index_dict: dict):
        out = {k: torch.zeros_like(v) for k, v in x.items()}
        for rel in RELATIONS:
            edge_index = edge_index_dict.get(rel)
            if edge_index is None or edge_index.numel() == 0:
                continue
            src_type, _, dst_type = rel
            key = _relation_key(rel)
            src_idx, dst_idx = edge_index[0], edge_index[1]
            hs_all = self.src_lin[key](x[src_type])
            hd_all = self.dst_lin[key](x[dst_type])
            hs = hs_all[src_idx]
            hd = hd_all[dst_idx]
            score = F.leaky_relu(
                (hs * self.attn_src[key]).sum(dim=-1) + (hd * self.attn_dst[key]).sum(dim=-1),
                negative_slope=0.2,
            )
            alpha = _segment_softmax(score, dst_idx, x[dst_type].shape[0])
            alpha = F.dropout(alpha, p=self.dropout, training=self.training)
            msg = hs * alpha.unsqueeze(-1)
            out[dst_type].index_add_(0, dst_idx, msg)
        return out


class TwoLayerHGAT(nn.Module):
    """Two-layer relation-specific heterogeneous graph attention encoder.

    ``backend='pyg'`` uses PyTorch Geometric and is intended for full experiments.
    ``backend='reference'`` is a pure-PyTorch implementation for transparent,
    dependency-light verification and small smoke tests.
    """

    def __init__(
        self,
        user_in: int = 11,
        post_in: int = 768,
        hidden: int = 256,
        heads: int = 4,
        dropout: float = 0.3,
        backend: str = "pyg",
    ):
        super().__init__()
        self.backend = backend
        self.user_proj = nn.Linear(user_in, hidden)
        self.post_proj = nn.Linear(post_in, hidden)
        self.act = nn.GELU()

        if backend == "pyg":
            try:
                from torch_geometric.nn import HeteroConv, GATConv
            except ImportError as e:
                raise RuntimeError(
                    "torch-geometric is required for backend='pyg'. "
                    "Use backend='reference' only for verification/small runs."
                ) from e

            def layer():
                convs = {}
                for r in RELATIONS:
                    convs[r] = GATConv(
                        (-1, -1), hidden, heads=heads, concat=False,
                        dropout=dropout, add_self_loops=False,
                    )
                return HeteroConv(convs, aggr="sum")

            self.layers = nn.ModuleList([layer(), layer()])
        elif backend == "reference":
            self.layers = nn.ModuleList([
                ReferenceHeteroGATLayer(hidden=hidden, dropout=dropout),
                ReferenceHeteroGATLayer(hidden=hidden, dropout=dropout),
            ])
        else:
            raise ValueError("backend must be 'pyg' or 'reference'")

    def forward(self, user_x, post_x, edge_index_dict):
        x = {"user": self.user_proj(user_x), "post": self.post_proj(post_x)}
        for conv in self.layers:
            x = conv(x, edge_index_dict)
            x = {k: self.act(v) for k, v in x.items()}
        return x["user"]
