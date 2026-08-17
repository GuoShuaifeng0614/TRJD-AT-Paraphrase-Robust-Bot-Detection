from __future__ import annotations
import torch.nn as nn
from .text import masked_mean_post_pool
from .hgat import TwoLayerHGAT
from .fusion import GatedFusion
from .classifier import TwoLayerMLP


class TRJDATCore(nn.Module):
    """Core fusion/classification network once post representations are available.

    The separation from the transformer encoder makes the graph/text logic testable and
    permits callers to construct FGM on the input embedding tensor exactly as described
    in the manuscript.
    """
    def __init__(self, text_dim=768, graph_dim=256, fusion_dim=256, heads=4, dropout=0.3, hgat_backend="pyg"):
        super().__init__()
        self.hgat = TwoLayerHGAT(user_in=11, post_in=text_dim, hidden=graph_dim, heads=heads, dropout=dropout, backend=hgat_backend)
        self.fusion = GatedFusion(text_dim=text_dim, graph_dim=graph_dim, fusion_dim=fusion_dim)
        self.classifier = TwoLayerMLP(fusion_dim, 128, dropout)

    def forward(self, timeline_post_repr, timeline_mask, graph_post_repr, graph_user_features, edge_index_dict, seed_user_index):
        h_text = masked_mean_post_pool(timeline_post_repr, timeline_mask)
        all_h_graph = self.hgat(graph_user_features, graph_post_repr, edge_index_dict)
        h_graph = all_h_graph[seed_user_index]
        fused, gate = self.fusion(h_text, h_graph)
        return self.classifier(fused), gate
