#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from trjdat.data.graph import build_edge_index_dict
from trjdat.data.twibot20 import load_twibot20_sample, normalize_twibot20_sample
from trjdat.models.trjdat import TRJDATCore
from trjdat.utils.seed import set_seed


def hash_embedding(text: str, dim: int = 768) -> np.ndarray:
    """Deterministic non-semantic embedding used only to exercise tensor plumbing."""
    digest = hashlib.sha256(text.encode("utf-8", errors="replace")).digest()
    raw = np.resize(np.frombuffer(digest, dtype=np.uint8), dim).astype(np.float32)
    return (raw - 127.5) / 127.5


def main():
    ap = argparse.ArgumentParser(description="Dependency-light end-to-end TRJD-AT tensor smoke test on the public TwiBot-20 sample.")
    ap.add_argument("--sample", required=True)
    ap.add_argument("--recent-k", type=int, default=30)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output", default=None)
    args = ap.parse_args()

    set_seed(args.seed)
    data = load_twibot20_sample(args.sample)
    users, posts, follows = normalize_twibot20_sample(data, recent_k=args.recent_k)
    edge_index_dict, u2i, p2i = build_edge_index_dict(users, posts, follows)

    post_repr_np = np.stack([hash_embedding(t) for t in posts["text"].astype(str)], axis=0) if len(posts) else np.zeros((0, 768), dtype=np.float32)
    graph_post_repr = torch.from_numpy(post_repr_np)
    graph_user_features = torch.zeros((len(users), 11), dtype=torch.float32)

    sample_uids = [str(row["ID"]).strip() for row in data]
    b = len(sample_uids)
    timeline = torch.zeros((b, args.recent_k, 768), dtype=torch.float32)
    mask = torch.zeros((b, args.recent_k), dtype=torch.bool)
    by_user = {uid: g.sort_values("post_rank") for uid, g in posts.groupby("user_id")}
    post_vec = {str(pid): graph_post_repr[i] for pid, i in p2i.items()}
    for i, uid in enumerate(sample_uids):
        g = by_user.get(uid)
        if g is None:
            continue
        for j, row in enumerate(g.head(args.recent_k).itertuples(index=False)):
            timeline[i, j] = post_vec[str(row.post_id)]
            mask[i, j] = True

    seed_user_index = torch.tensor([u2i[uid] for uid in sample_uids], dtype=torch.long)
    model = TRJDATCore(
        text_dim=768,
        graph_dim=256,
        fusion_dim=256,
        heads=4,
        dropout=0.0,
        hgat_backend="reference",
    )
    model.eval()
    with torch.no_grad():
        logits, gate = model(
            timeline,
            mask,
            graph_post_repr,
            graph_user_features,
            edge_index_dict,
            seed_user_index,
        )

    logits_np = logits.cpu().numpy().astype(np.float32)
    gate_np = gate.cpu().numpy().astype(np.float32)
    fp = hashlib.sha256(logits_np.tobytes() + gate_np.tobytes()).hexdigest()
    out = {
        "test_type": "non-scientific architecture/data-pipeline smoke test",
        "input": "official TwiBot-20 public sample",
        "labels_used": False,
        "macbert_used": False,
        "embedding_for_smoke_only": "deterministic SHA-256-derived 768-D vectors; not semantic embeddings",
        "hgat_backend": "pure-PyTorch reference backend",
        "seed": args.seed,
        "recent_k": args.recent_k,
        "sample_accounts_scored": b,
        "graph_user_nodes_including_neighbor_only": len(users),
        "graph_post_nodes": len(posts),
        "publish_edges": int(edge_index_dict[("user", "publish", "post")].shape[1]),
        "follow_edges": int(edge_index_dict[("user", "follow", "user")].shape[1]),
        "timeline_nonpadding_posts": int(mask.sum().item()),
        "logit_shape": list(logits.shape),
        "gate_shape": list(gate.shape),
        "finite_logits": bool(torch.isfinite(logits).all().item()),
        "finite_gate": bool(torch.isfinite(gate).all().item()),
        "gate_min": float(gate_np.min()),
        "gate_max": float(gate_np.max()),
        "gate_mean": float(gate_np.mean()),
        "output_fingerprint_sha256": fp,
        "scientific_result": False,
        "interpretation": "Validates official-sample ingestion, K-window assembly, graph construction, two HGAT layers, gated fusion, and classifier tensor flow. It does not reproduce manuscript performance.",
    }
    text = json.dumps(out, ensure_ascii=False, indent=2, sort_keys=True)
    if args.output:
        Path(args.output).write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
