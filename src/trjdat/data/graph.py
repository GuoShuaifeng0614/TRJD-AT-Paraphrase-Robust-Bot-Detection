from __future__ import annotations
import pandas as pd
import torch

RELATIONS = [
    ("user", "publish", "post"),
    ("post", "published_by", "user"),
    ("user", "follow", "user"),
    ("user", "followed_by", "user"),
]


def build_edge_index_dict(users: pd.DataFrame, posts: pd.DataFrame, follows: pd.DataFrame):
    """Build the four directed relations as plain PyTorch edge-index tensors.

    This representation is backend-neutral and is used by both the PyG implementation
    and the dependency-light reference HGAT used in public-sample smoke tests.
    """
    user_ids = [str(x) for x in users.user_id.tolist()]
    post_ids = [str(x) for x in posts.post_id.tolist()]
    u2i = {u: i for i, u in enumerate(user_ids)}
    p2i = {p: i for i, p in enumerate(post_ids)}

    pub_src, pub_dst = [], []
    if len(posts):
        for r in posts[["user_id", "post_id"]].itertuples(index=False):
            u, p = str(r.user_id), str(r.post_id)
            if u in u2i and p in p2i:
                pub_src.append(u2i[u])
                pub_dst.append(p2i[p])
    pub = torch.tensor([pub_src, pub_dst], dtype=torch.long)

    fs, fd = [], []
    if len(follows):
        for r in follows[["src_user_id", "dst_user_id"]].itertuples(index=False):
            s, d = str(r.src_user_id), str(r.dst_user_id)
            if s in u2i and d in u2i:
                fs.append(u2i[s])
                fd.append(u2i[d])
    fol = torch.tensor([fs, fd], dtype=torch.long)

    edges = {
        ("user", "publish", "post"): pub,
        ("post", "published_by", "user"): pub.flip(0),
        ("user", "follow", "user"): fol,
        ("user", "followed_by", "user"): fol.flip(0),
    }
    return edges, u2i, p2i


def build_heterodata(users: pd.DataFrame, posts: pd.DataFrame, follows: pd.DataFrame, user_features):
    """Build the PyTorch Geometric HeteroData object used by TRJD-AT."""
    try:
        from torch_geometric.data import HeteroData
    except ImportError as e:
        raise RuntimeError("torch-geometric is required for build_heterodata") from e

    edge_index_dict, u2i, p2i = build_edge_index_dict(users, posts, follows)
    data = HeteroData()
    data["user"].x = torch.as_tensor(user_features, dtype=torch.float32)
    data["user"].node_id = torch.arange(len(u2i))
    data["post"].node_id = torch.arange(len(p2i))
    for rel, edge_index in edge_index_dict.items():
        data[rel].edge_index = edge_index
    return data, u2i, p2i
