import pandas as pd
from trjdat.data.graph import build_edge_index_dict


def test_backend_neutral_graph_relations():
    users = pd.DataFrame({"user_id": ["u1", "u2"]})
    posts = pd.DataFrame({"post_id": ["p1"], "user_id": ["u1"]})
    follows = pd.DataFrame({"src_user_id": ["u1"], "dst_user_id": ["u2"]})
    edges, u2i, p2i = build_edge_index_dict(users, posts, follows)
    assert edges[("user", "publish", "post")].shape == (2, 1)
    assert edges[("post", "published_by", "user")].shape == (2, 1)
    assert edges[("user", "follow", "user")].shape == (2, 1)
    assert edges[("user", "followed_by", "user")].shape == (2, 1)
    assert u2i["u1"] == 0 and p2i["p1"] == 0
