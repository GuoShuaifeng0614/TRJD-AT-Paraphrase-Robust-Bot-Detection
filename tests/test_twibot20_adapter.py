from trjdat.data.twibot20 import normalize_twibot20_sample, summarize_twibot20_sample


def test_twibot20_normalization_preserves_neighbor_directions():
    data = [{
        "ID": "u1",
        "profile": {"followers_count": "10 ", "friends_count": "2 ", "statuses_count": "9 "},
        "tweet": ["a", "b"],
        "neighbor": {"following": ["u2"], "follower": ["u3"]},
        "domain": ["Politics"],
    }]
    users, posts, follows = normalize_twibot20_sample(data, recent_k=1)
    assert len(posts) == 1
    assert set(users.user_id) == {"u1", "u2", "u3"}
    assert set(map(tuple, follows[["src_user_id", "dst_user_id"]].to_numpy())) == {("u1", "u2"), ("u3", "u1")}
    summary = summarize_twibot20_sample(data, recent_k=30)
    assert summary["labels_present"] is False
    assert summary["scientific_metrics_available"] is False
