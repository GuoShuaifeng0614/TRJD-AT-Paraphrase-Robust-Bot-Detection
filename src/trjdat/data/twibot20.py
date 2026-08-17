from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd


def load_twibot20_sample(path: str | Path) -> list[dict[str, Any]]:
    """Load the official TwiBot-20 sample JSON.

    The public sample intentionally omits ground-truth labels. This loader therefore
    never fabricates labels and is intended for schema/data-pipeline verification only.
    """
    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("TwiBot-20 sample must be a JSON list")
    required = {"ID", "profile", "tweet", "neighbor", "domain"}
    for i, row in enumerate(data):
        missing = required - set(row)
        if missing:
            raise ValueError(f"row {i} missing keys: {sorted(missing)}")
    return data


def normalize_twibot20_sample(
    data: list[dict[str, Any]],
    recent_k: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Normalize the official sample into user/post/follow tables.

    Tweet strings in the public sample do not include timestamps. We retain their
    listed order and expose ``post_rank`` rather than inventing timestamps. When
    ``recent_k`` is set, the first K listed tweets are retained for smoke testing;
    this is a transport/shape test, not a claim about chronological reconstruction.
    """
    users: list[dict[str, Any]] = []
    posts: list[dict[str, Any]] = []
    follows: list[dict[str, Any]] = []

    for row in data:
        uid = str(row["ID"]).strip()
        profile = row.get("profile") or {}
        domains = row.get("domain") or []
        users.append(
            {
                "user_id": uid,
                "is_sample_user": True,
                "domain": "|".join(map(str, domains)),
                "followers_count": _as_int(profile.get("followers_count")),
                "following_count": _as_int(profile.get("friends_count")),
                "statuses_count": _as_int(profile.get("statuses_count")),
            }
        )

        tweets = list(row.get("tweet") or [])
        if recent_k is not None:
            tweets = tweets[: int(recent_k)]
        for rank, text in enumerate(tweets):
            posts.append(
                {
                    "post_id": f"tw20:{uid}:p{rank}",
                    "user_id": uid,
                    "post_rank": rank,
                    "text": str(text),
                }
            )

        neighbor = row.get("neighbor") or {}
        # In TwiBot-20, `following` are accounts this user follows.
        for dst in neighbor.get("following") or []:
            follows.append(
                {
                    "src_user_id": uid,
                    "dst_user_id": str(dst).strip(),
                    "source_field": "following",
                }
            )
        # `follower` are accounts that follow this user.
        for src in neighbor.get("follower") or []:
            follows.append(
                {
                    "src_user_id": str(src).strip(),
                    "dst_user_id": uid,
                    "source_field": "follower",
                }
            )

    users_df = pd.DataFrame(users).drop_duplicates(subset=["user_id"], keep="first")
    posts_df = pd.DataFrame(posts)
    follows_df = pd.DataFrame(follows).drop_duplicates(subset=["src_user_id", "dst_user_id"])

    # Add neighbor-only user IDs so a graph smoke test can preserve the provided edges.
    if not follows_df.empty:
        known = set(users_df["user_id"].astype(str))
        all_neighbor_ids = set(follows_df["src_user_id"].astype(str)) | set(follows_df["dst_user_id"].astype(str))
        extra = sorted(all_neighbor_ids - known)
        if extra:
            extra_df = pd.DataFrame(
                {
                    "user_id": extra,
                    "is_sample_user": False,
                    "domain": "",
                    "followers_count": 0,
                    "following_count": 0,
                    "statuses_count": 0,
                }
            )
            users_df = pd.concat([users_df, extra_df], ignore_index=True)

    return users_df, posts_df, follows_df


def summarize_twibot20_sample(data: list[dict[str, Any]], recent_k: int = 30) -> dict[str, Any]:
    sample_ids = {str(row["ID"]).strip() for row in data}
    tweet_counts = [len(row.get("tweet") or []) for row in data]
    following_raw = 0
    follower_raw = 0
    edges: set[tuple[str, str]] = set()
    users_with_neighbor = 0

    for row in data:
        uid = str(row["ID"]).strip()
        neighbor = row.get("neighbor") or {}
        if neighbor:
            users_with_neighbor += 1
        for dst in neighbor.get("following") or []:
            following_raw += 1
            edges.add((uid, str(dst).strip()))
        for src in neighbor.get("follower") or []:
            follower_raw += 1
            edges.add((str(src).strip(), uid))

    internal_edges = sum(1 for s, d in edges if s in sample_ids and d in sample_ids)
    external_ids = {x for e in edges for x in e if x not in sample_ids}
    domains = sorted({str(d) for row in data for d in (row.get("domain") or [])})

    sorted_counts = sorted(tweet_counts)
    n = len(sorted_counts)
    median = 0.0 if n == 0 else (
        float(sorted_counts[n // 2]) if n % 2 else (sorted_counts[n // 2 - 1] + sorted_counts[n // 2]) / 2.0
    )

    return {
        "source": "official TwiBot-20 public sample",
        "labels_present": any("label" in row for row in data),
        "sample_users": len(data),
        "users_with_tweets": sum(c > 0 for c in tweet_counts),
        "total_tweets": sum(tweet_counts),
        "tweet_count_mean": (sum(tweet_counts) / len(tweet_counts)) if tweet_counts else 0.0,
        "tweet_count_median": median,
        "tweet_count_min": min(tweet_counts) if tweet_counts else 0,
        "tweet_count_max": max(tweet_counts) if tweet_counts else 0,
        "users_with_at_least_recent_k": sum(c >= recent_k for c in tweet_counts),
        "tweets_retained_at_recent_k": sum(min(c, recent_k) for c in tweet_counts),
        "recent_k": int(recent_k),
        "users_with_neighbor_object": users_with_neighbor,
        "raw_following_entries": following_raw,
        "raw_follower_entries": follower_raw,
        "deduplicated_directed_neighbor_edges": len(edges),
        "directed_edges_between_sample_users": internal_edges,
        "neighbor_only_external_user_ids": len(external_ids),
        "domains_as_spelled_in_sample": domains,
        "scientific_metrics_available": False,
        "reason_metrics_unavailable": "The official public sample omits labels.",
    }


def _as_int(value: Any) -> int:
    if value is None:
        return 0
    text = str(value).strip()
    try:
        return int(float(text))
    except (TypeError, ValueError):
        return 0
