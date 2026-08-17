from __future__ import annotations
import math
import re
from collections import Counter
import numpy as np
import pandas as pd

URL = re.compile(r"https?://\S+|www\.\S+", re.I)
MENTION = re.compile(r"@[\w\-\u4e00-\u9fff]+")
HASHTAG = re.compile(r"#[^#\s]+#|#[\w\-\u4e00-\u9fff]+")

FEATURE_NAMES = [
    "posting_frequency",
    "follower_following_ratio",
    "reposting_ratio",
    "url_ratio",
    "diurnal_activity_entropy",
    "mean_interpost_interval",
    "std_interpost_interval",
    "active_day_ratio_90d",
    "mention_ratio",
    "hashtag_ratio",
    "avg_post_length_chars",
]


def _entropy(hours: list[int]) -> float:
    if not hours:
        return 0.0
    c = Counter(hours)
    n = sum(c.values())
    p = np.array([v / n for v in c.values()], dtype=float)
    return float(-(p * np.log(p + 1e-12)).sum())


def build_behavioral_features(posts: pd.DataFrame, follows: pd.DataFrame, strict: bool = True) -> pd.DataFrame:
    if strict and "is_repost" not in posts.columns:
        raise ValueError("Strict paper mode requires posts.is_repost for the reposting-ratio feature")
    p = posts.copy()
    p["timestamp"] = pd.to_datetime(p["timestamp"], utc=True)
    if "is_repost" not in p.columns:
        p["is_repost"] = 0

    following = follows.groupby("src_user_id").size().to_dict()
    follower = follows.groupby("dst_user_id").size().to_dict()
    rows = []
    for uid, g in p.sort_values("timestamp").groupby("user_id"):
        g = g.sort_values("timestamp")
        ts = g["timestamp"].astype("int64").to_numpy() / 1e9
        span_days = max((ts[-1] - ts[0]) / 86400.0, 1.0) if len(ts) else 1.0
        intervals = np.diff(ts) if len(ts) > 1 else np.array([0.0])
        latest = g["timestamp"].max()
        cutoff = latest - pd.Timedelta(days=90)
        active_days = g.loc[g["timestamp"] >= cutoff, "timestamp"].dt.floor("D").nunique()
        texts = g["text"].fillna("").astype(str).tolist()
        n = max(len(g), 1)
        fo = float(follower.get(uid, 0))
        fi = float(following.get(uid, 0))
        ratio = fo / max(fi, 1.0)
        rows.append({
            "user_id": uid,
            "posting_frequency": len(g) / span_days,
            "follower_following_ratio": ratio,
            "reposting_ratio": float(g["is_repost"].astype(float).mean()),
            "url_ratio": sum(bool(URL.search(t)) for t in texts) / n,
            "diurnal_activity_entropy": _entropy(g["timestamp"].dt.hour.astype(int).tolist()),
            "mean_interpost_interval": float(np.mean(intervals)),
            "std_interpost_interval": float(np.std(intervals)),
            "active_day_ratio_90d": min(active_days / 90.0, 1.0),
            "mention_ratio": sum(bool(MENTION.search(t)) for t in texts) / n,
            "hashtag_ratio": sum(bool(HASHTAG.search(t)) for t in texts) / n,
            "avg_post_length_chars": float(np.mean([len(t) for t in texts])) if texts else 0.0,
        })
    return pd.DataFrame(rows, columns=["user_id"] + FEATURE_NAMES)
