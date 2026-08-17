from __future__ import annotations
from dataclasses import dataclass
import re
import pandas as pd
import jieba
from sklearn.model_selection import train_test_split
from trjdat.utils.text import contains_only_url_or_emoji

CONTENT_RE = re.compile(r"[\u4e00-\u9fffA-Za-z0-9]")


def content_token_count(text: str) -> int:
    return sum(1 for t in jieba.lcut(str(text)) if CONTENT_RE.search(t))


def clean_weibo_posts(posts: pd.DataFrame, confidence_threshold: float = 0.90) -> pd.DataFrame:
    required = {"post_id", "user_id", "text", "timestamp"}
    missing = required - set(posts.columns)
    if missing:
        raise ValueError(f"posts.csv missing columns: {sorted(missing)}")
    df = posts.copy()
    df["text"] = df["text"].fillna("").astype(str)
    df = df[~df["text"].map(contains_only_url_or_emoji)]
    df = df[df["text"].map(content_token_count) >= 3]
    try:
        import langid
        def is_zh(x: str) -> bool:
            lang, conf = langid.classify(x)
            return lang == "zh" and conf >= confidence_threshold
        df = df[df["text"].map(is_zh)]
    except ImportError as e:
        raise RuntimeError("langid is required for the manuscript's Weibo language filter") from e
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce", utc=True)
    df = df.dropna(subset=["timestamp"])
    return df


def filter_accounts_by_post_count(posts: pd.DataFrame, labels: pd.DataFrame, min_posts: int = 5):
    counts = posts.groupby("user_id").size()
    keep = set(counts[counts >= min_posts].index)
    return posts[posts.user_id.isin(keep)].copy(), labels[labels.user_id.isin(keep)].copy()


def stratified_weibo_split(labels: pd.DataFrame, seed: int, train: float = 0.70, val: float = 0.10, test: float = 0.20):
    if abs(train + val + test - 1.0) > 1e-9:
        raise ValueError("split fractions must sum to 1")
    tr, temp = train_test_split(labels, test_size=val + test, stratify=labels["label"], random_state=seed)
    rel_test = test / (val + test)
    va, te = train_test_split(temp, test_size=rel_test, stratify=temp["label"], random_state=seed)
    return {"train": tr.reset_index(drop=True), "val": va.reset_index(drop=True), "test": te.reset_index(drop=True)}


def recent_post_windows(posts: pd.DataFrame, k: int = 30) -> dict[str, list[dict]]:
    out = {}
    for uid, g in posts.sort_values("timestamp").groupby("user_id"):
        rows = g.tail(k).to_dict("records")
        out[str(uid)] = rows
    return out
