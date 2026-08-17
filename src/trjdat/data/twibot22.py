from __future__ import annotations

from pathlib import Path
from typing import Any
import re


EXPECTED_FULL_RELEASE_FILES = [
    "label.csv",
    "split.csv",
    "edge.csv",
    "user.json",
    "list.json",
    "hashtag.json",
] + [f"tweet_{i}.json" for i in range(9)]


def audit_twibot22_repository(repo_root: str | Path) -> dict[str, Any]:
    """Audit an official TwiBot-22 GitHub source tree without pretending it is the dataset.

    The GitHub repository documents the full-release schema but does not itself contain
    the full benchmark data. This function records what is actually present and extracts
    relation-name evidence from the repository's own utilities.
    """
    root = Path(repo_root)
    metadata = root / "descriptions" / "metadata.md"
    dataset_py = root / "src" / "utils" / "dataset.py"
    if not metadata.exists():
        raise FileNotFoundError(f"missing official metadata file: {metadata}")
    if not dataset_py.exists():
        raise FileNotFoundError(f"missing official dataset utility: {dataset_py}")

    metadata_text = metadata.read_text(encoding="utf-8", errors="replace")
    dataset_text = dataset_py.read_text(encoding="utf-8", errors="replace")

    schema_mentions = {
        name: (name in metadata_text or (name.startswith("tweet_") and "tweet_0.json" in metadata_text))
        for name in EXPECTED_FULL_RELEASE_FILES
    }
    present = {name: (root / name).exists() for name in EXPECTED_FULL_RELEASE_FILES}

    relation_evidence = set()
    for py in (root / "src").rglob("*.py"):
        try:
            text = py.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for rel in ("post", "follow", "friend", "following", "followers", "mentioned", "retweeted", "replied_to"):
            if re.search(rf"['\"]{re.escape(rel)}['\"]", text):
                relation_evidence.add(rel)

    py_files = list((root / "src").rglob("*.py")) if (root / "src").exists() else []
    return {
        "source": "official TwiBot-22 GitHub source repository",
        "is_full_dataset_release": all(present.values()),
        "full_release_files_present": present,
        "documented_full_release_files": schema_mentions,
        "documented_schema_statement_detected": all(
            token in metadata_text for token in ("label.csv", "split.csv", "edge.csv", "user.json", "tweet_0.json")
        ),
        "official_utility_reads_label_split_edge": all(
            token in dataset_text for token in ("label.csv", "split.csv", "edge.csv")
        ),
        "relation_names_seen_in_official_source": sorted(relation_evidence),
        "python_source_files_under_src": len(py_files),
        "scientific_metrics_available": False,
        "reason_metrics_unavailable": "The GitHub source repository does not include the full TwiBot-22 benchmark files.",
    }


def validate_twibot22_full_release(dataset_root: str | Path) -> dict[str, bool]:
    root = Path(dataset_root)
    return {name: (root / name).exists() for name in EXPECTED_FULL_RELEASE_FILES}


def load_twibot22_labels_and_splits(dataset_root: str | Path):
    """Load the official label/split tables and normalize labels to 0=human, 1=bot.

    This function requires a full release directory and never derives labels from
    profiles or source code.
    """
    import pandas as pd

    root = Path(dataset_root)
    labels = pd.read_csv(root / "label.csv", dtype={"id": str})
    splits = pd.read_csv(root / "split.csv", dtype={"id": str})
    if not {"id", "label"}.issubset(labels.columns):
        raise ValueError("label.csv must contain id,label")
    if not {"id", "split"}.issubset(splits.columns):
        raise ValueError("split.csv must contain id,split")
    label_map = {"human": 0, "bot": 1, 0: 0, 1: 1, "0": 0, "1": 1}
    unknown = sorted(set(labels["label"].astype(str)) - {"human", "bot", "0", "1"})
    if unknown:
        raise ValueError(f"unrecognized TwiBot-22 labels: {unknown[:10]}")
    labels = labels.copy()
    labels["label_binary"] = labels["label"].map(label_map)
    return labels, splits


def iter_twibot22_tweet_frames(dataset_root: str | Path):
    """Yield the documented `tweet_0.json` ... `tweet_8.json` as DataFrames."""
    import pandas as pd

    root = Path(dataset_root)
    for i in range(9):
        path = root / f"tweet_{i}.json"
        if not path.exists():
            raise FileNotFoundError(path)
        yield i, pd.read_json(path)


def load_twibot22_users(dataset_root: str | Path):
    import pandas as pd
    path = Path(dataset_root) / "user.json"
    return pd.read_json(path)


def twibot22_relation_counts(dataset_root: str | Path, chunksize: int = 1_000_000) -> dict[str, int]:
    """Count raw edge relation names in chunks so a full edge file need not fit RAM."""
    import pandas as pd
    from collections import Counter

    path = Path(dataset_root) / "edge.csv"
    counts: Counter[str] = Counter()
    for chunk in pd.read_csv(path, usecols=["relation"], chunksize=chunksize):
        counts.update(chunk["relation"].astype(str).tolist())
    return dict(sorted(counts.items()))


def load_twibot22_paper_edges(dataset_root: str | Path, chunksize: int = 1_000_000):
    """Load only raw `post` and `follow` relations used by the manuscript adapter.

    Raw TwiBot relation name `post` is normalized to the repository's internal
    user-to-post name `publish`. Raw `follow` remains `follow`. Other official relation
    types are deliberately excluded rather than silently folded into the paper graph.
    """
    import pandas as pd

    path = Path(dataset_root) / "edge.csv"
    pub_chunks = []
    follow_chunks = []
    for chunk in pd.read_csv(path, dtype=str, chunksize=chunksize):
        required = {"source_id", "target_id", "relation"}
        if not required.issubset(chunk.columns):
            raise ValueError("edge.csv must contain source_id,target_id,relation")
        pub = chunk.loc[chunk["relation"] == "post", ["source_id", "target_id"]]
        fol = chunk.loc[chunk["relation"] == "follow", ["source_id", "target_id"]]
        if len(pub):
            pub_chunks.append(pub)
        if len(fol):
            follow_chunks.append(fol)
    publications = pd.concat(pub_chunks, ignore_index=True) if pub_chunks else pd.DataFrame(columns=["source_id", "target_id"])
    follows = pd.concat(follow_chunks, ignore_index=True) if follow_chunks else pd.DataFrame(columns=["source_id", "target_id"])
    publications.columns = ["user_id", "post_id"]
    follows.columns = ["src_user_id", "dst_user_id"]
    return publications, follows
