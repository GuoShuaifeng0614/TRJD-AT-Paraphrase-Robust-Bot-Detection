#!/usr/bin/env python3
from __future__ import annotations
import argparse
import json
from pathlib import Path
import pandas as pd

from trjdat.data.twibot22 import (
    validate_twibot22_full_release,
    load_twibot22_labels_and_splits,
    twibot22_relation_counts,
)


def main():
    ap = argparse.ArgumentParser(description="Summarize a locally authorized TwiBot-22 full release before training.")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--output", default=None)
    ap.add_argument("--skip-edge-counts", action="store_true")
    args = ap.parse_args()
    root = Path(args.dataset)
    present = validate_twibot22_full_release(root)
    if not all(present.values()):
        missing = [k for k, v in present.items() if not v]
        raise SystemExit(f"incomplete TwiBot-22 release; missing: {missing}")
    labels, splits = load_twibot22_labels_and_splits(root)
    merged = labels.merge(splits, on="id", how="outer", indicator=True)
    out = {
        "complete_documented_file_set": True,
        "labeled_users": int(len(labels)),
        "label_counts": {str(k): int(v) for k, v in labels["label"].value_counts(dropna=False).to_dict().items()},
        "split_rows": int(len(splits)),
        "split_counts": {str(k): int(v) for k, v in splits["split"].value_counts(dropna=False).to_dict().items()},
        "label_split_merge_status": {str(k): int(v) for k, v in merged["_merge"].value_counts().to_dict().items()},
    }
    if not args.skip_edge_counts:
        out["edge_relation_counts"] = twibot22_relation_counts(root)
    text = json.dumps(out, indent=2, sort_keys=True)
    if args.output:
        Path(args.output).write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
