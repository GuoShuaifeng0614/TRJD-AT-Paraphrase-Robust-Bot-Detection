#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from trjdat.data.twibot22 import audit_twibot22_repository


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description="Audit an official TwiBot-22 GitHub source tree and documented dataset schema.")
    ap.add_argument("--repo", required=True, help="Path to extracted TwiBot-22 repository root")
    ap.add_argument("--output", default=None)
    args = ap.parse_args()

    root = Path(args.repo)
    out = audit_twibot22_repository(root)
    out["metadata_sha256"] = sha256(root / "descriptions" / "metadata.md")
    out["official_dataset_utility_sha256"] = sha256(root / "src" / "utils" / "dataset.py")
    text = json.dumps(out, ensure_ascii=False, indent=2, sort_keys=True)
    if args.output:
        Path(args.output).write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
