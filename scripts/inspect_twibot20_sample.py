#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from trjdat.data.twibot20 import load_twibot20_sample, summarize_twibot20_sample


def main():
    ap = argparse.ArgumentParser(description="Audit the official public TwiBot-20 sample without inventing labels.")
    ap.add_argument("--sample", required=True, help="Path to TwiBot-20_sample.json")
    ap.add_argument("--recent-k", type=int, default=30)
    ap.add_argument("--output", default=None)
    args = ap.parse_args()

    path = Path(args.sample)
    data = load_twibot20_sample(path)
    out = summarize_twibot20_sample(data, recent_k=args.recent_k)
    out["input_filename"] = path.name
    out["input_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    text = json.dumps(out, ensure_ascii=False, indent=2, sort_keys=True)
    if args.output:
        Path(args.output).write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
