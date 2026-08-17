#!/usr/bin/env python3
from __future__ import annotations
import argparse
import json
from trjdat.data.twibot22 import validate_twibot22_full_release


def main():
    ap = argparse.ArgumentParser(description="Check whether a directory contains the documented TwiBot-22 full-release files.")
    ap.add_argument("--dataset", required=True)
    args = ap.parse_args()
    present = validate_twibot22_full_release(args.dataset)
    out = {"files": present, "complete": all(present.values())}
    print(json.dumps(out, indent=2, sort_keys=True))
    raise SystemExit(0 if out["complete"] else 2)


if __name__ == "__main__":
    main()
