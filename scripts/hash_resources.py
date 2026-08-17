#!/usr/bin/env python
from __future__ import annotations
import argparse, hashlib
from pathlib import Path


def sha256(path: Path) -> str:
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):
            h.update(chunk)
    return h.hexdigest()

if __name__=='__main__':
    ap=argparse.ArgumentParser(description='Record immutable SHA-256 hashes for local experiment resources.')
    ap.add_argument('paths',nargs='+')
    a=ap.parse_args()
    for raw in a.paths:
        p=Path(raw)
        if p.is_file():
            print(f'{sha256(p)}  {p}')
        elif p.is_dir():
            for q in sorted(x for x in p.rglob('*') if x.is_file()):
                print(f'{sha256(q)}  {q}')
        else:
            print(f'MISSING  {p}')
