#!/usr/bin/env python
from __future__ import annotations
import argparse, json
import pandas as pd

if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('csv'); a=ap.parse_args()
    df=pd.read_csv(a.csv)
    if 'attack_log' not in df:
        raise SystemExit('CSV must contain attack_log')
    logs=[json.loads(x) for x in df['attack_log'].dropna()]
    if not logs:
        raise SystemExit('No logs found')
    fb=[bool(x.get('fallback',False)) for x in logs if 'fallback' in x]
    if fb:
        print(f'Tier-2 fallback count: {sum(fb)}/{len(fb)} ({sum(fb)/len(fb):.4%})')
    accepted=[x.get('accepted') for x in logs if 'accepted' in x]
    if accepted:
        print(f'Accepted after semantic filtering: {sum(bool(x) for x in accepted)}/{len(accepted)}')
