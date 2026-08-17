#!/usr/bin/env python
from __future__ import annotations
from pathlib import Path
import argparse, sys
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from trjdat.utils.metrics import binary_metrics, delta_f1_pp, attack_success_rate

if __name__=='__main__':
    ap=argparse.ArgumentParser(description='Compute account-level clean/attack metrics using the manuscript definitions.')
    ap.add_argument('csv',help='columns: label, clean_prob, attacked_prob')
    ap.add_argument('--threshold',type=float,default=.5)
    a=ap.parse_args(); df=pd.read_csv(a.csv)
    clean=binary_metrics(df.label,df.clean_prob,a.threshold); attacked=binary_metrics(df.label,df.attacked_prob,a.threshold)
    cp=(df.clean_prob.to_numpy()>=a.threshold).astype(int); apred=(df.attacked_prob.to_numpy()>=a.threshold).astype(int)
    print('clean',clean); print('attacked',attacked)
    print('delta_f1_pp',delta_f1_pp(clean['macro_f1'],attacked['macro_f1']))
    print('asr',attack_success_rate(df.label,cp,apred))
