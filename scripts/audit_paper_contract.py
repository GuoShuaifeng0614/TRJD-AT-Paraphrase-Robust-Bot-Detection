#!/usr/bin/env python
from pathlib import Path
import argparse, sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from trjdat.utils.config import load_yaml

EXPECTED={
    ("model","recent_post_window_k"):30,
    ("model","max_sequence_length"):128,
    ("model","hgat_layers"):2,
    ("model","hgat_attention_heads"):4,
    ("model","hgat_hidden_dim"):256,
    ("model","fusion_projection_dim"):256,
    ("model","classifier_hidden_dim"):128,
    ("model","user_behavioral_feature_dim"):11,
    ("training","fgm_epsilon"):1.0,
    ("training","adversarial_loss_weight"):1.0,
    ("training","seeds"):[42,123,2024],
    ("attack","tier2","candidate_count"):5,
    ("attack","tier2","top_p"):0.90,
    ("attack","tier2","temperature"):0.80,
    ("attack","tier2","jaccard_ceiling"):0.50,
    ("attack","tier3","vocabulary_size"):30,
}

def get(d,path):
    for k in path:d=d[k]
    return d

if __name__ == "__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("--config",required=True); a=ap.parse_args()
    cfg=load_yaml(a.config); bad=[]
    for path,val in EXPECTED.items():
        got=get(cfg,path)
        if got != val: bad.append((path,got,val))
    if bad:
        for path,got,val in bad: print("MISMATCH", ".".join(path), got, "!=", val)
        raise SystemExit(1)
    print(f"Paper contract OK: {len(EXPECTED)} critical values checked.")
