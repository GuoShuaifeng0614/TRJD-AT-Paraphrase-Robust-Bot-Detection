#!/usr/bin/env python
from pathlib import Path
import argparse, sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from trjdat.utils.config import load_yaml


def unresolved(v): return v is None or (isinstance(v,str) and ("PATH_REQUIRED" in v or not v.strip()))

if __name__ == "__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("--config",required=True); ap.add_argument("--strict",action="store_true"); a=ap.parse_args()
    c=load_yaml(a.config); issues=[]
    checks=[
        ("MacBERT", c.get("model",{}).get("macbert_name_or_path")),
        ("Sentence-BERT-Chinese", c.get("semantic",{}).get("sentence_encoder_name_or_path")),
        ("mT5-CP", c.get("attacks",{}).get("tier2",{}).get("generator_name_or_path")),
        ("Tier-3 filler vocabulary", c.get("attacks",{}).get("tier3",{}).get("fillers_path")),
    ]
    for name,val in checks:
        if unresolved(val): issues.append(f"{name}: unresolved path/name")
        elif name == "Tier-3 filler vocabulary":
            p=Path(val)
            if not p.exists(): issues.append(f"{name}: file not found: {p}")
            else:
                n=len([x for x in p.read_text(encoding='utf-8').splitlines() if x.strip() and not x.startswith('#')])
                if n != 30: issues.append(f"{name}: expected 30 entries, found {n}")
    for key in ("users_csv","posts_csv","follows_csv","labels_csv"):
        v=c.get("data",{}).get(key)
        if unresolved(v) or not Path(v).exists(): issues.append(f"data.{key}: unresolved or missing")
    if issues:
        print("Resource validation issues:")
        for x in issues: print(" -",x)
        if a.strict: raise SystemExit(2)
    else: print("All configured paper-run resources are present.")
