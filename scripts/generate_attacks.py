#!/usr/bin/env python
"""Generate attack text while preserving candidate-level logs for new reruns.

This CLI intentionally requires explicit external resource paths. It never silently
selects a substitute Tier-2 generator or semantic encoder.
"""
from pathlib import Path
import argparse, json, sys, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from trjdat.utils.config import load_yaml
from trjdat.attacks.semantic import SemanticSimilarity
from trjdat.attacks.tier1 import HowNetCandidates, MacBERTMLMCandidates, Tier1SynonymAttack
from trjdat.attacks.tier2 import MT5Paraphraser, Tier2ParaphraseAttack
from trjdat.attacks.tier3 import LTPGapFilter, load_fillers, Tier3InsertionAttack


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--config',required=True); ap.add_argument('--input',required=True); ap.add_argument('--output',required=True); ap.add_argument('--tier',type=int,choices=[1,2,3],required=True); ap.add_argument('--strength',type=float,required=True)
    a=ap.parse_args(); c=load_yaml(a.config)
    df=pd.read_csv(a.input); sem=SemanticSimilarity(c['semantic']['sentence_encoder_name_or_path'])
    t1cfg=c['attacks']['tier1']; h=HowNetCandidates(t1cfg['hownet_top_k']); m=MacBERTMLMCandidates(c['model']['macbert_name_or_path'],t1cfg['mlm_top_k'])
    t1=Tier1SynonymAttack(h,m,sem,t1cfg['semantic_threshold'],t1cfg['max_resampling_attempts'],t1cfg['reduced_budget_factor'],c.get('seed',42))
    if a.tier==1: attack=lambda x:t1.attack(x,a.strength)
    elif a.tier==2:
        q=c['attacks']['tier2']; gen=MT5Paraphraser(q['generator_name_or_path']); t2=Tier2ParaphraseAttack(gen,sem,t1,q['candidate_count'],q['top_p'],q['temperature'],a.strength,q['jaccard_ceiling'],q['fallback_tier1_budget'],q.get('max_new_tokens',128)); attack=t2.attack
    else:
        q=c['attacks']['tier3']; fillers=load_fillers(q['fillers_path'],30); gap=LTPGapFilter(q.get('ltp_model','LTP/small'),q.get('blocked_dependency_labels',["DE","POB","CMP"])); t3=Tier3InsertionAttack(fillers,gap,sem,q['semantic_threshold'],q['max_fraction'],q.get('max_resampling_attempts',10),c.get('seed',42)); attack=lambda x:t3.attack(x,int(a.strength))
    attacked=[]; logs=[]
    for text in df['text'].fillna('').astype(str):
        out,meta=attack(text); attacked.append(out); logs.append(json.dumps(meta,ensure_ascii=False))
    df['attacked_text']=attacked; df['attack_log']=logs
    Path(a.output).parent.mkdir(parents=True,exist_ok=True); df.to_csv(a.output,index=False)

if __name__=='__main__': main()
