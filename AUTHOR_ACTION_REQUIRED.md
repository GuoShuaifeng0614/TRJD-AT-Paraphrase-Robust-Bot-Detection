# Author action required before calling this an archival reproduction

The package is safe to upload as a **paper-faithful reference implementation** now. Do not change that wording to “exact reproduction package” unless the following historical resources are recovered.

1. **Exact Tier-2 mT5-CP checkpoint** — the revised manuscript explicitly states that its immutable public identifier was not retained. If the local checkpoint still exists, record a SHA-256 hash and the exact loading instructions.
2. **Exact sentence-BERT-Chinese checkpoint** — the manuscript gives the model family but not an immutable identifier. Recover and hash it if possible.
3. **Exact 30-token Tier-3 BCC-derived vocabulary** — the manuscript prints only examples. Replace the demo file with the actual list if it exists in old scripts/logs.
4. **Weibo split random seed** — the manuscript specifies 70/10/20 stratification but not the split RNG seed. The reference config labels 42 as an implementation choice, not a historical fact.

Also review the manuscript issues listed in `docs/MANUSCRIPT_ALIGNMENT.md`, especially the fusion-dimension sentence, the Tier-1 `rho1=0%` typo, and the undefined “jieba-NER” wording.

## Dataset status after public-material verification

The supplied TwiBot-20 package is the official **public sample**, not the full labeled benchmark. The supplied TwiBot-22 package is the official **GitHub source repository**, not the full dataset. Do not use either package to claim manuscript performance reproduction.

When authorized full TwiBot-22 files become available, place them outside version control and run:

```bash
PYTHONPATH=src python scripts/validate_twibot22_full_release.py --dataset /path/to/Twibot-22
PYTHONPATH=src python scripts/summarize_twibot22_full_release.py --dataset /path/to/Twibot-22
```

Only after those checks should full MacBERT/HGAT training and attack evaluation be launched.
