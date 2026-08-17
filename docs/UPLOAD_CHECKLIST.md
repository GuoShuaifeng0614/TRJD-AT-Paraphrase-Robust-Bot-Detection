# GitHub replacement checklist

Before replacing the current public repository, verify the following.

- [ ] Replace the repository contents with this package's **contents**, not the outer ZIP directory.
- [ ] Remove the old README citation that named a different manuscript title or journal.
- [ ] Do not claim the manuscript is published until it is accepted.
- [ ] If the exact historical Tier-2 checkpoint exists locally, add its hash/path instructions without uploading restricted weights unless redistribution is permitted.
- [ ] If the exact 30-token Tier-3 vocabulary can be recovered, add it as `resources/tier3_fillers_30.txt` and update `configs/weibo_reference.yaml`.
- [ ] If the historical sentence-BERT-Chinese checkpoint can be identified, replace the `PATH_REQUIRED` value and record its immutable revision/hash.
- [ ] If the historical Weibo split seed can be recovered, replace the labelled implementation choice.
- [ ] Run `pytest -q` (v2.1 currently has 9 unit tests).
- [ ] Run `python scripts/audit_paper_contract.py --config configs/paper_contract.yaml` (16 critical values).
- [ ] Run `python scripts/validate_resources.py --config configs/weibo_reference.yaml --strict` after supplying private paths.
- [ ] Do not upload raw Weibo data, private tokens, API keys, or model checkpoints whose licenses prohibit redistribution.
- [ ] Create a GitHub release/tag after the revised package is stable, so the manuscript can later point to an immutable release if desired.

## Public TwiBot verification before upload

- [ ] Keep `docs/OFFICIAL_SAMPLE_VERIFICATION.md` and `results/official_sample_verification_20260817/`; they document real checks without overstating them as performance reproduction.
- [ ] Do not upload the TwiBot-20/TwiBot-22 ZIP files into this repository unless their licenses/terms explicitly permit redistribution.
- [ ] When full TwiBot-22 data are obtained, run `scripts/validate_twibot22_full_release.py` before any training job.
- [ ] Do not calculate or publish performance metrics from the current TwiBot-20 public sample because it has no labels.
