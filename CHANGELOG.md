# Changelog

## 2.1.0 — 2026-08-17

- Added a loader/auditor for the official TwiBot-20 public sample without fabricating the intentionally omitted labels.
- Added a TwiBot-22 official-repository schema auditor and full-release file validator.
- Added backend-neutral graph edge construction and a pure-PyTorch reference HGAT backend for dependency-light verification.
- Executed three-seed end-to-end tensor-flow smoke tests on the official TwiBot-20 public sample and archived machine-readable verification outputs.
- Recorded that the supplied TwiBot-22 GitHub source tree documents but does not contain the full benchmark data.
- Added `requirements-smoke.txt` and public-material verification documentation.
- Expanded the unit-test suite from 5 to 9 passing tests.

## 2.0.0 — 2026-08-17

- Rebuilt repository around the current revised manuscript title and author list.
- Removed the obsolete Applied Sciences / anonymous citation text.
- Replaced simplified Tier-1 logic with the manuscript-specified HowNet + MacBERT-MLM candidate construction and semantic filter.
- Implemented Tier-2 five-candidate stochastic decoding, semantic/Jaccard admissibility, best-candidate selection, and Tier-1 fallback with candidate-level logs.
- Implemented Tier-3 30-token resource validation, LTP-based gap filtering, 10%/3-token cap, and semantic resampling.
- Added explicit manuscript-to-code traceability and resource-status documentation.
- Added FGM input-embedding perturbation helper matching Eq. 3 and account-level Delta-F1/ASR helpers matching Eqs. 10–11.
- Added strict validation that refuses to invent unavailable historical checkpoints/resources.
