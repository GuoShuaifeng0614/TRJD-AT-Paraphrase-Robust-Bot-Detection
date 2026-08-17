# Manuscript-to-code alignment

This document is intended to let an editor, reviewer, or future author trace a methodological statement to source code.

| Manuscript item | Paper specification | Repository implementation |
|---|---|---|
| Sec. 3.1 | Account-level binary detection; heterogeneous user/post graph; `publish` and `follow` plus reverse relations | `src/trjdat/data/graph.py` |
| Sec. 3.2 Eq. 1–2 | MacBERT `[CLS]` per post; masked mean over recent `K` posts | `src/trjdat/models/text.py` |
| Sec. 3.2 Eq. 3 | FGM perturbation on input embedding tensor, L2-normalized, `epsilon=1.0` | `src/trjdat/training/fgm.py` |
| Sec. 3.3 Eq. 4–5 | Two-layer relation-specific HGAT | `src/trjdat/models/hgat.py` |
| Sec. 3.3 | 11 behavioral user features | `src/trjdat/data/features.py` |
| Sec. 3.4 Eq. 6–7 | Element-wise text/relation gate | `src/trjdat/models/fusion.py` |
| Sec. 3.4 Eq. 8–9 | BCE + weighted adversarial loss | `src/trjdat/training/objective.py` |
| Sec. 4.2 | Tier-1 HowNet + MacBERT-MLM candidates; 0/5/10/15%; cosine >=0.85 | `src/trjdat/attacks/tier1.py` |
| Sec. 4.3 | Tier-2 mT5; 5 candidates; top-p .90; temp .80; cosine/Jaccard; Tier-1 fallback | `src/trjdat/attacks/tier2.py` |
| Sec. 4.4 | Tier-3 insertion; max 3 or 10% of tokens; LTP gap filtering; cosine >=0.90 | `src/trjdat/attacks/tier3.py` |
| Sec. 4.5 Eq. 10–11 | Delta-F1 and ASR at account level | `src/trjdat/utils/metrics.py` |
| Sec. 5.1–5.2 | cleaning, K=30, minimum 5 posts, Weibo 70/10/20 | `src/trjdat/data/preprocess.py` |
| Sec. 5.4 | AdamW, two learning rates, warmup/decay, early stopping, 3 seeds | `configs/paper_contract.yaml` and training utilities |
| TwiBot public-material checks | Official TwiBot-20 sample and TwiBot-22 repository are not substitutes for full benchmark data | `src/trjdat/data/twibot20.py`, `src/trjdat/data/twibot22.py`, `docs/OFFICIAL_SAMPLE_VERIFICATION.md` |

## Manuscript details that need author attention

The repository follows the manuscript as closely as possible, but the manuscript itself contains a few points that should be corrected or clarified in the next clean revision.

1. **Fusion dimension sentence vs Table 2.** Section 3.4 says `d = max(d_t, d_g)`, which would be 768 because `d_t=768` and `d_g=256`. Table 2, however, explicitly states a fusion projection dimension of **256**. The repository follows the explicit Table-2 value (`d=256`). The manuscript sentence should ideally be changed to: “Let both representations be projected to R^d, with d=256.”
2. **Tier-1 zero-budget typo.** Section 4.2 says that “for any rho1 = 0% we enforce a minimum of one substitution,” directly after saying 0% is a clean reference. The intended condition is evidently **rho1 > 0%**. The code implements 0% as no change and enforces at least one substitution only for positive budgets when an admissible token exists.
3. **Tier-1 reduced budget.** The manuscript's equation rendering around the reduced budget is ambiguous in the DOCX extraction; the surrounding wording implies a half-budget fallback. The code implements `rho1/2`, controlled by `reduced_budget_factor=0.5`.
4. **FGM wording.** A gradient is needed to construct the FGM direction. `src/trjdat/training/fgm.py` uses `torch.autograd.grad` to obtain the embedding gradient and then performs one optimizer update on the combined clean+adversarial objective. This preserves the paper's conceptual Eq. 3/9 distinction without pretending that perturbation generation requires no gradient computation.
5. **Unspecified immutable resources.** The manuscript does not identify the exact sentence-BERT-Chinese checkpoint, the historical mT5-CP checkpoint, or all 30 Tier-3 filler tokens. The repository refuses to invent those as historical facts.
6. **Tier-3 resampling maximum.** The manuscript says semantic-filter failures trigger resampling but does not state a maximum. The reference config exposes this as an implementation-level parameter and labels it accordingly.
7. **Weibo split RNG seed.** The 70/10/20 split is specified, but the split random seed is not. The reference config uses 42 as an explicitly labelled implementation choice; this should be replaced by the historical split seed if the authors can recover it.

These notes are not changes to the scientific claim; they are traceability safeguards against presenting an undocumented implementation choice as a manuscript fact.
8. **“jieba-NER” wording.** The manuscript names a “jieba-NER module,” but standard `jieba` provides segmentation/POS tagging rather than a canonical NER module. Tier 1 therefore operationalizes this phrase conservatively using `jieba.posseg` entity-like POS tags (`nr`, `ns`, `nt`, `nz`). If the historical experiment used a separate NER package or custom module, its name and version should replace this implementation choice and the manuscript should identify it explicitly.

## Verification backend note

The manuscript's reported environment uses PyTorch Geometric. The repository therefore retains `backend="pyg"` for intended full experiments. A second, pure-PyTorch `backend="reference"` follows the same four internal relation types and is used only for transparent small-scale execution checks on public sample material. Results from that backend with placeholder hash embeddings are explicitly marked non-scientific and are not used to support manuscript performance claims.
