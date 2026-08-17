# TRJD-AT: Text–Relation Joint Modeling for Paraphrase-Robust Chinese Social Bot Detection

This repository accompanies the manuscript:

> **Text–relation joint modeling improves the robustness of Chinese social bot detection against paraphrasing attacks**  
> Shuaifeng Guo and Yunqian Zhou

The repository is a **paper-faithful reference implementation** of the method and evaluation protocol described in the revised manuscript. It is intentionally explicit about what is and is not archived. It does **not** claim to be a bit-for-bit snapshot of the historical experiment environment.

Version 2.1 additionally includes adapters and verification scripts tested against the official TwiBot-20 public sample and the official TwiBot-22 GitHub source tree. These checks validate data/schema handling and end-to-end tensor flow; they do **not** convert unlabeled/sample material into manuscript performance claims.

## What this repository implements

The code mirrors the manuscript's core protocol:

- Chinese MacBERT-base post encoding and masked mean pooling over the most recent `K=30` posts per user;
- a two-layer heterogeneous graph attention network over user–post publication and user–user follow relations, with reverse relations added for message passing;
- 11 behavioral user features described in Section 3.3;
- element-wise gated fusion of text and relational representations;
- a two-layer MLP classifier;
- FGM training with `epsilon=1.0` and adversarial-loss weight `lambda=1.0`;
- Tier 1 bounded synonym substitution using HowNet + MacBERT MLM candidates, semantic filtering, and the manuscript's budgets;
- Tier 2 sentence-level paraphrase rewriting with `N=5`, `top-p=0.90`, `temperature=0.80`, semantic/Jaccard filtering, and Tier-1 fallback;
- Tier 3 benign-token insertion with `k3 in {0,1,2,3}`, LTP-based syntactic admissibility, and semantic filtering;
- account-level clean macro-F1, attacked macro-F1, `Delta F1`, and attack success rate (ASR).

The implementation values in `configs/paper_contract.yaml` are transcribed from the manuscript. `docs/MANUSCRIPT_ALIGNMENT.md` maps the manuscript sections to source files and records the few places where the manuscript itself leaves an implementation detail unspecified or internally inconsistent.

## Important reproducibility boundary

The revised manuscript explicitly states that the immutable public identifier of the exact fine-tuned Tier-2 mT5 checkpoint was not retained, and that candidate-level filtering logs were not preserved. The manuscript also specifies a 30-token BCC-derived Tier-3 insertion vocabulary but does not list all 30 tokens. Those historical assets are therefore **not fabricated here**.

For that reason:

- Tier 2 requires the author to provide a local `mT5-CP` checkpoint path before a paper-faithful run can be generated.
- Tier 3 paper-faithful runs require a 30-line vocabulary file supplied by the author. The included demo vocabulary is labelled as a **demo only** and must not be described as the exact historical vocabulary.
- A sentence-embedding checkpoint compatible with `sentence-transformers` must be supplied through configuration because the manuscript names the model family as *sentence-BERT-Chinese* but does not give an immutable identifier.

The repository therefore distinguishes **paper-specified logic** from **historical resources that were not archived**. This is deliberate and is preferable to silently substituting a different model or vocabulary.

## Repository layout

```text
.
├── configs/
│   ├── paper_contract.yaml       # parameters stated in the manuscript
│   ├── weibo_reference.yaml      # reference run configuration
│   └── smoke.yaml                # lightweight smoke-test configuration
├── data/
│   ├── README.md                 # expected schemas and restricted-data note
│   └── sample/                   # synthetic toy data only
├── docs/
│   ├── MANUSCRIPT_ALIGNMENT.md   # manuscript-to-code traceability
│   ├── REPRODUCIBILITY_STATUS.md # archived vs missing resources
│   └── UPLOAD_CHECKLIST.md       # what to verify before replacing GitHub main
├── resources/
│   ├── tier3_fillers.demo.txt    # demo-only list, NOT historical experiment list
│   └── README.md
├── src/trjdat/
│   ├── attacks/                  # Tier 1/2/3 implementations
│   ├── data/                     # cleaning, behavioral features, graph construction
│   ├── models/                   # text encoder, HGAT, gate, classifier
│   ├── training/                 # FGM and training utilities
│   └── utils/                    # metrics, config, seed helpers
├── scripts/                      # command-line entry points
└── tests/                        # logic-level unit tests
```

## Graph backends

The paper environment uses PyTorch Geometric. `TwoLayerHGAT(..., backend="pyg")` remains the intended full-experiment backend. Version 2.1 also provides `backend="reference"`, a pure-PyTorch relation-specific attention implementation used for transparent small-scale verification when PyG is unavailable. It is not presented as a performance-optimized replacement for million-node training.

## Environment

The paper reports PyTorch 2.1, Transformers 4.35, and PyTorch Geometric 2.4. A compatible environment is specified in `requirements.txt`.

```bash
conda create -n trjd-at python=3.10 -y
conda activate trjd-at
pip install -r requirements.txt
```

OpenHowNet also requires its lexical data. After installation, download it following the official OpenHowNet instructions. LTP and transformer checkpoints may also require model downloads on first use.

## Quick validation without restricted data

The package includes logic-level unit tests and a dependency-light graph backend. They do **not** reproduce paper results.

```bash
pip install -r requirements-smoke.txt
pytest -q
python scripts/audit_paper_contract.py --config configs/paper_contract.yaml
```

The repository has also been tested against official public TwiBot materials. See `docs/OFFICIAL_SAMPLE_VERIFICATION.md` and the machine-readable outputs under `results/official_sample_verification_20260817/`. In the verification snapshot:

- the TwiBot-20 public sample contained 100 accounts and 17,372 tweet strings but no labels;
- `K=30` retained 2,770 listed tweet strings across the 100 sample accounts;
- normalized neighbor data produced 1,139 directed edges and 1,068 neighbor-only user IDs;
- a three-seed dependency-light architecture smoke test completed with finite outputs for seeds 42, 123, and 2024;
- the TwiBot-22 GitHub repository correctly documented the expected full-release schema but did not contain the full `label.csv` / `split.csv` / `edge.csv` / node JSON dataset files.

To rerun the public-material checks on separately downloaded official files:

```bash
PYTHONPATH=src python scripts/inspect_twibot20_sample.py --sample /path/to/TwiBot-20_sample.json
PYTHONPATH=src python scripts/inspect_twibot22_repository.py --repo /path/to/TwiBot-22-master
PYTHONPATH=src python scripts/run_twibot20_smoke.py --sample /path/to/TwiBot-20_sample.json --seed 42
```

## Paper-faithful resource validation

Before a serious rerun, edit `configs/weibo_reference.yaml` and supply:

1. authorized Weibo dataset paths;
2. a local MacBERT-base path or a resolvable checkpoint name;
3. the sentence-BERT-Chinese checkpoint used for semantic filtering;
4. the historical mT5-CP checkpoint, if it is still available to the authors;
5. the exact 30-token Tier-3 BCC-derived vocabulary, if it can be recovered.

Then run:

```bash
python scripts/validate_resources.py --config configs/weibo_reference.yaml --strict
```

The strict validator fails rather than silently substituting missing paper resources.

## Data availability

The Chinese Weibo Social Bot dataset is not redistributed here. The manuscript states that it must be requested from the original dataset authors under their academic-use policy. TwiBot-22 should be obtained from its official full release. The GitHub source repository alone is **not** the complete TwiBot-22 dataset.

The public TwiBot-20 sample is likewise not redistributed in this repository. Users should obtain it from the official TwiBot-20 repository and point the verification scripts to their local copy. The synthetic files under `data/sample/` contain no real users or posts.

## Reported results

`results/README.md` explains the status of manuscript result tables. The repository does not present newly generated values as if they were reproductions unless they were actually produced by the code and resources used in a rerun.

## Citation

See `CITATION.cff`. The manuscript is under peer review/revision; the repository intentionally does not claim a published journal citation before acceptance.

## License

Code in this repository is released under the MIT License. External datasets, model checkpoints, OpenHowNet resources, and third-party implementations remain subject to their original licenses and terms.
