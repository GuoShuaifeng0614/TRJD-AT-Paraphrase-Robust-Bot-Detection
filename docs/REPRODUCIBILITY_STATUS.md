# Reproducibility status

## Fully specified in the manuscript and implemented here

- TRJD-AT component structure and dimensions stated in Table 2;
- recent-post window `K=30` and maximum sequence length 128;
- 11 behavioral feature definitions;
- two graph relation families plus reverse message-passing relations;
- FGM epsilon and adversarial-loss weight;
- optimizer family, learning rates, weight decay, warmup fraction, epoch limit, patience, gradient clipping, batch sizes, and three seeds;
- Tier-1 candidate-source counts, budgets, cosine threshold and resampling count;
- Tier-2 candidate count, stochastic decoding values, filtering thresholds and fallback rule;
- Tier-3 insertion budgets, 10% cap, vocabulary size, parser family and semantic threshold;
- account-level Delta-F1 and ASR definitions.

## Verified public-material coverage

- Official TwiBot-20 public sample: parser, K-window normalization, neighbor-edge normalization, and dependency-light end-to-end architecture smoke path verified. The sample omits labels and therefore cannot support paper performance metrics.
- Official TwiBot-22 GitHub source tree: documented full-release schema and relation-name evidence audited. The source tree does not contain the full benchmark data.
- Machine-readable verification records are under `results/official_sample_verification_20260817/`.

## External/restricted resources expected by the paper

- Chinese Weibo Social Bot dataset (restricted by provider policy);
- TwiBot-22 official release;
- MacBERT and other third-party model weights;
- OpenHowNet lexical data;
- LTP model resources.

## Historical artifacts the revised manuscript says are unavailable or does not identify exactly

- immutable identifier/hash for the exact fine-tuned Tier-2 mT5-CP checkpoint;
- candidate-level Tier-2 filtering logs from the historical experiment;
- immutable identifier for the exact sentence-BERT-Chinese similarity checkpoint;
- complete historical 30-token Tier-3 BCC-derived insertion vocabulary (only examples are printed in the manuscript);
- Weibo split RNG seed;
- exact Tier-3 maximum semantic-resampling count.

The package therefore supports **method inspection and future reruns**, but it must not be described as a bit-for-bit archival reproduction of the original experiment state unless those historical resources are recovered.
