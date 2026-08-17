# Baseline protocol from the manuscript

The revised manuscript compares TRJD-AT with eight baselines. This repository does not vendor third-party repositories or pretend that reimplementations are official code.

## Group A — text-only

1. **MacBERT + MLP** — same MacBERT-base textual backbone as TRJD-AT, followed by a two-layer MLP; no graph and no adversarial training.
2. **RoBERTa-wwm-ext + MLP** — Chinese RoBERTa-wwm-ext-base with the same MLP setup.
3. **BERT-Weibo-Rumor** — domain-adapted Weibo language model with a bot/human classification head; described in the manuscript as an in-house adaptation of Ref. 42.

## Group B — relation-aware graph baselines

4. **BotRGCN** — official implementation used as the starting point; user features replaced by the manuscript's 11-dimensional behavioral vector and post nodes initialized by MacBERT [CLS] representations.
5. **RGT** — official implementation used as the starting point with the same feature initialization.

## Group C — fusion

6. **BotMoE** — official implementation used as the starting point; adapted to the same user-feature vector.
7. **DABot** — reimplemented from the paper and retrained on the Weibo split.
8. **TRJD-AT w/o AT** — the proposed architecture with FGM removed.

The manuscript states that all methods share the optimization protocol in Section 5.4 and that model-specific architectural hyperparameters follow the original authors where applicable. Because third-party code evolves and has independent licenses, a future archival release should record exact commit hashes rather than copying external source trees into this repository without attribution.
