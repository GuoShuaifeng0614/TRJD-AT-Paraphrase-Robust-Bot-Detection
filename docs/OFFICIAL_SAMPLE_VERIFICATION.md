# Verification with official TwiBot public materials (2026-08-17)

This repository was tested against two official public materials supplied separately by the authors:

1. the public **TwiBot-20 GitHub sample** (`TwiBot-20_sample.json`); and
2. the official **TwiBot-22 GitHub source repository**.

Neither public package is the complete labeled benchmark used for manuscript performance tables. The verification below is therefore deliberately limited to data ingestion, schema checks, graph construction, and architecture tensor flow. It does **not** claim to reproduce manuscript F1/ASR values.

## TwiBot-20 public sample audit

The audited sample contains:

- 100 sample users;
- 99 users with at least one tweet;
- 17,372 tweet strings in total;
- mean 173.72 tweets/user and median 200;
- 89 users with at least 30 tweets;
- 2,770 tweet strings retained when the smoke path uses `K=30`;
- 62 users with a non-null neighbor object;
- 605 `following` entries and 534 `follower` entries;
- 1,139 deduplicated directed neighbor edges after normalizing direction;
- 32 directed edges whose endpoints are both among the 100 sample users;
- 1,068 neighbor-only external user IDs.

The sample does not contain labels, as stated by the official TwiBot-20 README. Accordingly, this repository does not calculate accuracy, F1, AUC, ASR, or any other scientific performance metric from the public sample.

The source sample SHA-256 used for the verification run was:

`28eaef799079c79257c8747a444434ddd539e04cf17dd556297a318fada11f8e`

## TwiBot-22 GitHub repository audit

The official repository documents a full-release layout containing `label.csv`, `split.csv`, `edge.csv`, `user.json`, `list.json`, `hashtag.json`, and `tweet_0.json` through `tweet_8.json`. The GitHub source tree supplied for this verification contains the documentation and baseline source code, but not those benchmark files.

The audit also confirms that the official source tree contains code handling relation names such as `post`, `follow`, `friend`, `following`, `followers`, `mentioned`, `retweeted`, and `replied_to`. TRJD-AT's internal graph names are normalized to `publish` and `follow`; the raw full-release relation distribution must be inspected before any full rerun rather than guessed from the source repository.

## Three-seed architecture smoke test

A dependency-light smoke test was executed for seeds `42`, `123`, and `2024` using the official TwiBot-20 public sample. The test path:

1. parses the official sample;
2. retains up to `K=30` listed tweet strings for each sample account;
3. normalizes user-to-post and user-to-user neighbor relations;
4. includes neighbor-only user IDs as graph nodes;
5. creates deterministic SHA-256-derived 768-dimensional vectors solely as placeholder tensor inputs;
6. runs two relation-specific heterogeneous attention layers using the pure-PyTorch reference backend;
7. runs the 256-dimensional element-wise gate and two-layer classifier.

All three runs completed with finite logits and finite gate values. The common graph sizes were:

- 1,168 user nodes including neighbor-only IDs;
- 2,770 post nodes;
- 2,770 publication edges;
- 1,139 directed follow/neighbor edges;
- 100 sample-account outputs of shape `[100]`;
- gate outputs of shape `[100, 256]`.

The placeholder embeddings are **not MacBERT embeddings**, the sample has **no labels**, and the resulting logits have **no scientific interpretation**. The test only establishes that the public-sample adapter and the model's tensor/data path execute end to end.

Machine-readable outputs are stored under `results/official_sample_verification_20260817/`.

## Re-running the checks

```bash
PYTHONPATH=src python scripts/inspect_twibot20_sample.py \
  --sample /path/to/TwiBot-20_sample.json

PYTHONPATH=src python scripts/inspect_twibot22_repository.py \
  --repo /path/to/TwiBot-22-master

PYTHONPATH=src python scripts/run_twibot20_smoke.py \
  --sample /path/to/TwiBot-20_sample.json \
  --seed 42
```

These checks are intentionally safe to run without restricted benchmark data or downloadable transformer checkpoints.
