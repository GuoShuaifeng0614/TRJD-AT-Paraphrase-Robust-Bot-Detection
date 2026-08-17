# Data schemas

This repository does not redistribute the Chinese Weibo Social Bot dataset. Use only data obtained under the original provider's academic-use terms.

The reference preprocessing code expects UTF-8 CSV files with the following fields.

## `users.csv`

Minimum required columns:

- `user_id`

Optional raw metadata columns can be retained; the 11 behavioral features are derived from posts and follow edges where possible.

## `posts.csv`

Required:

- `post_id`
- `user_id`
- `text`
- `timestamp` (ISO-8601 or pandas-parseable datetime)

Recommended for exact behavioral-feature construction:

- `is_repost` (`0/1`)

If `is_repost` is absent, the feature builder will raise in strict paper mode rather than fabricate a reposting ratio.

## `follows.csv`

- `src_user_id`
- `dst_user_id`

A row means that `src_user_id` follows `dst_user_id`.

## `labels.csv`

- `user_id`
- `label` (`0=human`, `1=bot`)

## Cleaning rules from the manuscript

- remove posts containing only URLs or emoji;
- remove posts with fewer than three content tokens;
- on Weibo, retain Chinese posts with `langid.py` confidence at least 0.90;
- remove accounts with fewer than five retained posts;
- use the most recent `K=30` posts per account for the text branch;
- keep the graph transductive across label splits; only training labels enter optimization.

The files under `data/sample/` are synthetic and are included only to exercise I/O and unit tests.

## Official TwiBot public materials

The repository contains adapters but does **not** redistribute TwiBot data.

### TwiBot-20 public sample

Download `TwiBot-20_sample.json` from the official TwiBot-20 repository and run:

```bash
PYTHONPATH=src python scripts/inspect_twibot20_sample.py --sample /path/to/TwiBot-20_sample.json
PYTHONPATH=src python scripts/run_twibot20_smoke.py --sample /path/to/TwiBot-20_sample.json
```

The public sample intentionally omits labels, so it is suitable for parser/graph/model-path checks but not for F1/AUC/ASR evaluation. Tweet strings do not carry per-tweet timestamps in that sample; the smoke path preserves the listed order and does not invent timestamps.

### TwiBot-22

The official GitHub source repository documents a full release with `label.csv`, `split.csv`, `edge.csv`, `user.json`, `list.json`, `hashtag.json`, and `tweet_0.json` through `tweet_8.json`. Check a candidate full-release directory with:

```bash
PYTHONPATH=src python scripts/validate_twibot22_full_release.py --dataset /path/to/Twibot-22
```

Do not treat the GitHub source-code snapshot itself as the full dataset.
