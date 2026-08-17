# Official-public-material verification outputs

These JSON files were generated from the official TwiBot-20 public sample and the official TwiBot-22 GitHub source repository on 2026-08-17.

They are **verification artifacts, not manuscript performance results**.

- `twibot20_sample_audit.json`: sample counts, neighbor normalization, and label-availability status.
- `twibot22_repository_audit.json`: documented full-release schema versus files actually present in the GitHub source tree.
- `twibot20_architecture_smoke_seed42.json`, `...seed123.json`, `...seed2024.json`: dependency-light end-to-end tensor-flow runs.
- `twibot20_three_seed_smoke_summary.json`: compact summary of the three smoke runs.
- `input_archive_checksums.json`: SHA-256 values for the two separately supplied GitHub ZIP snapshots used for this verification.

The TwiBot-20 sample omits labels, and the TwiBot-22 GitHub repository is not the full dataset. Therefore no accuracy/F1/AUC/ASR result is reported here.
