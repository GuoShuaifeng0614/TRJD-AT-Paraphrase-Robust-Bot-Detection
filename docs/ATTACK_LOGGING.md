# Attack logging for future reruns

The historical revision could not reconstruct the exact Tier-2 fallback numerator because candidate-level filtering logs had not been retained. The new CLI deliberately records one JSON object per attacked post.

For Tier 2, each log contains:

- the five generated candidate texts;
- semantic-similarity score of each candidate;
- jieba token-set Jaccard overlap;
- admissibility under the configured threshold;
- the selected candidate, if any;
- whether Tier-1 fallback was used;
- Tier-1 fallback metadata.

Future result releases should keep these logs with model/resource hashes so that fallback proportions and filtering decisions can be audited directly.
