# External and historical resources

A credible reproducibility package must not silently invent resources that the manuscript says were not archived.

## Required for paper-faithful attack generation

### Sentence-BERT-Chinese
The manuscript specifies a Chinese sentence-BERT encoder for cosine-similarity filtering but does not give an immutable checkpoint identifier. Supply the actual checkpoint used if it can be recovered.

### Tier-2 `mT5-CP`
The revised manuscript explicitly states that the immutable public identifier of the exact fine-tuned checkpoint was not retained. The repository therefore has no fake default checkpoint. Point the config to the historical local checkpoint if it still exists.

### Tier-3 30-token BCC vocabulary
The manuscript says that `V_ins` contains 30 high-frequency Chinese discourse markers and neutral adverbs drawn from the BCC frequency list, and gives examples such as `其实`, `然后`, `这个`, `那么`, and `大概`, but does not enumerate the complete list. `tier3_fillers.demo.txt` is a **demo-only reconstructed list** for code tests. It is not represented as the historical experiment resource.

For a strict paper run, provide a separate 30-line file and set `fillers_path` to it.
