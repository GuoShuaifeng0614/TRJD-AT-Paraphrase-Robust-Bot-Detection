from pathlib import Path
import pandas as pd
from trjdat.data.twibot22 import load_twibot22_labels_and_splits, load_twibot22_paper_edges


def test_twibot22_paper_relations_are_not_silently_broadened(tmp_path: Path):
    pd.DataFrame({"id": ["u1", "u2"], "label": ["human", "bot"]}).to_csv(tmp_path / "label.csv", index=False)
    pd.DataFrame({"id": ["u1", "u2"], "split": ["train", "test"]}).to_csv(tmp_path / "split.csv", index=False)
    pd.DataFrame({
        "source_id": ["u1", "u1", "u2"],
        "target_id": ["t1", "u2", "u1"],
        "relation": ["post", "follow", "friend"],
    }).to_csv(tmp_path / "edge.csv", index=False)
    labels, splits = load_twibot22_labels_and_splits(tmp_path)
    assert labels["label_binary"].tolist() == [0, 1]
    pub, fol = load_twibot22_paper_edges(tmp_path, chunksize=2)
    assert list(pub.columns) == ["user_id", "post_id"] and len(pub) == 1
    assert list(fol.columns) == ["src_user_id", "dst_user_id"] and len(fol) == 1
