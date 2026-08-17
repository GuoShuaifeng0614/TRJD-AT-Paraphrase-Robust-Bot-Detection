import torch
from trjdat.models.hgat import TwoLayerHGAT


def test_reference_hgat_runs_without_pyg():
    torch.manual_seed(1)
    model = TwoLayerHGAT(user_in=11, post_in=8, hidden=4, heads=2, dropout=0.0, backend="reference")
    user_x = torch.randn(3, 11)
    post_x = torch.randn(2, 8)
    pub = torch.tensor([[0, 1], [0, 1]], dtype=torch.long)
    fol = torch.tensor([[0, 1], [1, 2]], dtype=torch.long)
    edges = {
        ("user", "publish", "post"): pub,
        ("post", "published_by", "user"): pub.flip(0),
        ("user", "follow", "user"): fol,
        ("user", "followed_by", "user"): fol.flip(0),
    }
    out = model(user_x, post_x, edges)
    assert out.shape == (3, 4)
    assert torch.isfinite(out).all()
