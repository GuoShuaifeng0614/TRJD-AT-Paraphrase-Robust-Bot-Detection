import torch
from trjdat.training.fgm import fgm_delta

def test_fgm_l2_norm_per_example():
    e=torch.randn(2,3,4,requires_grad=True)
    loss=(e**2).sum()
    d=fgm_delta(loss,e,epsilon=1.0)
    norms=torch.linalg.vector_norm(d,ord=2,dim=(1,2))
    assert torch.allclose(norms,torch.ones_like(norms),atol=1e-5)
