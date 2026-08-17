from __future__ import annotations
import torch


def fgm_delta(clean_loss: torch.Tensor, input_embeddings: torch.Tensor, epsilon: float = 1.0) -> torch.Tensor:
    """Eq. 3: delta = eps * grad_E(L_cls) / ||grad_E(L_cls)||_2.

    `torch.autograd.grad` obtains the gradient direction without accumulating parameter
    gradients. The returned perturbation is detached, then an adversarial forward pass
    can be evaluated and the combined objective back-propagated once for the optimizer
    update.
    """
    grad = torch.autograd.grad(clean_loss, input_embeddings, retain_graph=True, create_graph=False)[0]
    # Normalize per mini-batch example over token and embedding dimensions.
    dims = tuple(range(1, grad.ndim))
    norm = torch.linalg.vector_norm(grad, ord=2, dim=dims, keepdim=True).clamp_min(1e-12)
    return (epsilon * grad / norm).detach()
