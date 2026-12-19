import torch
from jaxtyping import Float
from torch import Tensor


def softmax(x: Float[Tensor, "..."], dim: int) -> Float[Tensor, "..."]:
    exp_logits = torch.exp(x - torch.amax(x, dim=dim, keepdim=True))
    return exp_logits / torch.sum(exp_logits, dim=dim, keepdim=True)
