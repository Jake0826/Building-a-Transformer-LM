import torch
import torch.nn as nn
from einops import einsum
from jaxtyping import Float
from torch import Tensor


class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-5, device=None, dtype=None):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model, device=device, dtype=dtype))

    def _rms(self, a: Float[Tensor, " ... d_model"]) -> Float[Tensor, " ... 1"]:
        return torch.sqrt(torch.mean(torch.square(a), dim=-1, keepdim=True) + self.eps)

    def forward(self, x: Float[Tensor, " ... d_model"]) -> Float[Tensor, " ... d_model"]:
        in_dtype = x.dtype
        x = x.to(torch.float32)
        result = einsum(x / self._rms(x), self.weight, "... d_model, d_model -> ... d_model")
        return result.to(in_dtype)
