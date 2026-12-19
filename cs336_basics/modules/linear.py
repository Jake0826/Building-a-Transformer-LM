import torch
import torch.nn as nn
from einops import einsum
from jaxtyping import Float
from torch import Tensor


class Linear(nn.Module):
    def __init__(self, d_in: int, d_out: int, device=None, dtype=None):
        super().__init__()
        stdev = (2 / (d_in + d_out)) ** 0.5
        self.weight = nn.Parameter(
            nn.init.trunc_normal_(
                tensor=torch.zeros((d_out, d_in), device=device, dtype=dtype),
                mean=0.0,
                std=stdev,
                a=-3 * stdev,
                b=3 * stdev,
            )
        )

    def forward(self, x: Float[Tensor, "... d_in"]) -> Float[Tensor, "... d_out"]:
        return einsum(x, self.weight, "... d_in, d_out d_in -> ... d_out")
