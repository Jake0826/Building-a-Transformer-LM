import torch
import torch.nn as nn
from cs336_basics.modules.linear import Linear
from jaxtyping import Float
from torch import Tensor


class SiLU(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: Float[Tensor, " ..."]) -> Float[Tensor, " ..."]:
        return x * torch.sigmoid(x)


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int, device=None, dtype=None):
        super().__init__()

        self.w1 = Linear(d_model, d_ff, device, dtype)
        self.w2 = Linear(d_ff, d_model, device, dtype)
        self.w3 = Linear(d_model, d_ff, device, dtype)
        self.silu = SiLU()

    def forward(self, x: Float[Tensor, " ... d_model"]) -> Float[Tensor, " ... d_model"]:
        w1_x = self.silu(self.w1(x))
        w3_x = self.w3(x)
        inner = w1_x * w3_x
        return self.w2(inner)
