import torch
import torch.nn as nn
from einops import rearrange, einsum
from jaxtyping import Float, Int
from torch import Tensor


# https://fleetwood.dev/posts/you-could-have-designed-SOTA-positional-encoding
# https://www.youtube.com/watch?v=hCzJo4ui1P8
class RotaryPositionalEmbedding(nn.Module):
    cos: torch.Tensor
    sin: torch.Tensor

    def __init__(self, theta: float, d_k: int, max_seq_len: int, device=None):
        super().__init__()
        positions = torch.arange(max_seq_len, device=device, dtype=torch.float32)
        exponents = torch.arange(0, d_k, 2, device=device)
        inv_freq = torch.pow(theta, -exponents / d_k)
        emb = einsum(positions, inv_freq, "positions, freq -> positions freq")
        self.register_buffer("cos", torch.cos(emb), persistent=False)
        self.register_buffer("sin", torch.sin(emb), persistent=False)

    def forward(
        self, x: Float[Tensor, " ... sequence_length d_k"], token_positions: Int[Tensor, " ... sequence_length"]
    ) -> Float[Tensor, " ... sequence_length d_k"]:
        cos = self.cos[token_positions]
        sin = self.sin[token_positions]
        x_even, x_odd = rearrange(x, "... seq_len (pair two) -> two ... seq_len pair", two=2)
        out_even = cos * x_even - sin * x_odd
        out_odd = sin * x_even + cos * x_odd
        return rearrange(torch.stack((out_even, out_odd), dim=-1), "... seq_len pair two -> ... seq_len (pair two)")
