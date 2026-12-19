import torch.nn as nn
from jaxtyping import Int, Float
from torch import Tensor
from cs336_basics.modules.rmsnorm import RMSNorm
from cs336_basics.modules.multihead_self_attention import MultiHeadSelfAttention
from cs336_basics.modules.positionwise_feedforward import SwiGLU


class TransformerBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        eps: float = 1e-5,
        theta: float | None = None,
        max_seq_len: int | None = None,
        device=None,
        dtype=None,
    ):
        super().__init__()

        self.ln1 = RMSNorm(d_model, eps, device, dtype)
        self.attn = MultiHeadSelfAttention(d_model, num_heads, theta, max_seq_len, device, dtype)
        self.ln2 = RMSNorm(d_model, eps, device, dtype)
        self.ffn = SwiGLU(d_model, d_ff, device, dtype)

    def forward(
        self,
        x: Float[Tensor, "... sequence_length d_model"],
        token_positions: Int[Tensor, " ... sequence_length"] | None = None,
    ) -> Float[Tensor, "... sequence_length d_model"]:
        x1 = x + self.attn(self.ln1(x), token_positions)
        x2 = x1 + self.ffn(self.ln2(x1))
        return x2
