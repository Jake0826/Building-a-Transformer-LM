import torch
import torch.nn as nn
from einops import rearrange
from jaxtyping import Float, Int
from torch import Tensor
from cs336_basics.modules.linear import Linear
from cs336_basics.modules.scaled_dot_product_attention import scaled_dot_product_attention
from cs336_basics.modules.rope import RotaryPositionalEmbedding


class MultiHeadSelfAttention(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        theta: float | None = None,
        max_seq_len: int | None = None,
        device=None,
        dtype=None,
    ):
        super().__init__()
        assert d_model % num_heads == 0
        self.num_heads = num_heads

        self.q_proj = Linear(d_model, d_model, device, dtype)
        self.k_proj = Linear(d_model, d_model, device, dtype)
        self.v_proj = Linear(d_model, d_model, device, dtype)
        self.output_proj = Linear(d_model, d_model, device, dtype)

        self.rope = None
        if theta is not None and max_seq_len is not None:
            d_k = d_model // num_heads
            self.rope = RotaryPositionalEmbedding(theta, d_k, max_seq_len, device)

    def forward(
        self,
        x: Float[Tensor, " ... sequence_length d_model"],
        token_positions: Int[Tensor, " ... sequence_length"] | None = None,
    ) -> Float[Tensor, " ... sequence_length d_model"]:
        Q = rearrange(self.q_proj(x), "... seq_len (heads d_k) -> ... heads seq_len d_k", heads=self.num_heads)
        K = rearrange(self.k_proj(x), "... seq_len (heads d_k) -> ... heads seq_len d_k", heads=self.num_heads)
        V = rearrange(self.v_proj(x), "... seq_len (heads d_k) -> ... heads seq_len d_k", heads=self.num_heads)

        if self.rope is not None:
            if token_positions is None:
                token_positions = torch.arange(Q.size(-2), device=x.device)
            token_positions = rearrange(token_positions, "... seq_len -> ... 1 seq_len")
            Q = self.rope(Q, token_positions)
            K = self.rope(K, token_positions)

        seq_len = x.size(-2)
        mask_bool = ~torch.triu(torch.ones(seq_len, seq_len, device=x.device), diagonal=1).bool()
        context = scaled_dot_product_attention(Q, K, V, mask_bool)
        concat = rearrange(context, "... heads seq_len d_k -> ... seq_len (heads d_k)", heads=self.num_heads)
        return self.output_proj(concat)
