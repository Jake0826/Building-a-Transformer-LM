import torch
from torch import Tensor
import torch.nn as nn
from jaxtyping import Int, Float
from cs336_basics.modules.rmsnorm import RMSNorm
from cs336_basics.modules.embedding import Embedding
from cs336_basics.modules.transformer_block import TransformerBlock
from cs336_basics.modules.linear import Linear


class Transformer(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        context_length: int,
        d_model: int,
        num_layers: int,
        num_heads: int,
        d_ff: int,
        eps: float = 1e-5,
        rope_theta: float | None = None,
        device=None,
        dtype=None,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.context_length = context_length
        self.d_model = d_model
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.d_ff = d_ff
        self.rope_theta = rope_theta
        self.eps = eps

        self.token_embeddings = Embedding(vocab_size, d_model, device, dtype)
        self.layers = nn.ModuleList()
        for _ in range(num_layers):
            self.layers.append(
                TransformerBlock(d_model, num_heads, d_ff, eps, rope_theta, context_length, device, dtype)
            )
        self.ln_final = RMSNorm(d_model, eps, device, dtype)
        self.lm_head = Linear(d_model, vocab_size, device, dtype)

    def forward(
        self, x: Int[Tensor, "batch_size sequence_length"], token_positions: torch.Tensor | None = None
    ) -> Float[Tensor, " batch_size sequence_length vocab_size"]:
        h = self.token_embeddings(x)
        for layer in self.layers:
            h = layer(h, token_positions)
        h = self.ln_final(h)
        output = self.lm_head(h)
        return output
