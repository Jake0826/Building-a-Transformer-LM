import torch
from einops import einsum
from jaxtyping import Bool, Float
from torch import Tensor
from cs336_basics.modules.softmax import softmax


def scaled_dot_product_attention(
    Q: Float[Tensor, " ... queries d_k"],
    K: Float[Tensor, " ... keys d_k"],
    V: Float[Tensor, " ... keys d_v"],
    mask: Bool[Tensor, " ... queries keys"] | None = None,
) -> Float[Tensor, " ... queries d_v"]:

    attn_scores = einsum(Q, K, "... queries d_k, ... keys d_k -> ... queries keys") / Q.size(-1) ** 0.5
    if mask is not None:
        attn_scores = attn_scores.masked_fill(~mask, -torch.inf)

    soft = softmax(attn_scores, -1)
    return einsum(soft, V, "... queries keys, ... keys d_v -> ... queries d_v")
