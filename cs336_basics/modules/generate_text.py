import torch
from jaxtyping import Float, Int, Bool
from torch import Tensor
import math
from collections.abc import Iterable
import numpy.typing as npt
import numpy as np
import random
import os
from einops import einsum
from cs336_basics.modules.transformer_lm import Transformer
from cs336_basics.modules.utils import softmax


@torch.no_grad()
def generate(
    model: Transformer,
    prompt_token_ids: Int[Tensor, "batch_size prompt_len"],
    context_length: int,
    max_new_tokens: int,
    end_of_text_token_id: int,
    temperature: float = 1.0,
    top_p: float = 1.0,
) -> Int[Tensor, "generated_len"]:

    training = model.training
    model.eval()
    batch_size = prompt_token_ids.size(0)
    assert batch_size == 1, "Batch size must equal 1 for generating sample text"

    device = prompt_token_ids.device
    dtype = prompt_token_ids.dtype
    generated_token_ids = torch.empty((batch_size, 0), dtype=dtype, device=device)
    for _ in range(max_new_tokens - 1):
        model_input = torch.cat((prompt_token_ids, generated_token_ids), dim=-1)[..., -context_length:]
        next_logits = model(model_input)[:, -1, :]
        next_probs = softmax(next_logits / temperature, dim=-1)

        sorted_probs, sorted_token_ids = torch.sort(next_probs, descending=True, dim=-1)
        sorted_probs_cumsums = torch.cumsum(sorted_probs, dim=-1)
        keep_mask = sorted_probs_cumsums - sorted_probs < top_p

        sampled_positions = torch.multinomial(torch.where(keep_mask, sorted_probs, 0), num_samples=1)
        new_token_id = torch.gather(sorted_token_ids, dim=-1, index=sampled_positions)

        if new_token_id == end_of_text_token_id:
            break

        generated_token_ids = torch.cat((generated_token_ids, new_token_id), dim=-1)

    eot_column = torch.full((batch_size, 1), end_of_text_token_id, dtype=dtype, device=device)
    generated_token_ids = torch.cat((generated_token_ids, eot_column), dim=-1)
    if training:
        model.train()
    return generated_token_ids
