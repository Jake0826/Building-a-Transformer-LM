import torch
from jaxtyping import Float, Int, Bool
from typing import IO, BinaryIO
from torch import Tensor
import math
from collections.abc import Iterable
import numpy.typing as npt
import numpy as np
import random
import os
from einops import einsum
from cs336_basics.modules.transformer_lm import Transformer
import numpy.typing as npt

# https://stackoverflow.com/questions/57416925/best-practices-for-generating-a-random-seeds-to-seed-pytorch
def seed_everything(seed=42):
  random.seed(seed)
  os.environ['PYTHONHASHSEED'] = str(seed)
  np.random.seed(seed)
  torch.manual_seed(seed)
  torch.backends.cudnn.deterministic = True
  torch.backends.cudnn.benchmark = False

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


def softmax(x: Float[Tensor, "..."], dim: int) -> Float[Tensor, "..."]:
    exp_logits = torch.exp(x - torch.amax(x, dim=dim, keepdim=True))
    return exp_logits / torch.sum(exp_logits, dim=dim, keepdim=True)


def cross_entropy_loss(
    inputs: Float[Tensor, " batch_size vocab_size"], targets: Int[Tensor, " batch_size"]
) -> Float[Tensor, ""]:
    inputs_stable = inputs - torch.amax(inputs, dim=-1, keepdim=True)
    target_logit = torch.gather(inputs_stable, -1, targets.unsqueeze(-1))
    log_sum_exp = torch.log(torch.sum(torch.exp(inputs_stable), dim=-1, keepdim=True))
    return -(target_logit - log_sum_exp).mean()


def cross_entropy_loss_naive(
    inputs: Float[Tensor, " batch_size vocab_size"], targets: Int[Tensor, " batch_size"]
) -> Float[Tensor, ""]:
    probs = softmax(inputs, -1)
    probs = torch.gather(probs, -1, targets.unsqueeze(-1))
    return -torch.log(probs).mean()


def lr_cosine_schedule(
    it: int, max_learning_rate: float, min_learning_rate: float, warmup_iters: int, cosine_cycle_iters: int
):
    if it < warmup_iters:
        return (it / warmup_iters) * max_learning_rate
    elif warmup_iters <= it <= cosine_cycle_iters:
        tmp = 1 + math.cos(((it - warmup_iters) / (cosine_cycle_iters - warmup_iters)) * math.pi)
        return min_learning_rate + 0.5 * tmp * (max_learning_rate - min_learning_rate)
    else:
        return min_learning_rate


def gradient_clipping(parameters: Iterable[torch.nn.Parameter], max_l2_norm: float) -> None:
    parameters = list(parameters)
    eps = 1e-6
    l2_norm = 0
    for parameter in parameters:
        if parameter.grad is not None:
            l2_norm += torch.linalg.vector_norm(parameter.grad) ** 2
    l2_norm = l2_norm**0.5
    if l2_norm > max_l2_norm:
        scaling_factor = max_l2_norm / (l2_norm + eps)
        for parameter in parameters:
            if parameter.grad is not None:
                parameter.grad *= scaling_factor


def get_batch(dataset: npt.NDArray, batch_size: int, context_length: int, device: str) -> tuple[Tensor, Tensor]:
    x = dataset[:-1]
    y = dataset[1:]
    indices = random.sample(range(0, len(dataset) - context_length), batch_size)
    x_batches, y_batches = [], []
    for idx in indices:
        x_batches.append(x[idx : idx + context_length])
        y_batches.append(y[idx : idx + context_length])
    x_batches = torch.from_numpy(np.stack(x_batches)).long().to(device)
    y_batches = torch.from_numpy(np.stack(y_batches)).long().to(device)
    return x_batches, y_batches


def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    iteration: int,
    out: str | os.PathLike | BinaryIO | IO[bytes],
) -> None:

    weights = {"iteration": iteration, "model": model.state_dict(), "optimizer": optimizer.state_dict()}
    torch.save(weights, out)


def load_checkpoint(
    src: str | os.PathLike | BinaryIO | IO[bytes],
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
) -> int:
    checkpoint = torch.load(src)
    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    return checkpoint["iteration"]


def millify(n: float) -> str:
    millnames = ["", " Thousand", " Million", " Billion", " Trillion"]
    n = float(n)
    millidx = max(0, min(len(millnames) - 1, int(math.floor(0 if n == 0 else math.log10(abs(n)) / 3))))

    return "{:.3f}{}".format(n / 10 ** (3 * millidx), millnames[millidx])


def calculate_model_parameters(vocab_size: int, d_model: int, num_layers: int, d_ff: int) -> int:
    embedding_params = vocab_size * d_model
    transformer_layer = d_model + 4 * d_model * d_model + d_model + 3 * d_model * d_ff
    transformer_all = transformer_layer * num_layers
    final = d_model + d_model * vocab_size
    return embedding_params + transformer_all + final


def calculate_flops(vocab_size: int, context_length: int, d_model: int, num_layers: int, d_ff: int) -> int:
    attn_proj = 4 * 2 * (context_length * d_model**2)
    attn_scores = 2 * context_length**2 * d_model
    attn_weights = 2 * d_model * context_length**2
    swiglu13 = 2 * 2 * (d_model * context_length * d_ff)
    swiglu2 = 2 * d_model * context_length * d_ff
    head = 2 * d_model * context_length * vocab_size
    attn_swiglu = attn_proj + attn_scores + attn_weights + swiglu13 + swiglu2
    return num_layers * attn_swiglu + head
