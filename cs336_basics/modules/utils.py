import torch
from jaxtyping import Float, Int
from torch import Tensor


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
