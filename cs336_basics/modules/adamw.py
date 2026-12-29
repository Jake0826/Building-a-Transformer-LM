from collections.abc import Callable, Iterable
import torch
from torch import Tensor


class AdamW(torch.optim.Optimizer):
    def __init__(
        self,
        params: Iterable[Tensor],
        lr: float = 1e-3,
        weight_decay: float = 1e-2,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
    ):
        if lr < 0:
            raise ValueError(f"Invalid learning rate: {lr}")

        defaults = {"lr": lr, "weight_decay": weight_decay, "betas": betas, "eps": eps}
        super().__init__(params, defaults)

    def step(self, closure: Callable | None = None):
        loss = None if closure is None else closure()
        for group in self.param_groups:
            lr = group["lr"]
            weight_decay = group["weight_decay"]
            beta_1, beta_2 = group["betas"]
            eps = group["eps"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if "t" not in state:
                    t = 1
                    m = torch.zeros_like(p)
                    v = torch.zeros_like(p)
                else:
                    t = state["t"]
                    m = state["m"]
                    v = state["v"]

                grad = p.grad.data
                lr_t = lr * (1 - beta_2**t) ** 0.5 / (1 - beta_1**t)
                p.data -= lr * weight_decay * p.data
                m = beta_1 * m + (1 - beta_1) * grad
                v = beta_2 * v + (1 - beta_2) * grad**2
                p.data -= lr_t * m / (v**0.5 + eps)

                state["t"] = t + 1
                state["m"] = m
                state["v"] = v

        return loss
