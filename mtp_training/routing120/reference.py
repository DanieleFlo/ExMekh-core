"""Fixed causal ranking selected on Q8 validation. No neural parameters."""

import torch

NAME = "mix-64-2.0"
LEGEND = "Classico · doppio decadimento 4 e 64 turni · profilo del training ×16"


def score(route, index, visible, prior):
    """Current token and <=200 predecessors, including a masked empty history.

    Each layer/expert pair receives the sum of two discounted use counts,
    plus sixteen pseudo-observations from the empirical training profile.
    A token contributes all eight active expert IDs at the same age.
    """
    n, t = index.shape
    lag = torch.arange(t - 1, -1, -1, device=route.device, dtype=torch.float32)
    kernel = torch.exp2(-lag / 64) + 2 * torch.exp2(-lag / 4)
    ids = route[index].transpose(1, 2).reshape(n, 40, t * 8)
    weights = (visible * kernel)[:, None, :, None].expand(-1, 40, -1, 8).reshape_as(ids)
    values = torch.zeros((n, 40, 256), device=ids.device, dtype=torch.float32)
    values.scatter_add_(2, ids, weights)
    return values + 16 * prior.float()


def ordered_experts(scores, k):
    """Descend by score, then ascend by expert ID. No perturbation of close scores."""
    return torch.argsort(scores, dim=-1, descending=True, stable=True)[..., :k]


def ranking(args, prior, k):
    return ordered_experts(score(args["route"], args["index"], args["rm"], prior), k)
