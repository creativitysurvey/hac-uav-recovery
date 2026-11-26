"""
Differentiable training-time loss surrogates with cardinality-invariant
connectivity normalization and optional dimensionless scaling.
"""
import math
import torch


def connectivity_surrogate_loss(
    positions: torch.Tensor,
    component_ids: torch.Tensor,
    tau: float = 50.0,
    use_card_norm: bool = True,
    scale_divisor: float = 1.0,
) -> torch.Tensor:
    """
    Soft-minimum inter-component distance surrogate.
    - use_card_norm=True: subtracts log(n_i * n_j) for cardinality invariance.
    - scale_divisor: divide by D_A (e.g., 1000.0) or R_c (120.0) for dimensionless balance.
    """
    device = positions.device
    comps = component_ids.unique()
    if len(comps) <= 1:
        return torch.tensor(0.0, device=device)
    losses = []
    for i in range(len(comps)):
        for j in range(i + 1, len(comps)):
            pi = positions[component_ids == comps[i]]
            pj = positions[component_ids == comps[j]]
            d = torch.cdist(pi, pj)  # (ni, nj)
            n_pairs = d.numel()
            if use_card_norm:
                soft_min = -tau * (torch.logsumexp(-d.flatten() / tau, dim=0) - math.log(n_pairs))
            else:
                soft_min = -tau * torch.logsumexp(-d.flatten() / tau, dim=0)
            losses.append(soft_min / scale_divisor)
    return torch.stack(losses).mean()


def coverage_surrogate_loss(
    positions: torch.Tensor,
    grid_points: torch.Tensor,
    cov_radius: float,
    tau: float = 10.0,
) -> torch.Tensor:
    """Differentiable Monte-Carlo surrogate for (1 - C_cov)."""
    d = torch.cdist(grid_points, positions)  # (M, N)
    min_d, _ = d.min(dim=1)                  # (M,)
    soft_covered = torch.sigmoid((cov_radius - min_d) / tau)
    return (1.0 - soft_covered).mean()


def movement_cost_loss(pos_before: torch.Tensor, pos_after: torch.Tensor) -> torch.Tensor:
    """Average per-step Euclidean displacement."""
    return (pos_after - pos_before).norm(dim=1).mean()
