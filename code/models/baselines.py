"""
External baselines implemented in the exact same UAVSwarmEnv testbed:
  1. rendezvous_apf_velocity:
     - mode="centroid": Classic global-centroid Rendezvous-APF (SIDR / Joshi-2012 family).
     - mode="lcc": Stronger LCC-anchored Rendezvous-APF (holds largest component, pulls others).
  2. GlobalGATPolicy: Multi-head Graph Attention Network (Guo et al., 2024 family).
  3. GlobalSGCNPolicy: Multi-hop Diffused Graph Convolution (Lin et al., 2024 family).
  4. HullMultipartiteISTPolicy: 2D convex-hull boundary extraction + cross-subnetwork
     multipartite graph convolution for rigid inter-subnetwork translation (R2C-style IST).
"""

import numpy as np
import torch
import torch.nn as nn
from torch_geometric.nn import GCNConv, GATConv, SGConv

from models.heuristic_force import virtual_force_velocity
from models.global_gcn import knn_edge_index


def rendezvous_apf_velocity(
    positions: torch.Tensor,
    comp_ids: torch.Tensor,
    comm_radius: float,
    area_size: float,
    v_max: float = 1.0,
    w_attract: float = 0.5,
    mode: str = "centroid",
    eps: float = 1e-3,
) -> torch.Tensor:
    """
    Combines local buffered virtual force with global rendezvous attraction.
    - mode="centroid": all surviving UAVs experience global attraction to the swarm centroid.
    - mode="lcc": largest connected component holds via local force; other components move toward LCC centroid.
    """
    v_local = virtual_force_velocity(positions, comm_radius, area_size, v_max=v_max, eps=eps)
    unique_c, inv, counts = torch.unique(comp_ids, return_inverse=True, return_counts=True)
    if len(unique_c) <= 1:
        return v_local

    if mode == "centroid":
        target = positions.mean(dim=0, keepdim=True)
        to_target = target - positions
        dist = to_target.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        v_global = v_max * to_target / dist
        combined = (1.0 - w_attract) * v_local + w_attract * v_global
        return v_max * combined / (combined.norm(dim=-1, keepdim=True) + eps)

    # mode == "lcc"
    largest_idx = torch.argmax(counts)
    largest_cid = unique_c[largest_idx]
    target = positions[comp_ids == largest_cid].mean(dim=0, keepdim=True)

    to_target = target - positions
    dist = to_target.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    v_global = v_max * to_target / dist

    in_largest = (comp_ids == largest_cid).unsqueeze(1).float()
    combined = (1.0 - w_attract * (1.0 - in_largest)) * v_local + w_attract * (1.0 - in_largest) * v_global
    return v_max * combined / (combined.norm(dim=-1, keepdim=True) + eps)


class GlobalGATPolicy(nn.Module):
    """4-layer Multi-Head GAT policy over the global Euclidean k-NN graph."""
    def __init__(self, in_dim: int = 3, hidden_dim: int = 128, n_layers: int = 4, heads: int = 4):
        super().__init__()
        self.convs = nn.ModuleList()
        d_in = in_dim
        assert hidden_dim % heads == 0
        for _ in range(n_layers):
            self.convs.append(GATConv(d_in, hidden_dim // heads, heads=heads, concat=True))
            d_in = hidden_dim
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 2),
        )

    def forward(self, x, edge_index):
        h = x
        for conv in self.convs:
            h = torch.relu(conv(h, edge_index))
        return torch.tanh(self.head(h))


class GlobalSGCNPolicy(nn.Module):
    """Multi-hop diffused graph convolution (K=3 hops per layer) over the global k-NN graph."""
    def __init__(self, in_dim: int = 3, hidden_dim: int = 128, n_layers: int = 2, K: int = 3):
        super().__init__()
        self.convs = nn.ModuleList()
        d_in = in_dim
        for _ in range(n_layers):
            self.convs.append(SGConv(d_in, hidden_dim, K=K, cached=False))
            d_in = hidden_dim
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 2),
        )

    def forward(self, x, edge_index):
        h = x
        for conv in self.convs:
            h = torch.relu(conv(h, edge_index))
        return torch.tanh(self.head(h))


def _convex_hull_indices_2d(pts: np.ndarray) -> np.ndarray:
    """Andrew's monotone chain 2D convex hull returning vertex indices."""
    n = len(pts)
    if n <= 3:
        return np.arange(n, dtype=np.int64)
    order = np.lexsort((pts[:, 1], pts[:, 0]))

    def cross(o, a, b):
        return (pts[a, 0] - pts[o, 0]) * (pts[b, 1] - pts[o, 1]) - (pts[a, 1] - pts[o, 1]) * (pts[b, 0] - pts[o, 0])

    lower = []
    for idx in order:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], idx) <= 0:
            lower.pop()
        lower.append(idx)
    upper = []
    for idx in reversed(order):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], idx) <= 0:
            upper.pop()
        upper.append(idx)
    hull = lower[:-1] + upper[:-1]
    return np.unique(np.array(hull, dtype=np.int64))


class HullMultipartiteISTPolicy(nn.Module):
    """R2C-style subnetwork-level multipartite boundary graph policy."""
    def __init__(self, in_dim: int = 4, hidden_dim: int = 128, n_layers: int = 4, k_cross: int = 4):
        super().__init__()
        self.k_cross = k_cross
        self.convs = nn.ModuleList()
        d_in = in_dim
        for _ in range(n_layers):
            self.convs.append(GCNConv(d_in, hidden_dim))
            d_in = hidden_dim
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 2),
        )

    def forward(self, positions: torch.Tensor, comp_ids: torch.Tensor, area_size: float, k: int = 8):
        device = positions.device
        pos_np = positions.detach().cpu().numpy()
        cid_np = comp_ids.detach().cpu().numpy()
        unique_c = np.unique(cid_np)
        n_comps = len(unique_c)
        if n_comps <= 1:
            return torch.zeros_like(positions)

        cid_to_idx = {int(c): idx for idx, c in enumerate(unique_c)}
        boundary_global_idx, boundary_comp_idx = [], []
        comp_sizes = np.zeros(n_comps, dtype=np.float32)

        for idx, c in enumerate(unique_c):
            members = np.where(cid_np == c)[0]
            comp_sizes[idx] = len(members) / max(len(pos_np), 1)
            for hl in _convex_hull_indices_2d(pos_np[members]):
                boundary_global_idx.append(int(members[hl]))
                boundary_comp_idx.append(idx)

        b_idx = torch.tensor(boundary_global_idx, dtype=torch.long, device=device)
        b_comp = torch.tensor(boundary_comp_idx, dtype=torch.long, device=device)
        b_pos = positions[b_idx]
        B = len(b_idx)

        with torch.no_grad():
            dist = torch.cdist(b_pos, b_pos)
            same_comp = b_comp.unsqueeze(1) == b_comp.unsqueeze(0)
            dist_cross = dist.masked_fill(same_comp, float("inf"))
            k_eff = min(self.k_cross, int((~same_comp).sum(dim=1).min().item()))
            if k_eff > 0:
                _, nbrs = torch.topk(dist_cross, k_eff, largest=False)
                src = torch.arange(B, device=device).unsqueeze(1).repeat(1, k_eff).reshape(-1)
                dst = nbrs.reshape(-1)
                edge_index = torch.stack([torch.cat([src, dst]), torch.cat([dst, src])], dim=0)
            else:
                edge_index = knn_edge_index(b_pos, k=min(k, B - 1))

        size_feat = torch.tensor(comp_sizes, device=device)[b_comp].unsqueeze(1)
        deg = torch.zeros(B, device=device)
        if edge_index.numel() > 0:
            deg.scatter_add_(0, edge_index[0], torch.ones_like(edge_index[0], dtype=torch.float32))
        deg_feat = (deg / (deg.max() + 1e-6)).unsqueeze(1)
        x_b = torch.cat([b_pos / area_size, size_feat, deg_feat], dim=1)

        h = x_b
        for conv in self.convs:
            h = torch.relu(conv(h, edge_index))

        comp_emb = torch.zeros(n_comps, h.shape[1], device=device, dtype=h.dtype)
        comp_cnt = torch.zeros(n_comps, 1, device=device, dtype=h.dtype)
        comp_emb.scatter_add_(0, b_comp.unsqueeze(1).expand(-1, h.shape[1]), h)
        comp_cnt.scatter_add_(0, b_comp.unsqueeze(1), torch.ones((B, 1), device=device, dtype=h.dtype))
        comp_emb = comp_emb / comp_cnt.clamp(min=1.0)

        v_comp = torch.tanh(self.head(comp_emb))
        inv_map = torch.tensor([cid_to_idx[int(c)] for c in cid_np], dtype=torch.long, device=device)
        return v_comp[inv_map]
