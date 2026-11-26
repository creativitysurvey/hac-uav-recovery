"""
Unified training script for HAC, HAC-TA (topology-aware node-level features),
HSC, GAC, SAC, and IEEE revision baselines (GAT, SGCN, Hull-IST).
"""

import argparse
import os
import random
import sys
import numpy as np
import torch

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sim.swarm_env import SimConfig, UAVSwarmEnv
from models.global_gcn import (
    GlobalGACPolicy, SubnetSACPolicy, knn_edge_index, node_features,
    GACFixedWeight, GACAdaptiveWeight
)
from models.baselines import GlobalGATPolicy, GlobalSGCNPolicy, HullMultipartiteISTPolicy
from models.heuristic_force import virtual_force_velocity
from models.losses import connectivity_surrogate_loss, coverage_surrogate_loss, movement_cost_loss
from sim.graph_utils import component_ids_from_positions, sample_grid_points


def fuse_velocities(v_heur, v_learn, wE, wT, v_max, eps=1e-3, no_norm_fusion=False):
    """Eq. (4) velocity-level fusion: weighted sum renormalized to magnitude v_max."""
    combined = wE * v_heur + wT * v_learn
    if no_norm_fusion:
        norm = combined.norm(dim=-1, keepdim=True).clamp(min=v_max)
        return v_max * combined / norm
    norm = combined.norm(dim=-1, keepdim=True)
    return v_max * combined / (norm + eps)


def build_policy(granularity: str, backbone: str, in_dim: int, hidden_dim: int, n_layers: int):
    if backbone == "hull_ist":
        return HullMultipartiteISTPolicy(in_dim=4, hidden_dim=hidden_dim, n_layers=n_layers)
    if granularity == "subnetwork":
        return SubnetSACPolicy(in_dim=3, hidden_dim=hidden_dim, n_layers=n_layers)
    if backbone == "gat":
        return GlobalGATPolicy(in_dim=in_dim, hidden_dim=hidden_dim, n_layers=n_layers, heads=4)
    if backbone == "sgcn":
        return GlobalSGCNPolicy(in_dim=in_dim, hidden_dim=hidden_dim, n_layers=max(2, n_layers // 2), K=3)
    return GlobalGACPolicy(in_dim=in_dim, hidden_dim=hidden_dim, n_layers=n_layers)


def build_topo_node_features(positions: torch.Tensor, comp_ids: torch.Tensor,
                             edge_index: torch.Tensor, area_size: float, comm_radius: float):
    """
    9-dim topology-aware node features computed purely from 2D coordinates P_t (zero extra bytes):
      [x/D, y/D, knn_deg_norm, comm_deg_norm, comp_size_norm, is_lcc,
       nearest_cross_dx, nearest_cross_dy, nearest_cross_dist_norm]
    """
    with torch.no_grad():
        N = positions.shape[0]
        device = positions.device
        xy_norm = positions / area_size  # (N, 2)

        deg = torch.zeros(N, device=device)
        if edge_index.numel() > 0:
            deg.scatter_add_(0, edge_index[0], torch.ones_like(edge_index[0], dtype=torch.float32))
        knn_deg_norm = (deg / (deg.max() + 1e-6)).unsqueeze(1)

        dist = torch.cdist(positions, positions)  # (N, N)
        comm_adj = (dist <= comm_radius) & (dist > 1e-6)
        comm_deg = comm_adj.float().sum(dim=1)
        comm_deg_norm = (comm_deg / (comm_deg.max() + 1e-6)).unsqueeze(1)

        unique_c, inv, counts = torch.unique(comp_ids, return_inverse=True, return_counts=True)
        comp_size_norm = (counts[inv].float() / max(N, 1)).unsqueeze(1)
        largest_cid = unique_c[torch.argmax(counts)]
        is_lcc = (comp_ids == largest_cid).float().unsqueeze(1)

        if len(unique_c) <= 1:
            cross_dir = torch.zeros((N, 2), device=device, dtype=positions.dtype)
            cross_dist_norm = torch.zeros((N, 1), device=device, dtype=positions.dtype)
        else:
            same_comp = comp_ids.unsqueeze(1) == comp_ids.unsqueeze(0)
            dist_cross = dist.masked_fill(same_comp, float("inf"))
            min_d, min_idx = dist_cross.min(dim=1)  # (N,)
            vec = positions[min_idx] - positions    # (N, 2)
            cross_dir = vec / (min_d.unsqueeze(1) + 1e-6)
            cross_dist_norm = (min_d / area_size).unsqueeze(1)

        return torch.cat(
            [xy_norm, knn_deg_norm, comm_deg_norm, comp_size_norm, is_lcc, cross_dir, cross_dist_norm],
            dim=1,
        )


def compute_learned_velocity(
    policy,
    positions,
    comp_ids,
    area_size,
    knn_k,
    v_max,
    granularity,
    use_subnet_feat=False,
    backbone="gcn",
    l2_project_learn=False,
    topo_feat=False,
    comm_radius=120.0,
):
    if backbone == "hull_ist" or granularity == "subnetwork":
        v_raw = policy(positions, comp_ids, area_size, k=knn_k)
    else:
        edge_index = knn_edge_index(positions, k=knn_k)
        if topo_feat:
            x = build_topo_node_features(positions, comp_ids, edge_index, area_size, comm_radius)
        else:
            xy_norm, subnet_norm = node_features(positions, area_size, comp_ids)
            deg = torch.zeros(positions.shape[0], device=positions.device)
            src = edge_index[0]
            deg.scatter_add_(0, src, torch.ones_like(src, dtype=torch.float32))
            deg_norm = (deg / (deg.max() + 1e-6)).unsqueeze(1)
            x = torch.cat([xy_norm, subnet_norm, deg_norm], dim=1) if use_subnet_feat else torch.cat([xy_norm, deg_norm], dim=1)
        v_raw = policy(x, edge_index)

    if l2_project_learn:
        norm = v_raw.norm(dim=-1, keepdim=True).clamp(min=1.0)
        v_raw = v_raw / norm
    return v_raw * v_max


def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    cfg = SimConfig(T=args.rollout_steps, seed=args.seed)
    in_dim = 9 if args.topo_feat else (4 if args.use_subnet_feat else 3)
    policy = build_policy(args.granularity, args.backbone, in_dim, args.hidden_dim, args.n_layers).to(device)
    n_params = sum(p.numel() for p in policy.parameters() if p.requires_grad)

    print(
        f"[train_hybrid] device={device} backbone={args.backbone} granularity={args.granularity} "
        f"variant={args.variant} seed={args.seed} params={n_params} topo_feat={args.topo_feat} "
        f"conn_scale={args.conn_scale} cov_w={args.cov_weight} card_norm={not args.no_card_norm} "
        f"l2_proj={args.l2_project_learn}"
    )

    opt = torch.optim.Adam(policy.parameters(), lr=args.lr)
    weight_fn = GACFixedWeight(lambda0=0.5) if args.variant == "fixed" else GACAdaptiveWeight(k=args.awf_k, s0=args.awf_s0)
    rng = np.random.default_rng(args.seed)
    conn_w = 1.0 - args.cov_weight

    for epoch in range(args.epochs):
        env = UAVSwarmEnv(cfg, deployment=args.deployment)
        env.rng = np.random.default_rng(args.seed * 100000 + epoch)
        env.positions = env._init_positions()
        failure_ratio = rng.choice([0.2, 0.4, 0.6, 0.8])
        if args.train_mixed_failure and rng.random() < 0.3:
            env.apply_regional_failure(failure_ratio, n_zones=2)
        else:
            env.apply_failure(failure_ratio)

        pos_np = env.alive_positions().copy()
        positions = torch.tensor(pos_np, device=device, dtype=torch.float32, requires_grad=False)
        grid_np = sample_grid_points(cfg.area_size, args.coverage_samples, rng)
        grid = torch.tensor(grid_np, device=device, dtype=torch.float32)

        opt.zero_grad()
        total_loss = 0.0
        for t in range(args.rollout_steps):
            comp_ids_np = component_ids_from_positions(positions.detach().cpu().numpy(), cfg.comm_radius)
            comp_ids = torch.tensor(comp_ids_np, device=device)

            with torch.no_grad():
                v_heur = virtual_force_velocity(positions, cfg.comm_radius, cfg.area_size, v_max=cfg.v_max)

            v_learn = compute_learned_velocity(
                policy, positions, comp_ids, cfg.area_size, args.knn_k, cfg.v_max,
                args.granularity, use_subnet_feat=args.use_subnet_feat,
                backbone=args.backbone, l2_project_learn=args.l2_project_learn,
                topo_feat=args.topo_feat, comm_radius=cfg.comm_radius,
            )

            wT = args.force_wT if args.force_wT is not None else weight_fn(t, args.rollout_steps)
            wE = 1.0 - wT
            v = fuse_velocities(v_heur, v_learn, wE, wT, cfg.v_max, no_norm_fusion=args.no_norm_fusion)
            pos_after = torch.clamp(positions + cfg.dt * v, 0, cfg.area_size)

            l_conn = connectivity_surrogate_loss(
                pos_after, comp_ids,
                use_card_norm=not args.no_card_norm,
                scale_divisor=args.conn_scale,
            )
            l_cov = coverage_surrogate_loss(pos_after, grid, cfg.cov_radius)
            l_move = movement_cost_loss(positions, pos_after)

            step_loss = conn_w * l_conn + args.cov_weight * l_cov + args.move_coef * l_move
            total_loss = total_loss + step_loss
            positions = pos_after

        total_loss = total_loss / args.rollout_steps
        if total_loss.requires_grad:
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt.step()

        if epoch % args.log_every == 0:
            n_comp = len(np.unique(component_ids_from_positions(positions.detach().cpu().numpy(), cfg.comm_radius)))
            print(f"[epoch {epoch:4d}] loss={total_loss.item():.4f} final_components={n_comp} failure={failure_ratio:.1f}")

    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    torch.save({
        "state_dict": policy.state_dict(),
        "variant": args.variant,
        "deployment": args.deployment,
        "granularity": args.granularity,
        "backbone": args.backbone,
        "n_params": n_params,
        "paradigm": "learned" if args.force_wT == 1.0 else "hybrid",
        "args": vars(args),
    }, args.out)
    print(f"[train_hybrid] saved checkpoint to {args.out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--variant", choices=["fixed", "adaptive"], required=True)
    p.add_argument("--granularity", choices=["global", "subnetwork"], default="global")
    p.add_argument("--backbone", choices=["gcn", "gat", "sgcn", "hull_ist"], default="gcn")
    p.add_argument("--deployment", choices=["random", "uniform"], required=True)
    p.add_argument("--out", type=str, required=True)
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--rollout_steps", type=int, default=40)
    p.add_argument("--hidden_dim", type=int, default=128)
    p.add_argument("--n_layers", type=int, default=4)
    p.add_argument("--knn_k", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--move_coef", type=float, default=0.01)
    p.add_argument("--coverage_samples", type=int, default=800)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--log_every", type=int, default=50)
    p.add_argument("--awf_k", type=float, default=30.0)
    p.add_argument("--awf_s0", type=float, default=0.125)
    p.add_argument("--force_wT", type=float, default=None)
    p.add_argument("--use_subnet_feat", action="store_true")
    p.add_argument("--no_norm_fusion", action="store_true")
    p.add_argument("--l2_project_learn", action="store_true")
    p.add_argument("--conn_scale", type=float, default=1.0)
    p.add_argument("--cov_weight", type=float, default=0.5)
    p.add_argument("--no_card_norm", action="store_true")
    p.add_argument("--topo_feat", action="store_true",
                   help="Use 9-dim topology-aware node features (HAC-TA).")
    p.add_argument("--train_mixed_failure", action="store_true",
                   help="Mix 30% regional failures during training.")
    args = p.parse_args()
    train(args)
