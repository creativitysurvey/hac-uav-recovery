"""
IEEE Revision Evaluation Script:
  - Adds 10-step CUDA warmup before timing (removes 20% cold-start latency spike).
  - Separates motion-induced collision rate (d_ij,0 >= 5m -> d_ij,t < 5m) from t=0 random overlaps.
  - Logs empirical adversarial cosine rho between heuristic and learned branches (for Prop. 2).
  - Supports control-plane beacon staleness (--beacon_delay) and packet loss (--beacon_drop_rate, ZOH).
  - Exports per-trial metrics (--save_trials) for 250-trial matched Wilcoxon signed-rank tests.
"""

import argparse
import os
import sys
import time
import numpy as np
import pandas as pd
import torch

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sim.swarm_env import SimConfig, UAVSwarmEnv
from models.global_gcn import GACFixedWeight, GACAdaptiveWeight
from models.heuristic_force import virtual_force_velocity
from models.baselines import rendezvous_apf_velocity
from sim.graph_utils import component_ids_from_positions
from scripts.train_hybrid import build_policy, fuse_velocities, compute_learned_velocity


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def _pairwise_dist_upper(pos: np.ndarray):
    n = len(pos)
    if n <= 1:
        return np.array([], dtype=np.float32)
    diff = pos[:, None, :] - pos[None, :, :]
    dist = np.linalg.norm(diff, axis=-1)
    iu = np.triu_indices(n, k=1)
    return dist[iu]


@torch.no_grad()
def _warmup_controller(policy, device, granularity, backbone, knn_k, use_subnet_feat, l2_project_learn, topo_feat):
    dummy_pos = torch.rand((80, 2), device=device, dtype=torch.float32) * 1000.0
    dummy_cid = torch.zeros(80, device=device, dtype=torch.long)
    dummy_cid[40:] = 1
    for _ in range(10):
        _ = virtual_force_velocity(dummy_pos, 120.0, 1000.0, v_max=1.0)
        if policy is not None:
            _ = compute_learned_velocity(
                policy, dummy_pos, dummy_cid, 1000.0, knn_k, 1.0,
                granularity, use_subnet_feat=use_subnet_feat,
                backbone=backbone, l2_project_learn=l2_project_learn,
                topo_feat=topo_feat, comm_radius=120.0,
            )
    _sync(device)


@torch.no_grad()
def rollout_policy(
    env,
    policy,
    weight_fn,
    device,
    knn_k=8,
    force_wT=None,
    granularity="global",
    backbone="gcn",
    use_subnet_feat=False,
    no_norm_fusion=False,
    l2_project_learn=False,
    topo_feat=False,
    eval_apf_baseline=False,
    eval_heuristic_only=False,
    apf_mode="centroid",
    apf_w_attract=0.5,
    sequential_step=None,
    sequential_ratio=0.2,
    use_comm_noise=False,
    beacon_delay=0,
    beacon_drop_rate=0.0,
    record_traj=False,
):
    cfg = env.cfg
    degrees, min_dists = [], []
    adv_cos_all, adv_cos_neg = [], []
    ctrl_time_total, steps_run = 0.0, 0
    traj_pos, traj_comp, traj_cov, traj_wT = [], [], [], []

    init_pos = env.alive_positions().copy()
    init_u = _pairwise_dist_upper(init_pos)
    init_safe_mask = init_u >= 5.0
    motion_collided = False

    # Control-plane beacon buffer (stores global 2D coordinates for delayed / ZOH-dropped delivery)
    pos_history = [init_pos.copy()]
    last_rx_pos = init_pos.copy()
    beacon_rng = np.random.default_rng(cfg.seed + 777)

    if record_traj:
        traj_pos.append(init_pos.copy())
        traj_comp.append(env.num_connected_components(use_noise=use_comm_noise))
        traj_cov.append(env.coverage_ratio())
        traj_wT.append(0.0)

    for t in range(cfg.T):
        if sequential_step is not None and t == sequential_step:
            env.apply_secondary_failure(sequential_ratio)
            cur_p = env.alive_positions().copy()
            pos_history = [cur_p.copy()]
            last_rx_pos = cur_p.copy()
            init_safe_mask = _pairwise_dist_upper(cur_p) >= 5.0

        pos_np = env.alive_positions()
        if t > 0:
            pos_history.append(pos_np.copy())

        # Delayed & packet-dropped control-plane coordinates (ZOH on dropped beacons)
        obs_idx = max(0, len(pos_history) - 1 - beacon_delay)
        obs_pos_np = pos_history[obs_idx]
        if beacon_drop_rate > 0.0:
            rx_ok = beacon_rng.random(len(obs_pos_np)) >= beacon_drop_rate
            last_rx_pos = np.where(rx_ok[:, None], obs_pos_np, last_rx_pos)
        else:
            last_rx_pos = obs_pos_np

        positions = torch.tensor(pos_np, device=device, dtype=torch.float32)
        obs_positions = torch.tensor(last_rx_pos, device=device, dtype=torch.float32)

        _sync(device)
        t_ctrl0 = time.perf_counter()
        if eval_heuristic_only:
            v_tensor = virtual_force_velocity(positions, cfg.comm_radius, cfg.area_size, v_max=cfg.v_max)
            wT = 0.0
        elif eval_apf_baseline:
            comp_ids_np = component_ids_from_positions(last_rx_pos, cfg.comm_radius)
            comp_ids = torch.tensor(comp_ids_np, device=device)
            v_tensor = rendezvous_apf_velocity(
                obs_positions, comp_ids, cfg.comm_radius, cfg.area_size,
                v_max=cfg.v_max, w_attract=apf_w_attract, mode=apf_mode
            )
            wT = apf_w_attract
        else:
            if granularity == "subnetwork" or backbone == "hull_ist" or use_subnet_feat or topo_feat:
                comp_ids_np = component_ids_from_positions(last_rx_pos, cfg.comm_radius)
                comp_ids = torch.tensor(comp_ids_np, device=device)
            else:
                comp_ids = None
            # Local virtual force uses real-time direct neighbors (<= R_c); learned branch uses control-plane beacons
            v_heur = virtual_force_velocity(positions, cfg.comm_radius, cfg.area_size, v_max=cfg.v_max)
            v_learn = compute_learned_velocity(
                policy, obs_positions, comp_ids, cfg.area_size, knn_k, cfg.v_max,
                granularity, use_subnet_feat=use_subnet_feat,
                backbone=backbone, l2_project_learn=l2_project_learn,
                topo_feat=topo_feat, comm_radius=cfg.comm_radius,
            )
            wT = force_wT if force_wT is not None else weight_fn(t, cfg.T)
            wE = 1.0 - wT
            v_tensor = fuse_velocities(v_heur, v_learn, wE, wT, cfg.v_max, no_norm_fusion=no_norm_fusion)

            # Measure empirical adversarial cosine rho on active boundary nodes (outside neutral zone)
            nh = v_heur.norm(dim=-1)
            nl = v_learn.norm(dim=-1)
            active = (nh > 0.5 * cfg.v_max) & (nl > 1e-3)
            if active.any():
                cos = (v_heur[active] * v_learn[active]).sum(dim=-1) / (nh[active] * nl[active])
                opp = (-cos).clamp(min=0.0)
                adv_cos_all.append(float(opp.mean().item()))
                neg_mask = cos < 0.0
                if neg_mask.any():
                    adv_cos_neg.append(float((-cos[neg_mask]).mean().item()))
        _sync(device)
        ctrl_time_total += time.perf_counter() - t_ctrl0
        steps_run += 1

        v = v_tensor.cpu().numpy()
        env.step(v)
        cur_pos = env.alive_positions()
        cur_deg = env.average_node_degree()
        degrees.append(cur_deg)
        cur_u = _pairwise_dist_upper(cur_pos)
        min_dists.append(float(cur_u.min()) if len(cur_u) > 0 else float(cfg.area_size))
        if not motion_collided and len(cur_u) == len(init_safe_mask) and init_safe_mask.any():
            if (cur_u[init_safe_mask] < 5.0).any():
                motion_collided = True

        if record_traj:
            traj_pos.append(cur_pos.copy())
            traj_comp.append(env.num_connected_components(use_noise=use_comm_noise))
            traj_cov.append(env.coverage_ratio())
            traj_wT.append(float(wT))

        if env.is_recovered(use_noise=use_comm_noise):
            cov = env.coverage_ratio()
            return {
                "t_r": t + 1, "cov": cov, "lcc_cov": cov,
                "and_traj": float(np.mean(degrees)), "and_final": float(cur_deg),
                "ctrl_ms_step": 1000.0 * ctrl_time_total / max(steps_run, 1),
                "min_dist": float(np.min(min_dists)),
                "min_dist_final": float(min_dists[-1]),
                "motion_collided": motion_collided,
                "adv_cos_all": float(np.mean(adv_cos_all)) if adv_cos_all else 0.0,
                "adv_cos_neg": float(np.mean(adv_cos_neg)) if adv_cos_neg else 0.0,
                "traj": (traj_pos, traj_comp, traj_cov, traj_wT) if record_traj else None,
            }

    return {
        "t_r": None, "cov": env.coverage_ratio(), "lcc_cov": env.largest_component_coverage_ratio(),
        "and_traj": float(np.mean(degrees)) if degrees else 0.0,
        "and_final": float(degrees[-1]) if degrees else 0.0,
        "ctrl_ms_step": 1000.0 * ctrl_time_total / max(steps_run, 1),
        "min_dist": float(np.min(min_dists)) if min_dists else float(cfg.area_size),
        "min_dist_final": float(min_dists[-1]) if min_dists else float(cfg.area_size),
        "motion_collided": motion_collided,
        "adv_cos_all": float(np.mean(adv_cos_all)) if adv_cos_all else 0.0,
        "adv_cos_neg": float(np.mean(adv_cos_neg)) if adv_cos_neg else 0.0,
        "traj": (traj_pos, traj_comp, traj_cov, traj_wT) if record_traj else None,
    }


def evaluate(args):
    device = torch.device("cpu" if args.cpu else ("cuda" if torch.cuda.is_available() else "cpu"))

    if args.eval_apf_baseline or args.eval_heuristic_only:
        policy = None
        granularity = "global"
        backbone = "heuristic" if args.eval_heuristic_only else "apf"
        use_subnet_feat, no_norm_fusion, l2_project_learn, topo_feat = False, False, False, False
        knn_k, force_wT, weight_fn = 8, None, None
    else:
        ckpt = torch.load(args.ckpt, map_location=device)
        cargs = ckpt["args"]
        granularity = ckpt.get("granularity", cargs.get("granularity", "global"))
        backbone = ckpt.get("backbone", cargs.get("backbone", "gcn"))
        use_subnet_feat = cargs.get("use_subnet_feat", False)
        no_norm_fusion = cargs.get("no_norm_fusion", False)
        l2_project_learn = cargs.get("l2_project_learn", False)
        topo_feat = cargs.get("topo_feat", False)
        knn_k = cargs.get("knn_k", 8)
        in_dim = 9 if topo_feat else (4 if use_subnet_feat else 3)

        policy = build_policy(granularity, backbone, in_dim, cargs["hidden_dim"], cargs["n_layers"]).to(device)
        policy.load_state_dict(ckpt["state_dict"])
        policy.eval()

        force_wT = args.eval_force_wT if args.eval_force_wT is not None else cargs.get("force_wT", None)
        variant = args.eval_variant if args.eval_variant is not None else ckpt["variant"]
        if variant == "fixed":
            weight_fn = GACFixedWeight(lambda0=0.5)
        else:
            k_val = args.eval_awf_k if args.eval_awf_k is not None else cargs.get("awf_k", 30.0)
            s0_val = args.eval_awf_s0 if args.eval_awf_s0 is not None else cargs.get("awf_s0", 0.125)
            weight_fn = GACAdaptiveWeight(k=k_val, s0=s0_val)

    # Warmup kernels before timing any evaluation trials
    _warmup_controller(policy, device, granularity, backbone, knn_k, use_subnet_feat, l2_project_learn, topo_feat)

    grid_side = int(round(np.sqrt(args.n_uavs)))
    cfg = SimConfig(
        area_size=args.area_size, T=args.T, n_uavs_random=args.n_uavs,
        grid_side_uniform=grid_side, comm_noise_std=args.comm_noise_std, seed=args.seed,
    )

    ratios = [float(x) for x in args.failure_ratios.split(",")]
    rows, trial_rows = [], []
    for failure_ratio in ratios:
        recs, covs, ands, and_finals = [], [], [], []
        j_unconds, j_stricts, runtimes, ctrl_ms_list = [], [], [], []
        min_dists, min_dists_fin, adv_all_list, adv_neg_list = [], [], [], []
        raw_collisions, motion_collisions, n_invalid = 0, 0, 0

        for trial in range(args.n_trials):
            env = UAVSwarmEnv(cfg, deployment=args.deployment)
            env.rng = np.random.default_rng(args.seed * 10000 + trial)
            env.positions = env._init_positions()

            if args.failure_mode == "regional":
                env.apply_regional_failure(failure_ratio, n_zones=args.n_zones)
            else:
                env.apply_failure(failure_ratio)

            record_now = (args.save_traj_npz is not None and trial == args.traj_trial and abs(failure_ratio - 0.8) < 1e-6)
            t0 = time.time()
            res = rollout_policy(
                env, policy, weight_fn, device,
                knn_k=knn_k, force_wT=force_wT, granularity=granularity, backbone=backbone,
                use_subnet_feat=use_subnet_feat, no_norm_fusion=no_norm_fusion,
                l2_project_learn=l2_project_learn, topo_feat=topo_feat,
                eval_apf_baseline=args.eval_apf_baseline,
                eval_heuristic_only=args.eval_heuristic_only,
                apf_mode=args.apf_mode, apf_w_attract=args.apf_w_attract,
                sequential_step=args.sequential_step if args.failure_mode == "sequential" else None,
                sequential_ratio=args.sequential_ratio,
                use_comm_noise=(args.comm_noise_std > 0.0),
                beacon_delay=args.beacon_delay,
                beacon_drop_rate=args.beacon_drop_rate,
                record_traj=record_now,
            )
            runtimes.append(time.time() - t0)
            ctrl_ms_list.append(res["ctrl_ms_step"])
            min_dists.append(res["min_dist"])
            min_dists_fin.append(res["min_dist_final"])
            adv_all_list.append(res["adv_cos_all"])
            adv_neg_list.append(res["adv_cos_neg"])
            if res["min_dist"] < 5.0:
                raw_collisions += 1
            if res["motion_collided"]:
                motion_collisions += 1

            if record_now and res["traj"] is not None:
                t_pos, t_comp, t_cov, t_wT = res["traj"]
                out_dir = os.path.dirname(args.save_traj_npz)
                if out_dir:
                    os.makedirs(out_dir, exist_ok=True)
                np.savez(
                    args.save_traj_npz,
                    positions=np.array(t_pos, dtype=object),
                    n_components=np.array(t_comp), coverage=np.array(t_cov),
                    wT=np.array(t_wT), t_r=-1 if res["t_r"] is None else res["t_r"],
                )

            if res["t_r"] is None:
                n_invalid += 1
                j_u = 1.0 + (1.0 - res["cov"])
                j_s = 1.0 + (1.0 - res["lcc_cov"])
                rec_val = np.nan
                cov_val = np.nan
            else:
                rec_val = env.recovery_time_ratio(res["t_r"])
                cov_val = res["cov"]
                recs.append(rec_val)
                covs.append(cov_val)
                ands.append(res["and_traj"])
                and_finals.append(res["and_final"])
                j_u = rec_val + (1.0 - cov_val)
                j_s = rec_val + (1.0 - res["lcc_cov"])

            j_unconds.append(j_u)
            j_stricts.append(j_s)
            if args.save_trials:
                trial_rows.append({
                    "seed": args.seed, "trial": trial, "failure_ratio": failure_ratio,
                    "success": int(res["t_r"] is not None), "REC": rec_val, "COV": cov_val,
                    "J_uncond": j_u, "J_strict": j_s, "motion_coll": int(res["motion_collided"]),
                })

        valid = args.n_trials - n_invalid
        row = {
            "failure_ratio": failure_ratio,
            "REC_mean": float(np.mean(recs)) if recs else np.nan,
            "COV_mean": float(np.mean(covs)) if covs else np.nan,
            "AND_mean": float(np.mean(ands)) if ands else np.nan,
            "AND_final_mean": float(np.mean(and_finals)) if and_finals else np.nan,
            "J_uncond_mean": float(np.mean(j_unconds)),
            "J_strict_mean": float(np.mean(j_stricts)),
            "ctrl_ms_per_step": float(np.mean(ctrl_ms_list)),
            "min_dist_mean": float(np.mean(min_dists)),
            "min_dist_final_mean": float(np.mean(min_dists_fin)),
            "collision_rate": raw_collisions / args.n_trials,
            "motion_coll_rate": motion_collisions / args.n_trials,
            "adv_cos_all": float(np.mean(adv_all_list)),
            "adv_cos_neg": float(np.mean(adv_neg_list)),
            "runtime_mean_s": float(np.mean(runtimes)),
            "runtime_std_s": float(np.std(runtimes)),
            "n_valid_of_50": valid,
        }
        rows.append(row)
        print(
            f"[eval] fail={failure_ratio:.1f} valid={valid}/{args.n_trials} "
            f"REC={row['REC_mean']:.3f} COV={row['COV_mean']:.3f} "
            f"J_str={row['J_strict_mean']:.3f} mColl={100*row['motion_coll_rate']:.1f}% "
            f"rho={row['adv_cos_neg']:.3f} ctrl={row['ctrl_ms_per_step']:.2f}ms/step"
        )

    df = pd.DataFrame(rows)
    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    df.to_csv(args.out, index=False)
    if args.save_trials and trial_rows:
        tpath = args.out.replace(".csv", "_trials.csv")
        pd.DataFrame(trial_rows).to_csv(tpath, index=False)
    print(f"[eval] saved results to {args.out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=str, default=None)
    p.add_argument("--eval_apf_baseline", action="store_true")
    p.add_argument("--eval_heuristic_only", action="store_true")
    p.add_argument("--apf_mode", choices=["centroid", "lcc"], default="centroid")
    p.add_argument("--apf_w_attract", type=float, default=0.5)
    p.add_argument("--deployment", choices=["random", "uniform"], required=True)
    p.add_argument("--out", type=str, required=True)
    p.add_argument("--n_trials", type=int, default=50)
    p.add_argument("--T", type=int, default=400)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--eval_variant", choices=["fixed", "adaptive"], default=None)
    p.add_argument("--eval_awf_k", type=float, default=None)
    p.add_argument("--eval_awf_s0", type=float, default=None)
    p.add_argument("--eval_force_wT", type=float, default=None)
    p.add_argument("--failure_ratios", type=str, default="0.2,0.4,0.6,0.8")
    p.add_argument("--failure_mode", choices=["random", "regional", "sequential"], default="random")
    p.add_argument("--n_zones", type=int, default=2)
    p.add_argument("--sequential_step", type=int, default=100)
    p.add_argument("--sequential_ratio", type=float, default=0.2)
    p.add_argument("--n_uavs", type=int, default=200)
    p.add_argument("--area_size", type=float, default=1000.0)
    p.add_argument("--comm_noise_std", type=float, default=0.0)
    p.add_argument("--beacon_delay", type=int, default=0)
    p.add_argument("--beacon_drop_rate", type=float, default=0.0)
    p.add_argument("--save_trials", action="store_true")
    p.add_argument("--save_traj_npz", type=str, default=None)
    p.add_argument("--traj_trial", type=int, default=0)
    args = p.parse_args()
    evaluate(args)
