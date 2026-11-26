"""
UAV Swarm Self-Healing Simulation Environment (IEEE Revision)
Supports uniform-random, regional/clustered, and sequential failures,
stochastic communication range jitter, strict L2 speed bounds, and
safety distance / LCC coverage metrics.
"""
import numpy as np
import networkx as nx
from dataclasses import dataclass


@dataclass
class SimConfig:
    area_size: float = 1000.0
    comm_radius: float = 120.0
    cov_radius: float = 120.0
    v_max: float = 1.0
    dt: float = 1.0
    T: int = 400
    n_uavs_random: int = 200
    grid_side_uniform: int = 14
    coverage_grid_res: float = 5.0
    comm_noise_std: float = 0.0   # >0 enables per-step stochastic shadowing on R_c
    seed: int = 0


class UAVSwarmEnv:
    def __init__(self, cfg: SimConfig, deployment: str = "random"):
        assert deployment in ("random", "uniform")
        self.cfg = cfg
        self.deployment = deployment
        self.rng = np.random.default_rng(cfg.seed)
        self.positions = self._init_positions()
        self.alive_mask = np.ones(len(self.positions), dtype=bool)
        self.t = 0
        self._coverage_grid = self._build_coverage_grid()

    def _init_positions(self):
        cfg = self.cfg
        if self.deployment == "random":
            pos = self.rng.uniform(0, cfg.area_size, size=(cfg.n_uavs_random, 2))
        else:
            side = cfg.grid_side_uniform
            xs = np.linspace(0, cfg.area_size, side, endpoint=False) + cfg.area_size / (2 * side)
            ys = np.linspace(0, cfg.area_size, side, endpoint=False) + cfg.area_size / (2 * side)
            gx, gy = np.meshgrid(xs, ys)
            pos = np.stack([gx.ravel(), gy.ravel()], axis=1)
        return pos.astype(np.float32)

    def _build_coverage_grid(self):
        cfg = self.cfg
        n = int(cfg.area_size / cfg.coverage_grid_res)
        xs = (np.arange(n) + 0.5) * cfg.coverage_grid_res
        gx, gy = np.meshgrid(xs, xs)
        return np.stack([gx.ravel(), gy.ravel()], axis=1)

    # ------------------------------------------------------------------ #
    # Failure Injection Modes
    # ------------------------------------------------------------------ #
    def apply_failure(self, failure_ratio: float):
        """Uniform random node removal without replacement."""
        n = len(self.positions)
        n_fail = int(round(failure_ratio * n))
        fail_idx = self.rng.choice(n, size=n_fail, replace=False)
        self.alive_mask[fail_idx] = False
        self.t = 0

    def apply_regional_failure(self, failure_ratio: float, n_zones: int = 2):
        """
        Clustered/regional failure: pick n_zones random epicenters inside the arena
        and remove the closest round(failure_ratio * N) UAVs to the union of epicenters.
        """
        n = len(self.positions)
        n_fail = int(round(failure_ratio * n))
        if n_fail <= 0:
            return
        centers = self.rng.uniform(0.15 * self.cfg.area_size, 0.85 * self.cfg.area_size, size=(n_zones, 2))
        dists = np.linalg.norm(self.positions[:, None, :] - centers[None, :, :], axis=-1).min(axis=1)
        fail_idx = np.argsort(dists)[:n_fail]
        self.alive_mask[fail_idx] = False
        self.t = 0

    def apply_secondary_failure(self, extra_ratio: float = 0.2):
        """Mid-rollout sequential failure: disable an additional fraction of currently alive UAVs."""
        alive_idx = np.where(self.alive_mask)[0]
        n_extra = int(round(extra_ratio * len(alive_idx)))
        if n_extra <= 0 or len(alive_idx) - n_extra < 2:
            return
        drop = self.rng.choice(alive_idx, size=n_extra, replace=False)
        self.alive_mask[drop] = False

    # ------------------------------------------------------------------ #
    # Core Quantities
    # ------------------------------------------------------------------ #
    def alive_positions(self):
        return self.positions[self.alive_mask]

    def adjacency(self, use_noise: bool = False):
        pos = self.alive_positions()
        n = len(pos)
        if n == 0:
            return np.zeros((0, 0), dtype=bool)
        diff = pos[:, None, :] - pos[None, :, :]
        dist = np.linalg.norm(diff, axis=-1)
        if use_noise and self.cfg.comm_noise_std > 0.0:
            noise = self.rng.normal(0.0, self.cfg.comm_noise_std, size=(n, n))
            noise = 0.5 * (noise + noise.T)
            eff_rc = np.clip(self.cfg.comm_radius + noise, 0.5 * self.cfg.comm_radius, 1.5 * self.cfg.comm_radius)
            adj = (dist <= eff_rc) & (dist > 1e-9)
        else:
            adj = (dist <= self.cfg.comm_radius) & (dist > 1e-9)
        return adj

    def num_connected_components(self, use_noise: bool = False):
        adj = self.adjacency(use_noise=use_noise)
        if adj.shape[0] == 0:
            return 0
        g = nx.from_numpy_array(adj)
        return nx.number_connected_components(g)

    def _coverage_of_subset(self, pos: np.ndarray) -> float:
        if len(pos) == 0:
            return 0.0
        grid = self._coverage_grid
        covered = np.zeros(len(grid), dtype=bool)
        chunk = 2000
        for i in range(0, len(pos), chunk):
            sub = pos[i:i + chunk]
            d = np.linalg.norm(grid[:, None, :] - sub[None, :, :], axis=-1)
            covered |= (d <= self.cfg.cov_radius).any(axis=1)
        return float(covered.mean())

    def coverage_ratio(self) -> float:
        return self._coverage_of_subset(self.alive_positions())

    def largest_component_coverage_ratio(self) -> float:
        """Coverage of only the largest connected component (for strict unrecovered penalty)."""
        pos = self.alive_positions()
        if len(pos) == 0:
            return 0.0
        adj = self.adjacency()
        g = nx.from_numpy_array(adj)
        lcc = max(nx.connected_components(g), key=len)
        return self._coverage_of_subset(pos[list(lcc)])

    def average_node_degree(self) -> float:
        adj = self.adjacency()
        if adj.shape[0] == 0:
            return 0.0
        return float(adj.sum(axis=1).mean())

    def min_inter_uav_distance(self) -> float:
        pos = self.alive_positions()
        if len(pos) <= 1:
            return float(self.cfg.area_size)
        diff = pos[:, None, :] - pos[None, :, :]
        dist = np.linalg.norm(diff, axis=-1)
        np.fill_diagonal(dist, np.inf)
        return float(dist.min())

    # ------------------------------------------------------------------ #
    # Step Dynamics (Strict L2 Speed Bound)
    # ------------------------------------------------------------------ #
    def step(self, velocities: np.ndarray):
        cfg = self.cfg
        idx = np.where(self.alive_mask)[0]
        norms = np.linalg.norm(velocities, axis=-1, keepdims=True)
        scale = np.minimum(1.0, cfg.v_max / np.maximum(norms, 1e-12))
        v = velocities * scale
        self.positions[idx] = self.positions[idx] + cfg.dt * v
        self.positions[idx] = np.clip(self.positions[idx], 0, cfg.area_size)
        self.t += 1

    def is_recovered(self, use_noise: bool = False):
        return self.num_connected_components(use_noise=use_noise) <= 1

    def recovery_time_ratio(self, t_r):
        return t_r / self.cfg.T
