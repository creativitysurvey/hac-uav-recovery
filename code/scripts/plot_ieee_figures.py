"""
Generate IEEE double-column publication-ready vector PDF figures from results_ieee/:
  - fig2_traj_snapshots.pdf : 2D topology & coverage evolution at 80% failure (t=0, 150, final)
  - fig3_dynamics.pdf       : Temporal evolution of w_T(t), C_t, and C_cov(t) over 400 steps
  - fig4_decouple_heatmap.pdf: 3x3 Train vs Eval Schedule Decoupling Heatmap (Success & COV)
  - fig5_generalization.pdf : 4-panel (w_T phase transition, Zero-shot Scale, Regional voids, CPU ms/step)
"""
import argparse
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8.5,
    "axes.titlesize": 9,
    "axes.labelsize": 8.5,
    "legend.fontsize": 7.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def plot_traj_snapshots(rdir: str, out_dir: str):
    tdir = os.path.join(rdir, "trajectories")
    models = [
        ("HAC-CS (Proposed)", "traj_hac_cs.npz", "#1f77b4"),
        ("HAC-Steep (Collapse)", "traj_hac_steep.npz", "#d62728"),
        ("Rendezvous-APF", "traj_apf.npz", "#ff7f0e"),
        ("GAC (Learned-only)", "traj_gac.npz", "#7f7f7f"),
    ]
    if not all(os.path.exists(os.path.join(tdir, m[1])) for m in models):
        print("[skip] trajectory npz files incomplete")
        return

    fig, axes = plt.subplots(len(models), 3, figsize=(7.1, 7.6), sharex=True, sharey=True)
    for r, (label, fname, color) in enumerate(models):
        d = np.load(os.path.join(tdir, fname), allow_pickle=True)
        pos_list = d["positions"]
        comps = d["n_components"]
        covs = d["coverage"]
        T_len = len(pos_list) - 1
        steps = [0, min(150, T_len), T_len]
        for c, st in enumerate(steps):
            ax = axes[r, c]
            pts = np.asarray(pos_list[st], dtype=float)
            for p in pts:
                ax.add_patch(Circle((p[0], p[1]), 120.0, facecolor=color, alpha=0.08, edgecolor="none"))
            # Draw communication edges
            diff = pts[:, None, :] - pts[None, :, :]
            dist = np.linalg.norm(diff, axis=-1)
            ii, jj = np.where((dist <= 120.0) & (dist > 1e-6))
            for a, b in zip(ii, jj):
                if a < b:
                    ax.plot([pts[a, 0], pts[b, 0]], [pts[a, 1], pts[b, 1]], color=color, lw=0.45, alpha=0.55)
            ax.scatter(pts[:, 0], pts[:, 1], s=8, color=color, edgecolors="k", linewidths=0.25, zorder=3)
            ax.set_xlim(0, 1000)
            ax.set_ylim(0, 1000)
            ax.set_aspect("equal")
            ax.set_title(f"t={st} | C={comps[st]}, COV={covs[st]:.2f}", pad=2)
            if c == 0:
                ax.set_ylabel(label, fontweight="bold")
            if r == len(models) - 1:
                ax.set_xlabel("x (m)")
    fig.tight_layout(h_pad=0.6, w_pad=0.4)
    out_p = os.path.join(out_dir, "fig2_traj_snapshots.pdf")
    fig.savefig(out_p, bbox_inches="tight")
    plt.close(fig)
    print(f"[saved] {out_p}")


def plot_dynamics(rdir: str, out_dir: str):
    tdir = os.path.join(rdir, "trajectories")
    specs = [
        ("HAC-CS (Proposed)", "traj_hac_cs.npz", "#1f77b4", "-"),
        ("HAC-Steep", "traj_hac_steep.npz", "#d62728", "--"),
        ("Rendezvous-APF", "traj_apf.npz", "#ff7f0e", "-."),
        ("Hull-IST", "traj_hull_ist.npz", "#2ca02c", ":"),
        ("GAC", "traj_gac.npz", "#7f7f7f", (0, (3, 1, 1, 1))),
    ]
    if not os.path.exists(os.path.join(tdir, "traj_hac_cs.npz")):
        return

    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.15))
    t_grid = np.arange(401)
    w_smooth = 1.0 / (1.0 + np.exp(-5.0 * (t_grid / 400.0 - 0.7)))
    w_steep = 1.0 / (1.0 + np.exp(-30.0 * (t_grid / 400.0 - 0.125)))
    axes[0].plot(t_grid, w_smooth, color="#1f77b4", lw=1.6, label=r"Smooth ($\kappa=5, s_0=0.7$)")
    axes[0].plot(t_grid, w_steep, color="#d62728", lw=1.6, ls="--", label=r"Steep ($\kappa=30, s_0=0.125$)")
    axes[0].axhline(0.5, color="k", lw=0.7, ls=":")
    axes[0].set_title("(a) Gating Weight $w_T(t; T)$")
    axes[0].set_xlabel("Time step $t$")
    axes[0].set_ylabel("$w_T$")
    axes[0].legend(frameon=False, loc="lower right")
    axes[0].grid(True, ls="--", alpha=0.35)

    for label, fname, color, ls in specs:
        p = os.path.join(tdir, fname)
        if not os.path.exists(p):
            continue
        d = np.load(p, allow_pickle=True)
        ts = np.arange(len(d["n_components"]))
        axes[1].plot(ts, d["n_components"], color=color, ls=ls, lw=1.4, label=label)
        axes[2].plot(ts, d["coverage"], color=color, ls=ls, lw=1.4, label=label)

    axes[1].axhline(1, color="k", lw=0.7, ls=":")
    axes[1].set_title("(b) Connected Components $C_t$")
    axes[1].set_xlabel("Time step $t$")
    axes[1].set_ylabel("$C_t$")
    axes[1].grid(True, ls="--", alpha=0.35)

    axes[2].set_title("(c) Spatial Coverage $C_{\\mathrm{cov}}(t)$")
    axes[2].set_xlabel("Time step $t$")
    axes[2].set_ylabel("$C_{\\mathrm{cov}}$")
    axes[2].grid(True, ls="--", alpha=0.35)
    axes[2].legend(frameon=False, loc="lower left", fontsize=6.8)

    fig.tight_layout(w_pad=0.8)
    out_p = os.path.join(out_dir, "fig3_dynamics.pdf")
    fig.savefig(out_p, bbox_inches="tight")
    plt.close(fig)
    print(f"[saved] {out_p}")


def plot_decouple_heatmap(df_all: pd.DataFrame, out_dir: str):
    mapping = {
        (0, 0): "hac_fixed_random",
        (0, 1): "dec_trainFixed_evalSmooth_random",
        (0, 2): "dec_trainFixed_evalSteep_random",
        (1, 0): "dec_trainSmooth_evalFixed_random",
        (1, 1): "hac_smooth_random",
        (1, 2): "dec_trainSmooth_evalSteep_random",
        (2, 0): "hac_cf_random",
        (2, 1): "hac_cs_random",
        (2, 2): "hac_steep_random",
    }
    mat_succ = np.full((3, 3), np.nan)
    mat_cov = np.full((3, 3), np.nan)
    sub = df_all[df_all["failure_ratio"] == 0.8].set_index("config")
    for (r, c), cfg in mapping.items():
        if cfg in sub.index:
            mat_succ[r, c] = sub.loc[cfg, "n_valid_of_50_mean"]
            mat_cov[r, c] = sub.loc[cfg, "COV_mean_mean"]
    if np.isnan(mat_succ).any():
        print("[skip] decouple matrix incomplete for heatmap")
        return

    labels = ["Fixed\n(50/50)", "Smooth\n(5, 0.7)", "Steep\n(30, 0.125)"]
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.6))
    for ax, mat, title, fmt, vmin, vmax in [
        (axes[0], mat_succ, "(a) Recovery Success / 50 (80% Failure)", "{:.1f}", 0, 50),
        (axes[1], mat_cov, "(b) Post-Recovery Coverage COV (80% Failure)", "{:.3f}", 0.35, 0.65),
    ]:
        im = ax.imshow(mat, cmap="YlGnBu", vmin=vmin, vmax=vmax)
        ax.set_xticks(range(3)); ax.set_xticklabels(labels)
        ax.set_yticks(range(3)); ax.set_yticklabels(labels)
        ax.set_xlabel("Evaluation Schedule $w_T^{\\mathrm{eval}}$")
        ax.set_ylabel("Training Schedule $w_T^{\\mathrm{train}}$")
        ax.set_title(title)
        for i in range(3):
            for j in range(3):
                txt_col = "white" if mat[i, j] > (vmin + 0.6 * (vmax - vmin)) else "black"
                ax.text(j, i, fmt.format(mat[i, j]), ha="center", va="center", color=txt_col, fontweight="bold")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    out_p = os.path.join(out_dir, "fig4_decouple_heatmap.pdf")
    fig.savefig(out_p, bbox_inches="tight")
    plt.close(fig)
    print(f"[saved] {out_p}")


def plot_generalization(df_all: pd.DataFrame, rdir: str, out_dir: str):
    fig, axes = plt.subplots(2, 2, figsize=(7.1, 4.8))
    sub = df_all.set_index(["config", "failure_ratio"])

    # (a) Fixed-weight w_T phase transition
    wts = [0.10, 0.25, 0.40, 0.50, 0.60, 0.75, 0.90]
    succ_m, succ_s, cov_m = [], [], []
    for w in wts:
        key = (f"sweep_wT_{f'{w:.2f}'.replace('.', '')}", 0.8)
        if key in sub.index:
            succ_m.append(sub.loc[key, "n_valid_of_50_mean"])
            succ_s.append(sub.loc[key, "n_valid_of_50_std"])
            cov_m.append(sub.loc[key, "COV_mean_mean"])
        else:
            succ_m.append(np.nan); succ_s.append(0.0); cov_m.append(np.nan)
    ax = axes[0, 0]
    ax.errorbar(wts, succ_m, yerr=succ_s, marker="o", color="#1f77b4", lw=1.5, capsize=2.5, label="Success/50")
    ax.axvline(0.5, color="#d62728", ls="--", lw=1.0, label="Prop. 2 boundary ($w_E=w_T$)")
    ax.set_xlabel("Constant learned weight $w_T$")
    ax.set_ylabel("Success / 50")
    ax.set_title("(a) Phase Transition Across Fixed $w_T$")
    ax.set_ylim(0, 54); ax.grid(True, ls="--", alpha=0.35); ax.legend(frameon=False, loc="lower left")

    # (b) Zero-shot scale transfer
    scales = [100, 150, 200, 300, 400, 500]
    ax = axes[0, 1]
    for tag, label, col, mk in [
        ("hac_cs", "HAC-CS (Zero-Shot)", "#1f77b4", "o"),
        ("apf", "Rendezvous-APF", "#ff7f0e", "s"),
        ("hull_ist", "Hull-IST", "#2ca02c", "^"),
    ]:
        ys, es = [], []
        for N in scales:
            key = (f"scale_N{N}_{tag}", 0.8)
            if key in sub.index:
                ys.append(sub.loc[key, "J_uncond_mean_mean"])
                es.append(sub.loc[key, "J_uncond_mean_std"])
            else:
                ys.append(np.nan); es.append(0.0)
        ax.errorbar(scales, ys, yerr=es, marker=mk, color=col, lw=1.4, capsize=2.5, label=label)
    ax.axvline(200, color="gray", ls=":", lw=1.0)
    ax.set_xlabel("Initial swarm size $N_0$")
    ax.set_ylabel(r"Unconditional cost $\tilde{J}_c$ ($\downarrow$)")
    ax.set_title("(b) Zero-Shot Swarm Scale Transfer (80% Fail)")
    ax.grid(True, ls="--", alpha=0.35); ax.legend(frameon=False)

    # (c) Regional clustered failure (2 large voids)
    ax = axes[1, 0]
    frs = [0.4, 0.6, 0.8]
    x = np.arange(len(frs))
    width = 0.2
    for idx, (tag, label, col) in enumerate([
        ("hac_cs", "HAC-CS", "#1f77b4"),
        ("hac_cf", "HAC-CF", "#17becf"),
        ("apf", "Rendezvous-APF", "#ff7f0e"),
        ("hull_ist", "Hull-IST", "#2ca02c"),
    ]):
        ys = [sub.loc[(f"regional_{tag}", f), "J_uncond_mean_mean"] if (f"regional_{tag}", f) in sub.index else np.nan for f in frs]
        ax.bar(x + (idx - 1.5) * width, ys, width, label=label, color=col, alpha=0.88)
    ax.set_xticks(x); ax.set_xticklabels(["40%", "60%", "80%"])
    ax.set_xlabel("Regional failure ratio (2 voids)")
    ax.set_ylabel(r"Unconditional cost $\tilde{J}_c$ ($\downarrow$)")
    ax.set_title("(c) Regional Clustered Failure")
    ax.grid(True, axis="y", ls="--", alpha=0.35); ax.legend(frameon=False, ncol=2)

    # (d) Onboard CPU per-step latency vs scale
    ax = axes[1, 1]
    cpu_ns = [100, 200, 300, 500]
    for tag, label, col, mk in [("hac_cs", "HAC-CS (4-L GCN)", "#1f77b4", "o"), ("hull_ist", "Hull-IST (Convex Hull)", "#2ca02c", "^")]:
        ms = []
        for N in cpu_ns:
            p = os.path.join(rdir, f"eval_cpu_N{N}_{tag}.csv")
            ms.append(pd.read_csv(p)["ctrl_ms_per_step"].iloc[0] if os.path.exists(p) else np.nan)
        ax.plot(cpu_ns, ms, marker=mk, color=col, lw=1.5, label=label)
    ax.set_xlabel("Initial swarm size $N_0$")
    ax.set_ylabel("CPU latency (ms / step)")
    ax.set_title("(d) Onboard CPU Single-Step Control Latency")
    ax.grid(True, ls="--", alpha=0.35); ax.legend(frameon=False)

    fig.tight_layout()
    out_p = os.path.join(out_dir, "fig5_generalization.pdf")
    fig.savefig(out_p, bbox_inches="tight")
    plt.close(fig)
    print(f"[saved] {out_p}")


def main(args):
    os.makedirs(args.out_dir, exist_ok=True)
    summary_p = os.path.join(args.results_dir, "summary_ieee_all.csv")
    df_all = pd.read_csv(summary_p) if os.path.exists(summary_p) else None
    plot_traj_snapshots(args.results_dir, args.out_dir)
    plot_dynamics(args.results_dir, args.out_dir)
    if df_all is not None:
        plot_decouple_heatmap(df_all, args.out_dir)
        plot_generalization(df_all, args.results_dir, args.out_dir)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--results_dir", type=str, default="results_ieee")
    p.add_argument("--out_dir", type=str, default="../paper/figs")
    args = p.parse_args()
    main(args)
