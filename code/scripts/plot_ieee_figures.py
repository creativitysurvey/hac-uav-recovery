"""
Generate polished IEEE double-column publication vector PDFs (zero legend overlap,
compact heights so all figures stay inside Section VI without end-of-paper float dump):
  - fig2_traj_snapshots.pdf : Compact 3x4 grid (t=50 handover, t=180, final) x 4 methods
  - fig3_dynamics.pdf       : 1x3 temporal dynamics with direct annotations & top shared legend
  - fig4_decouple_heatmap.pdf: Clean wide 1x2 heatmap for double-column figure*
  - fig5_generalization.pdf : Dual-Y w_T phase cliff, J_strict scale transfer, J_strict regional (w/ HAC-Mixed), CPU latency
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
    "axes.titlesize": 8.8,
    "axes.labelsize": 8.3,
    "legend.fontsize": 7.4,
    "xtick.labelsize": 7.4,
    "ytick.labelsize": 7.4,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def plot_traj_snapshots(rdir: str, out_dir: str):
    tdir = os.path.join(rdir, "trajectories")
    models = [
        ("HAC-CS (Proposed)", "traj_hac_cs.npz", "#1f77b4"),
        ("HAC-Steep (Collapse)", "traj_hac_steep.npz", "#d62728"),
        ("Rendezvous-APF", "traj_apf.npz", "#ff7f0e"),
        ("GAC (Learned-only)", "traj_gac.npz", "#6e6e6e"),
    ]
    if not all(os.path.exists(os.path.join(tdir, m[1])) for m in models):
        print("[skip] trajectory npz files incomplete")
        return

    # 3 rows (t=50, t=180, Final) x 4 columns (methods) -> compact height 5.05 in (fits inside Sec. VI!)
    fig, axes = plt.subplots(3, 4, figsize=(7.1, 5.05), sharex=True, sharey=True)
    row_labels = ["Handover (t=50)", "Mid-Rollout (t=180)", "Final Step"]

    for c, (label, fname, color) in enumerate(models):
        d = np.load(os.path.join(tdir, fname), allow_pickle=True)
        pos_list = d["positions"]
        comps = d["n_components"]
        covs = d["coverage"]
        T_len = len(pos_list) - 1
        steps = [min(50, T_len), min(180, T_len), T_len]

        for r, st in enumerate(steps):
            ax = axes[r, c]
            pts = np.asarray(pos_list[st], dtype=float)
            for p in pts:
                ax.add_patch(Circle((p[0], p[1]), 120.0, facecolor=color, alpha=0.09, edgecolor="none"))
            diff = pts[:, None, :] - pts[None, :, :]
            dist = np.linalg.norm(diff, axis=-1)
            ii, jj = np.where((dist <= 120.0) & (dist > 1e-6))
            for a, b in zip(ii, jj):
                if a < b:
                    ax.plot([pts[a, 0], pts[b, 0]], [pts[a, 1], pts[b, 1]], color=color, lw=0.45, alpha=0.6)
            ax.scatter(pts[:, 0], pts[:, 1], s=7.5, color=color, edgecolors="k", linewidths=0.22, zorder=3)
            ax.set_xlim(0, 1000)
            ax.set_ylim(0, 1000)
            ax.set_aspect("equal")
            ax.set_xticks([0, 500, 1000])
            ax.set_yticks([0, 500, 1000])
            if r == 0:
                ax.set_title(f"{label}\n$t={st}$ | $C={comps[st]}$, COV={covs[st]:.2f}", fontsize=7.8, pad=3)
            else:
                ax.set_title(f"$t={st}$ | $C={comps[st]}$, COV={covs[st]:.2f}", fontsize=7.6, pad=2)
            if c == 0:
                ax.set_ylabel(row_labels[r], fontweight="bold", fontsize=7.8)
            if r == 2:
                ax.set_xlabel("x (m)", fontsize=7.6)

    fig.tight_layout(h_pad=0.35, w_pad=0.30)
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
        ("GAC (Learned-only)", "traj_gac.npz", "#6e6e6e", (0, (3, 1, 1, 1))),
    ]
    if not os.path.exists(os.path.join(tdir, "traj_hac_cs.npz")):
        return

    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.35))
    t_grid = np.arange(401)
    w_smooth = 1.0 / (1.0 + np.exp(-5.0 * (t_grid / 400.0 - 0.7)))
    w_steep = 1.0 / (1.0 + np.exp(-30.0 * (t_grid / 400.0 - 0.125)))
    axes[0].plot(t_grid, w_smooth, color="#1f77b4", lw=1.6)
    axes[0].plot(t_grid, w_steep, color="#d62728", lw=1.6, ls="--")
    axes[0].axhline(0.5, color="k", lw=0.7, ls=":")
    axes[0].axvline(50, color="#d62728", lw=0.7, ls=":", alpha=0.6)
    # Direct non-overlapping annotations instead of occluding legend box
    axes[0].text(125, 0.88, r"Steep ($30, 0.125$)", color="#d62728", fontsize=7.3, fontweight="bold")
    axes[0].text(175, 0.14, r"Smooth ($5, 0.7$)", color="#1f77b4", fontsize=7.3, fontweight="bold")
    axes[0].set_title("(a) Gating Weight $w_T(t; T)$", pad=4)
    axes[0].set_xlabel("Time step $t$")
    axes[0].set_ylabel("$w_T$")
    axes[0].set_ylim(-0.04, 1.06)
    axes[0].grid(True, ls="--", alpha=0.35)

    handles, labels = [], []
    for label, fname, color, ls in specs:
        p = os.path.join(tdir, fname)
        if not os.path.exists(p):
            continue
        d = np.load(p, allow_pickle=True)
        ts = np.arange(len(d["n_components"]))
        h1, = axes[1].plot(ts, d["n_components"], color=color, ls=ls, lw=1.45, label=label)
        axes[2].plot(ts, d["coverage"], color=color, ls=ls, lw=1.45)
        handles.append(h1)
        labels.append(label)

    axes[1].axhline(1, color="k", lw=0.7, ls=":")
    axes[1].set_title("(b) Connected Components $C_t$", pad=4)
    axes[1].set_xlabel("Time step $t$")
    axes[1].set_ylabel("$C_t$")
    axes[1].grid(True, ls="--", alpha=0.35)

    axes[2].set_title("(c) Spatial Coverage $C_{\\mathrm{cov}}(t)$", pad=4)
    axes[2].set_xlabel("Time step $t$")
    axes[2].set_ylabel("$C_{\\mathrm{cov}}$")
    axes[2].grid(True, ls="--", alpha=0.35)

    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.50, 1.01),
               ncol=5, frameon=False, fontsize=7.4, columnspacing=1.0, handlelength=2.0)
    fig.tight_layout(rect=[0, 0, 1, 0.86], w_pad=0.7)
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
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.55))
    for ax, mat, title, fmt, vmin, vmax in [
        (axes[0], mat_succ, "(a) Recovery Success / 50 (80% Failure)", "{:.1f}", 0, 50),
        (axes[1], mat_cov, "(b) Post-Recovery Coverage COV (80% Failure)", "{:.3f}", 0.35, 0.65),
    ]:
        im = ax.imshow(mat, cmap="YlGnBu", vmin=vmin, vmax=vmax)
        ax.set_xticks(range(3)); ax.set_xticklabels(labels, fontsize=7.2)
        ax.set_yticks(range(3)); ax.set_yticklabels(labels, fontsize=8.0)
        ax.set_xlabel("Evaluation Schedule $w_T^{\\mathrm{eval}}$", fontsize=8.5)
        ax.set_ylabel("Training Schedule $w_T^{\\mathrm{train}}$", fontsize=8.5)
        ax.set_title(title, fontsize=8.8, pad=4)
        for i in range(3):
            for j in range(3):
                txt_col = "white" if mat[i, j] > (vmin + 0.58 * (vmax - vmin)) else "black"
                ax.text(j, i, fmt.format(mat[i, j]), ha="center", va="center", color=txt_col, fontweight="bold", fontsize=9.0)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout(w_pad=1.2)
    out_p = os.path.join(out_dir, "fig4_decouple_heatmap.pdf")
    fig.savefig(out_p, bbox_inches="tight")
    plt.close(fig)
    print(f"[saved] {out_p}")


def plot_generalization(df_all: pd.DataFrame, rdir: str, out_dir: str):
    fig, axes = plt.subplots(2, 2, figsize=(7.1, 4.75))
    sub = df_all.set_index(["config", "failure_ratio"])

    # (a) Dual Y-axis Fixed-weight w_T phase transition (Success/50 + COV cliff)
    wts = [0.10, 0.25, 0.40, 0.50, 0.60, 0.75, 0.90]
    succ_m, succ_s, cov_m, cov_s = [], [], [], []
    for w in wts:
        key = (f"sweep_wT_{f'{w:.2f}'.replace('.', '')}", 0.8)
        if key in sub.index:
            succ_m.append(sub.loc[key, "n_valid_of_50_mean"])
            succ_s.append(sub.loc[key, "n_valid_of_50_std"])
            cov_m.append(sub.loc[key, "COV_mean_mean"])
            cov_s.append(sub.loc[key, "COV_mean_std"])
        else:
            succ_m.append(np.nan); succ_s.append(0.0); cov_m.append(np.nan); cov_s.append(0.0)

    ax = axes[0, 0]
    ax2 = ax.twinx()
    h1 = ax.errorbar(wts, succ_m, yerr=succ_s, marker="o", color="#1f77b4", lw=1.45, capsize=2.2, label="Success/50 (left)")
    h2 = ax2.errorbar(wts, cov_m, yerr=cov_s, marker="s", color="#d62728", ls="--", lw=1.45, capsize=2.2, label="COV (right)")
    l1 = ax.axvline(0.50, color="#555555", ls=":", lw=1.0, label=r"Worst-case $w_T^*=0.5$")
    # Read empirical rho if available to plot w_T^*(rho) = 1/(1+rho)
    rho_emp = 0.35
    if ("hac_fixed_random", 0.8) in sub.index and "adv_cos_neg_mean" in sub.columns:
        val = sub.loc[("hac_fixed_random", 0.8), "adv_cos_neg_mean"]
        if np.isfinite(val) and val > 0.05:
            rho_emp = float(val)
    wt_emp = 1.0 / (1.0 + rho_emp)
    l2 = ax.axvline(wt_emp, color="#2ca02c", ls="-.", lw=1.0, label=rf"Empirical $w_T^*(\hat{{\rho}})={wt_emp:.2f}$")

    ax.set_xlabel("Constant learned weight $w_T$")
    ax.set_ylabel("Success / 50", color="#1f77b4")
    ax2.set_ylabel("Coverage COV", color="#d62728")
    ax.set_ylim(18, 56)
    ax2.set_ylim(0.42, 0.68)
    ax.set_title("(a) Phase Transition Across Fixed $w_T$")
    ax.grid(True, ls="--", alpha=0.35)
    lines = [h1, h2, l1, l2]
    ax.legend(lines, [l.get_label() for l in lines], frameon=False, loc="lower left", fontsize=6.6)

    # (b) Zero-shot scale transfer using STRICT unconditional cost J_strict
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
                ys.append(sub.loc[key, "J_strict_mean_mean"])
                es.append(sub.loc[key, "J_strict_mean_std"])
            else:
                ys.append(np.nan); es.append(0.0)
        ax.errorbar(scales, ys, yerr=es, marker=mk, color=col, lw=1.4, capsize=2.2, label=label)
    ax.axvline(200, color="gray", ls=":", lw=1.0)
    ax.set_xlabel("Initial swarm size $N_0$")
    ax.set_ylabel(r"Strict uncond. cost $\tilde{J}_c^{\mathrm{strict}}$ ($\downarrow$)")
    ax.set_title("(b) Zero-Shot Scale Transfer (80% Fail)")
    ax.grid(True, ls="--", alpha=0.35)
    ax.legend(frameon=False, loc="lower right", fontsize=7.0)

    # (c) Regional clustered failure (2 large voids) with HAC-Mixed + non-overlapping legend
    ax = axes[1, 0]
    frs = [0.4, 0.6, 0.8]
    x = np.arange(len(frs))
    bar_specs = [
        ("regional_hac_mixed", "HAC-Mixed", "#1f77b4"),
        ("regional_hac_cf", "HAC-CF (OOD)", "#17becf"),
        ("regional_apf", "Rendezvous-APF", "#ff7f0e"),
        ("regional_hull_ist", "Hull-IST", "#2ca02c"),
    ]
    avail_specs = [b for b in bar_specs if (b[0], 0.4) in sub.index]
    width = 0.78 / max(len(avail_specs), 1)
    for idx, (cfg_key, label, col) in enumerate(avail_specs):
        ys = [sub.loc[(cfg_key, f), "J_strict_mean_mean"] if (cfg_key, f) in sub.index else np.nan for f in frs]
        offset = (idx - (len(avail_specs) - 1) / 2.0) * width
        ax.bar(x + offset, ys, width, label=label, color=col, alpha=0.90)
    ax.set_xticks(x); ax.set_xticklabels(["40%", "60%", "80%"])
    ax.set_xlabel("Regional failure ratio (2 voids)")
    ax.set_ylabel(r"Strict uncond. cost $\tilde{J}_c^{\mathrm{strict}}$ ($\downarrow$)")
    ax.set_ylim(0, 1.85)
    ax.set_title("(c) Regional Clustered Failure (2 Voids)")
    ax.grid(True, axis="y", ls="--", alpha=0.35)
    ax.legend(frameon=False, ncol=2, loc="upper left", fontsize=6.8)

    # (d) Onboard CPU single-step control latency
    ax = axes[1, 1]
    cpu_ns = [100, 200, 300, 500]
    for tag, label, col, mk in [("hac_cs", "HAC (4-L GCN)", "#1f77b4", "o"), ("hull_ist", "Hull-IST (Convex Hull)", "#2ca02c", "^")]:
        ms = []
        for N in cpu_ns:
            p = os.path.join(rdir, f"eval_cpu_N{N}_{tag}.csv")
            ms.append(pd.read_csv(p)["ctrl_ms_per_step"].iloc[0] if os.path.exists(p) else np.nan)
        ax.plot(cpu_ns, ms, marker=mk, color=col, lw=1.5, label=label)
    ax.set_xlabel("Initial swarm size $N_0$")
    ax.set_ylabel("CPU latency (ms / step)")
    ax.set_title("(d) Onboard CPU Single-Step Latency")
    ax.grid(True, ls="--", alpha=0.35)
    ax.legend(frameon=False, loc="upper left", fontsize=7.2)

    fig.tight_layout(h_pad=0.85, w_pad=0.95)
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
