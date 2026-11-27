"""
Aggregate refreshed IEEE P0/P1 5-seed CSVs + compute 250-trial matched paired
Wilcoxon signed-rank tests (two-sided, exact normal approx / scipy) and empirical rho.
"""
import argparse
import glob
import math
import os
import numpy as np
import pandas as pd


def wilcoxon_paired_pvalue(a: np.ndarray, b: np.ndarray):
    """Two-sided paired Wilcoxon signed-rank p-value (uses scipy if installed, else exact normal approx)."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    mask = np.isfinite(a) & np.isfinite(b)
    d = a[mask] - b[mask]
    d = d[np.abs(d) > 1e-12]
    n = len(d)
    if n == 0:
        return 1.0, 0
    try:
        from scipy.stats import wilcoxon
        res = wilcoxon(d, alternative="two-sided")
        return float(res.pvalue), n
    except Exception:
        ranks = pd.Series(np.abs(d)).rank(method="average").values
        w_plus = ranks[d > 0].sum()
        mean_w = n * (n + 1) / 4.0
        std_w = math.sqrt(n * (n + 1) * (2 * n + 1) / 24.0)
        z = (abs(w_plus - mean_w) - 0.5) / max(std_w, 1e-12)
        p = math.erfc(z / math.sqrt(2.0))
        return float(p), n


def load_group(rdir, pref):
    dfs = []
    for s in range(1, 6):
        p = os.path.join(rdir, f"eval_{pref}_s{s}.csv")
        if os.path.exists(p):
            dfs.append(pd.read_csv(p).assign(seed=s))
    return pd.concat(dfs, ignore_index=True) if dfs else None


def load_trials(rdir, pref):
    dfs = []
    for s in range(1, 6):
        p = os.path.join(rdir, f"eval_{pref}_s{s}_trials.csv")
        if os.path.exists(p):
            dfs.append(pd.read_csv(p))
    return pd.concat(dfs, ignore_index=True) if dfs else None


def main(args):
    rdir = args.results_dir
    files = sorted(glob.glob(os.path.join(rdir, "eval_*_s1.csv")))
    prefixes = [os.path.basename(f)[len("eval_"):-len("_s1.csv")] for f in files]

    cols = [
        "n_valid_of_50", "REC_mean", "COV_mean", "J_uncond_mean", "J_strict_mean",
        "AND_mean", "AND_final_mean", "ctrl_ms_per_step", "min_dist_mean",
        "min_dist_final_mean", "collision_rate", "motion_coll_rate", "adv_cos_all", "adv_cos_neg"
    ]
    rows = []
    for pref in prefixes:
        df = load_group(rdir, pref)
        if df is None:
            continue
        for fr, g in df.groupby("failure_ratio"):
            row = {"config": pref, "failure_ratio": fr, "n_seeds": g["seed"].nunique()}
            for c in cols:
                if c not in g.columns:
                    continue
                v = g[c].dropna().values
                if len(v) == 0:
                    row[f"{c}_mean"] = np.nan
                    row[f"{c}_std"] = np.nan
                    row[f"{c}_str"] = "n/a"
                else:
                    row[f"{c}_mean"] = float(v.mean())
                    row[f"{c}_std"] = float(v.std())
                    fmt = ".1f" if c == "n_valid_of_50" else ".3f"
                    row[f"{c}_str"] = f"{v.mean():{fmt}} ± {v.std():{fmt}}"
            rows.append(row)

    full = pd.DataFrame(rows)
    out_csv = os.path.join(rdir, "summary_ieee_all.csv")
    full.to_csv(out_csv, index=False)
    print(f"[saved] refreshed {out_csv} ({len(full)} rows)\n")

    def show(title, cfgs, ratios=None, show_cols=None):
        print(f"\n==================== {title} ====================")
        sub = full[full["config"].isin(cfgs)].copy()
        if ratios is not None:
            sub = sub[sub["failure_ratio"].isin(ratios)]
        ord_map = {c: i for i, c in enumerate(cfgs)}
        sub["_o"] = sub["config"].map(ord_map)
        sub = sub.sort_values(["_o", "failure_ratio"])
        if show_cols is None:
            show_cols = [
                "config", "failure_ratio", "n_valid_of_50_str", "REC_mean_str", "COV_mean_str",
                "J_strict_mean_str", "AND_final_mean_str", "motion_coll_rate_str",
                "min_dist_final_mean_str", "ctrl_ms_per_step_str", "adv_cos_neg_str"
            ]
        show_cols = [c for c in show_cols if c in sub.columns]
        print(sub[show_cols].to_string(index=False))

    show("UPDATED RANDOM MAIN (WARMED-UP + MOTION COLL + J_STRICT + RHO)", [
        "hac_fixed_random", "hac_smooth_random", "hac_cf_random", "hac_cs_random",
        "hac_mixed_random", "apf_centroid_random", "hull_ist_random",
        "gac_random", "gat_random", "sgcn_random", "sac_fixed_random", "heuristic_only_random"
    ])

    show("UPDATED UNIFORM MAIN (80% & ALL HAC-SMOOTH)", [
        "hac_smooth_uniform", "hac_fixed_uniform", "hac_cf_uniform", "hac_cs_uniform",
        "apf_centroid_uniform", "hull_ist_uniform", "gac_uniform", "gat_uniform",
        "sgcn_uniform", "sac_fixed_uniform", "heuristic_only_uniform"
    ])

    show("REGIONAL CLUSTERED VOIDS (INCLUDING HAC-MIXED, J_STRICT)", [
        "regional_hac_mixed", "regional_hac_fixed", "regional_hac_cf",
        "regional_hac_cs", "regional_apf", "regional_hull_ist", "regional_gac"
    ], show_cols=["config", "failure_ratio", "n_valid_of_50_str", "REC_mean_str", "COV_mean_str", "J_strict_mean_str"])

    show("CONTROL-PLANE BEACON DELAY & PACKET LOSS (80% RANDOM)", [
        "hac_fixed_random", "beacon_d2_hac_fixed", "beacon_d5_hac_fixed",
        "beacon_drop20_hac_fixed", "beacon_drop40_hac_fixed"
    ], ratios=[0.8], show_cols=["config", "n_valid_of_50_str", "REC_mean_str", "COV_mean_str", "J_strict_mean_str", "motion_coll_rate_str"])

    show("HYPERPARAMETER SENSITIVITY (K_nn & L, 80% RANDOM)", [
        "hac_fixed_random", "sens_K4_L4", "sens_K16_L4", "sens_K8_L2", "sens_K8_L6"
    ], ratios=[0.8], show_cols=["config", "n_valid_of_50_str", "REC_mean_str", "COV_mean_str", "J_strict_mean_str", "ctrl_ms_per_step_str"])

    print("\n==================== 250-TRIAL MATCHED PAIRED WILCOXON TESTS (80% FAILURE) ====================")
    for dep, ref_name in [("random", "hac_fixed_random"), ("uniform", "hac_smooth_uniform")]:
        t_ref = load_trials(rdir, ref_name)
        if t_ref is None:
            continue
        r80 = t_ref[t_ref["failure_ratio"] == 0.8].sort_values(["seed", "trial"])
        for m in ["apf_centroid", "hull_ist", "gac", "gat", "sgcn", "sac_fixed", "heuristic_only"]:
            t_c = load_trials(rdir, f"{m}_{dep}")
            if t_c is None:
                continue
            c80 = t_c[t_c["failure_ratio"] == 0.8].sort_values(["seed", "trial"])
            if len(c80) == len(r80):
                p_js, n_js = wilcoxon_paired_pvalue(r80["J_strict"].values, c80["J_strict"].values)
                p_cov, n_cov = wilcoxon_paired_pvalue(r80["COV"].values, c80["COV"].values)
                print(f"[{dep:7s}] {ref_name:18s} vs {m:14s} | J_strict p={p_js:.3e} (n={n_js}) | paired COV p={p_cov:.3e} (n={n_cov})")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--results_dir", type=str, default="results_ieee")
    args = p.parse_args()
    main(args)
