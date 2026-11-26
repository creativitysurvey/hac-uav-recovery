"""
Aggregate all IEEE 5-seed results into clean summary CSVs and print
ready-to-use tables + paired exact sign-flip permutation p-values.
"""
import argparse
import glob
import itertools
import os
import numpy as np
import pandas as pd


def exact_paired_perm_pvalue(a: np.ndarray, b: np.ndarray) -> float:
    """Two-sided exact paired sign-flip permutation p-value (exact for n=5 seeds: 2^5=32)."""
    diffs = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    obs = abs(diffs.mean())
    n = len(diffs)
    if n == 0 or obs == 0.0:
        return 1.0
    ge = 0
    for signs in itertools.product([-1.0, 1.0], repeat=n):
        val = abs((diffs * np.array(signs)).mean())
        if val >= obs - 1e-12:
            ge += 1
    return ge / (2 ** n)


def load_group(results_dir: str, prefix: str, seeds=(1, 2, 3, 4, 5)):
    dfs = []
    for s in seeds:
        path = os.path.join(results_dir, f"eval_{prefix}_s{s}.csv")
        if os.path.exists(path):
            df = pd.read_csv(path)
            df["seed"] = s
            dfs.append(df)
    return pd.concat(dfs, ignore_index=True) if dfs else None


def summarize_df(df: pd.DataFrame):
    cols = [
        "n_valid_of_50", "REC_mean", "COV_mean", "J_uncond_mean", "J_strict_mean",
        "AND_mean", "AND_final_mean", "ctrl_ms_per_step", "min_dist_mean", "collision_rate", "runtime_mean_s"
    ]
    rows = []
    for fr, g in df.groupby("failure_ratio"):
        row = {"failure_ratio": fr, "n_seeds": g["seed"].nunique()}
        for c in cols:
            if c not in g.columns:
                continue
            v = g[c].dropna().values
            if len(v) == 0:
                row[f"{c}_str"] = "n/a"
                row[f"{c}_mean"] = np.nan
                row[f"{c}_std"] = np.nan
            else:
                row[f"{c}_mean"] = float(v.mean())
                row[f"{c}_std"] = float(v.std())
                fmt = ".1f" if c == "n_valid_of_50" else ".3f"
                row[f"{c}_str"] = f"{v.mean():{fmt}} ± {v.std():{fmt}}"
        rows.append(row)
    return pd.DataFrame(rows)


def main(args):
    rdir = args.results_dir
    files = sorted(glob.glob(os.path.join(rdir, "eval_*_s1.csv")))
    prefixes = [os.path.basename(f)[len("eval_"):-len("_s1.csv")] for f in files]

    all_rows = []
    for pref in prefixes:
        df = load_group(rdir, pref)
        if df is None:
            continue
        s = summarize_df(df)
        s.insert(0, "config", pref)
        all_rows.append(s)

    if not all_rows:
        print("No evaluation CSVs found.")
        return

    full = pd.concat(all_rows, ignore_index=True)
    out_csv = os.path.join(rdir, "summary_ieee_all.csv")
    full.to_csv(out_csv, index=False)
    print(f"[saved] {out_csv} ({len(full)} rows across {len(prefixes)} configs)\n")

    print("=== KEY 80% FAILURE SUMMARY (RANDOM DEPLOYMENT) ===")
    key_archs = [
        "hac_cs_random", "hac_cf_random", "hac_fixed_random", "hac_smooth_random",
        "hac_nocard_random", "apf_centroid_random", "hull_ist_random",
        "gac_random", "gat_random", "sgcn_random", "sac_fixed_random", "heuristic_only_random"
    ]
    sub = full[(full["config"].isin(key_archs)) & (full["failure_ratio"] == 0.8)]
    sub = sub.set_index("config").reindex([k for k in key_archs if k in set(sub["config"])]).reset_index()
    show_cols = ["config", "n_valid_of_50_str", "REC_mean_str", "COV_mean_str", "J_uncond_mean_str", "AND_final_mean_str", "ctrl_ms_per_step_str"]
    print(sub[show_cols].to_string(index=False))

    print("\n=== PAIRED SIGNIFICANCE TESTS vs HAC-CS (80% Random Failure, 5 Seeds) ===")
    df_ref = load_group(rdir, "hac_cs_random")
    if df_ref is not None:
        ref80 = df_ref[df_ref["failure_ratio"] == 0.8].sort_values("seed")
        for comp in ["apf_centroid_random", "hull_ist_random", "hac_nocard_random", "gac_random", "gat_random", "sgcn_random"]:
            df_c = load_group(rdir, comp)
            if df_c is None:
                continue
            c80 = df_c[df_c["failure_ratio"] == 0.8].sort_values("seed")
            if len(c80) == len(ref80):
                p_cov = exact_paired_perm_pvalue(ref80["COV_mean"].values, c80["COV_mean"].values)
                p_j = exact_paired_perm_pvalue(ref80["J_uncond_mean"].values, c80["J_uncond_mean"].values)
                print(f"HAC-CS vs {comp:22s} | COV p={p_cov:.4f} | J_uncond p={p_j:.4f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--results_dir", type=str, default="results_ieee")
    args = p.parse_args()
    main(args)
