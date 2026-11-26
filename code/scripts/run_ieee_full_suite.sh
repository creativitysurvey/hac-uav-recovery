#!/usr/bin/env bash
# Complete IEEE Journal 5-Seed Experiment Suite (Batch 1 + Batch 2 + Batch 3)
# Unified settings: --l2_project_learn --conn_scale 120.0 (exact Prop. 2 & dimensionless loss)
set -uo pipefail

cd "$(dirname "$0")/.."
SEEDS="1 2 3 4 5"
DEPLOYMENTS="random uniform"
OUT="results_ieee"
TRAJ="results_ieee/trajectories"
mkdir -p "$OUT" "$TRAJ"

COMMON="--l2_project_learn --conn_scale 120.0 --epochs 300"

run_if_missing () {
    local desc="$1"; shift
    local outfile="$1"; shift
    if [ -f "$outfile" ]; then
        echo "[skip] $desc -> $outfile"
    else
        echo "[run ] $desc -> $outfile"
        "$@"
    fi
}

echo "==================== BATCH 1: 5-SEED MAIN BENCHMARKS & EXTERNAL BASELINES ===================="
for dep in $DEPLOYMENTS; do
    for seed in $SEEDS; do
        # 1. HAC-Fixed (50/50)
        ckpt="$OUT/hac_fixed_${dep}_s${seed}.pt"
        run_if_missing "Train HAC-Fixed ($dep s$seed)" "$ckpt" \
            python scripts/train_hybrid.py --variant fixed --deployment "$dep" --seed "$seed" $COMMON --out "$ckpt"
        run_if_missing "Eval HAC-Fixed ($dep s$seed)" "$OUT/eval_hac_fixed_${dep}_s${seed}.csv" \
            python scripts/evaluate_hybrid.py --ckpt "$ckpt" --deployment "$dep" --seed "$seed" --out "$OUT/eval_hac_fixed_${dep}_s${seed}.csv"

        # 2. HAC-Smooth (k=5, s0=0.7)
        ckpt="$OUT/hac_smooth_${dep}_s${seed}.pt"
        run_if_missing "Train HAC-Smooth ($dep s$seed)" "$ckpt" \
            python scripts/train_hybrid.py --variant adaptive --awf_k 5.0 --awf_s0 0.7 --deployment "$dep" --seed "$seed" $COMMON --out "$ckpt"
        run_if_missing "Eval HAC-Smooth ($dep s$seed)" "$OUT/eval_hac_smooth_${dep}_s${seed}.csv" \
            python scripts/evaluate_hybrid.py --ckpt "$ckpt" --deployment "$dep" --seed "$seed" --out "$OUT/eval_hac_smooth_${dep}_s${seed}.csv"

        # 3. HAC-Steep (k=30, s0=0.125) + Proposed Asymmetric HAC-CF (Steep->Fixed) & HAC-CS (Steep->Smooth)
        ckpt="$OUT/hac_steep_${dep}_s${seed}.pt"
        run_if_missing "Train HAC-Steep ($dep s$seed)" "$ckpt" \
            python scripts/train_hybrid.py --variant adaptive --awf_k 30.0 --awf_s0 0.125 --deployment "$dep" --seed "$seed" $COMMON --out "$ckpt"
        run_if_missing "Eval HAC-Steep ($dep s$seed)" "$OUT/eval_hac_steep_${dep}_s${seed}.csv" \
            python scripts/evaluate_hybrid.py --ckpt "$ckpt" --deployment "$dep" --seed "$seed" --out "$OUT/eval_hac_steep_${dep}_s${seed}.csv"
        run_if_missing "Eval HAC-CF ($dep s$seed)" "$OUT/eval_hac_cf_${dep}_s${seed}.csv" \
            python scripts/evaluate_hybrid.py --ckpt "$ckpt" --deployment "$dep" --eval_variant fixed --seed "$seed" --out "$OUT/eval_hac_cf_${dep}_s${seed}.csv"
        run_if_missing "Eval HAC-CS ($dep s$seed)" "$OUT/eval_hac_cs_${dep}_s${seed}.csv" \
            python scripts/evaluate_hybrid.py --ckpt "$ckpt" --deployment "$dep" --eval_variant adaptive --eval_awf_k 5.0 --eval_awf_s0 0.7 --seed "$seed" --out "$OUT/eval_hac_cs_${dep}_s${seed}.csv"

        # 4. External & Single-Branch Baselines
        # 4a. Heuristic-only
        run_if_missing "Eval Heuristic-only ($dep s$seed)" "$OUT/eval_heuristic_only_${dep}_s${seed}.csv" \
            python scripts/evaluate_hybrid.py --eval_heuristic_only --deployment "$dep" --seed "$seed" --out "$OUT/eval_heuristic_only_${dep}_s${seed}.csv"

        # 4b. Classic Rendezvous-APF (Global Centroid)
        run_if_missing "Eval Rendezvous-APF ($dep s$seed)" "$OUT/eval_apf_centroid_${dep}_s${seed}.csv" \
            python scripts/evaluate_hybrid.py --eval_apf_baseline --apf_mode centroid --deployment "$dep" --seed "$seed" --out "$OUT/eval_apf_centroid_${dep}_s${seed}.csv"

        # 4c. GAC (Learned-only GCN)
        ckpt="$OUT/gac_${dep}_s${seed}.pt"
        run_if_missing "Train GAC ($dep s$seed)" "$ckpt" \
            python scripts/train_hybrid.py --variant fixed --force_wT 1.0 --deployment "$dep" --seed "$seed" $COMMON --out "$ckpt"
        run_if_missing "Eval GAC ($dep s$seed)" "$OUT/eval_gac_${dep}_s${seed}.csv" \
            python scripts/evaluate_hybrid.py --ckpt "$ckpt" --deployment "$dep" --seed "$seed" --out "$OUT/eval_gac_${dep}_s${seed}.csv"

        # 4d. GAT (Learned-only 4-Head GAT)
        ckpt="$OUT/gat_${dep}_s${seed}.pt"
        run_if_missing "Train GAT ($dep s$seed)" "$ckpt" \
            python scripts/train_hybrid.py --variant fixed --backbone gat --force_wT 1.0 --deployment "$dep" --seed "$seed" $COMMON --out "$ckpt"
        run_if_missing "Eval GAT ($dep s$seed)" "$OUT/eval_gat_${dep}_s${seed}.csv" \
            python scripts/evaluate_hybrid.py --ckpt "$ckpt" --deployment "$dep" --seed "$seed" --out "$OUT/eval_gat_${dep}_s${seed}.csv"

        # 4e. SGCN (Learned-only Multi-hop Diffused GCN)
        ckpt="$OUT/sgcn_${dep}_s${seed}.pt"
        run_if_missing "Train SGCN ($dep s$seed)" "$ckpt" \
            python scripts/train_hybrid.py --variant fixed --backbone sgcn --force_wT 1.0 --deployment "$dep" --seed "$seed" $COMMON --out "$ckpt"
        run_if_missing "Eval SGCN ($dep s$seed)" "$OUT/eval_sgcn_${dep}_s${seed}.csv" \
            python scripts/evaluate_hybrid.py --ckpt "$ckpt" --deployment "$dep" --seed "$seed" --out "$OUT/eval_sgcn_${dep}_s${seed}.csv"

        # 4f. SAC-Fixed (Subnetwork rigid learned-only)
        ckpt="$OUT/sac_fixed_${dep}_s${seed}.pt"
        run_if_missing "Train SAC-Fixed ($dep s$seed)" "$ckpt" \
            python scripts/train_hybrid.py --variant fixed --granularity subnetwork --force_wT 1.0 --deployment "$dep" --seed "$seed" $COMMON --out "$ckpt"
        run_if_missing "Eval SAC-Fixed ($dep s$seed)" "$OUT/eval_sac_fixed_${dep}_s${seed}.csv" \
            python scripts/evaluate_hybrid.py --ckpt "$ckpt" --deployment "$dep" --seed "$seed" --out "$OUT/eval_sac_fixed_${dep}_s${seed}.csv"

        # 4g. Hull-IST (Convex-Hull Multipartite Subnetwork Rigid Hybrid, R2C-style IST)
        ckpt="$OUT/hull_ist_${dep}_s${seed}.pt"
        run_if_missing "Train Hull-IST ($dep s$seed)" "$ckpt" \
            python scripts/train_hybrid.py --variant fixed --backbone hull_ist --deployment "$dep" --seed "$seed" $COMMON --out "$ckpt"
        run_if_missing "Eval Hull-IST ($dep s$seed)" "$OUT/eval_hull_ist_${dep}_s${seed}.csv" \
            python scripts/evaluate_hybrid.py --ckpt "$ckpt" --deployment "$dep" --seed "$seed" --out "$OUT/eval_hull_ist_${dep}_s${seed}.csv"

        # 5. HSC Counter-Experiment (Fixed / Steep / Smooth)
        ckpt="$OUT/hsc_fixed_${dep}_s${seed}.pt"
        run_if_missing "Train HSC-Fixed ($dep s$seed)" "$ckpt" \
            python scripts/train_hybrid.py --variant fixed --granularity subnetwork --deployment "$dep" --seed "$seed" $COMMON --out "$ckpt"
        run_if_missing "Eval HSC-Fixed ($dep s$seed)" "$OUT/eval_hsc_fixed_${dep}_s${seed}.csv" \
            python scripts/evaluate_hybrid.py --ckpt "$ckpt" --deployment "$dep" --seed "$seed" --out "$OUT/eval_hsc_fixed_${dep}_s${seed}.csv"

        ckpt="$OUT/hsc_steep_${dep}_s${seed}.pt"
        run_if_missing "Train HSC-Steep ($dep s$seed)" "$ckpt" \
            python scripts/train_hybrid.py --variant adaptive --granularity subnetwork --awf_k 30.0 --awf_s0 0.125 --deployment "$dep" --seed "$seed" $COMMON --out "$ckpt"
        run_if_missing "Eval HSC-Steep ($dep s$seed)" "$OUT/eval_hsc_steep_${dep}_s${seed}.csv" \
            python scripts/evaluate_hybrid.py --ckpt "$ckpt" --deployment "$dep" --seed "$seed" --out "$OUT/eval_hsc_steep_${dep}_s${seed}.csv"

        ckpt="$OUT/hsc_smooth_${dep}_s${seed}.pt"
        run_if_missing "Train HSC-Smooth ($dep s$seed)" "$ckpt" \
            python scripts/train_hybrid.py --variant adaptive --granularity subnetwork --awf_k 5.0 --awf_s0 0.7 --deployment "$dep" --seed "$seed" $COMMON --out "$ckpt"
        run_if_missing "Eval HSC-Smooth ($dep s$seed)" "$OUT/eval_hsc_smooth_${dep}_s${seed}.csv" \
            python scripts/evaluate_hybrid.py --ckpt "$ckpt" --deployment "$dep" --seed "$seed" --out "$OUT/eval_hsc_smooth_${dep}_s${seed}.csv"
    done
done

echo "==================== BATCH 1B: CARDINALITY ABLATION, SCHEDULE SWEEP & 3x3 MATRIX ===================="
for seed in $SEEDS; do
    # Cardinality-norm training ablation (Eq. 5 w/o -log(ni*nj))
    ckpt="$OUT/hac_nocard_random_s${seed}.pt"
    run_if_missing "Train HAC-NoCard (s$seed)" "$ckpt" \
        python scripts/train_hybrid.py --variant fixed --no_card_norm --deployment random --seed "$seed" $COMMON --out "$ckpt"
    run_if_missing "Eval HAC-NoCard (s$seed)" "$OUT/eval_hac_nocard_random_s${seed}.csv" \
        python scripts/evaluate_hybrid.py --ckpt "$ckpt" --deployment random --seed "$seed" --out "$OUT/eval_hac_nocard_random_s${seed}.csv"

    # Remaining Schedule Steepness Sweep points
    for cfg_pair in "10.0 0.125 k10_s0125" "30.0 0.5 k30_s05" "10.0 0.5 k10_s05"; do
        set -- $cfg_pair
        k_val="$1"; s0_val="$2"; tag="$3"
        ckpt="$OUT/hac_${tag}_random_s${seed}.pt"
        run_if_missing "Train HAC-$tag (s$seed)" "$ckpt" \
            python scripts/train_hybrid.py --variant adaptive --awf_k "$k_val" --awf_s0 "$s0_val" --deployment random --seed "$seed" $COMMON --out "$ckpt"
        run_if_missing "Eval HAC-$tag (s$seed)" "$OUT/eval_hac_${tag}_random_s${seed}.csv" \
            python scripts/evaluate_hybrid.py --ckpt "$ckpt" --deployment random --seed "$seed" --out "$OUT/eval_hac_${tag}_random_s${seed}.csv"
    done

    # Remaining 4 off-diagonal cells of 3x3 Decoupled Matrix (Fixed->Smooth, Fixed->Steep, Smooth->Fixed, Smooth->Steep)
    run_if_missing "Decouple Fixed->Smooth (s$seed)" "$OUT/eval_dec_trainFixed_evalSmooth_random_s${seed}.csv" \
        python scripts/evaluate_hybrid.py --ckpt "$OUT/hac_fixed_random_s${seed}.pt" --deployment random \
            --eval_variant adaptive --eval_awf_k 5.0 --eval_awf_s0 0.7 --seed "$seed" --out "$OUT/eval_dec_trainFixed_evalSmooth_random_s${seed}.csv"
    run_if_missing "Decouple Fixed->Steep (s$seed)" "$OUT/eval_dec_trainFixed_evalSteep_random_s${seed}.csv" \
        python scripts/evaluate_hybrid.py --ckpt "$OUT/hac_fixed_random_s${seed}.pt" --deployment random \
            --eval_variant adaptive --eval_awf_k 30.0 --eval_awf_s0 0.125 --seed "$seed" --out "$OUT/eval_dec_trainFixed_evalSteep_random_s${seed}.csv"
    run_if_missing "Decouple Smooth->Fixed (s$seed)" "$OUT/eval_dec_trainSmooth_evalFixed_random_s${seed}.csv" \
        python scripts/evaluate_hybrid.py --ckpt "$OUT/hac_smooth_random_s${seed}.pt" --deployment random \
            --eval_variant fixed --seed "$seed" --out "$OUT/eval_dec_trainSmooth_evalFixed_random_s${seed}.csv"
    run_if_missing "Decouple Smooth->Steep (s$seed)" "$OUT/eval_dec_trainSmooth_evalSteep_random_s${seed}.csv" \
        python scripts/evaluate_hybrid.py --ckpt "$OUT/hac_smooth_random_s${seed}.pt" --deployment random \
            --eval_variant adaptive --eval_awf_k 30.0 --eval_awf_s0 0.125 --seed "$seed" --out "$OUT/eval_dec_trainSmooth_evalSteep_random_s${seed}.csv"
done

echo "==================== BATCH 2: ROBUSTNESS, GENERALIZATION & PHASE TRANSITION ===================="
for seed in $SEEDS; do
    # 2A. Fixed-weight w_T phase transition sweep (Prop. 2 verification at 80% random failure)
    for wT in 0.10 0.25 0.40 0.50 0.60 0.75 0.90; do
        tag="${wT/./}"
        run_if_missing "wT sweep wT=$wT (s$seed)" "$OUT/eval_sweep_wT_${tag}_s${seed}.csv" \
            python scripts/evaluate_hybrid.py --ckpt "$OUT/hac_steep_random_s${seed}.pt" --deployment random \
                --eval_force_wT "$wT" --failure_ratios "0.8" --seed "$seed" --out "$OUT/eval_sweep_wT_${tag}_s${seed}.csv"
    done

    # 2B. Zero-shot Swarm Scale Transfer (density-preserving D_A = 1000 * sqrt(N/200), 80% failure)
    for pair in "100 707.1" "150 866.0" "200 1000.0" "300 1224.7" "400 1414.2" "500 1581.1"; do
        set -- $pair
        N="$1"; DA="$2"
        run_if_missing "Scale N=$N HAC-CS (s$seed)" "$OUT/eval_scale_N${N}_hac_cs_s${seed}.csv" \
            python scripts/evaluate_hybrid.py --ckpt "$OUT/hac_steep_random_s${seed}.pt" --deployment random \
                --eval_variant adaptive --eval_awf_k 5.0 --eval_awf_s0 0.7 --n_uavs "$N" --area_size "$DA" \
                --failure_ratios "0.8" --seed "$seed" --out "$OUT/eval_scale_N${N}_hac_cs_s${seed}.csv"
        run_if_missing "Scale N=$N APF (s$seed)" "$OUT/eval_scale_N${N}_apf_s${seed}.csv" \
            python scripts/evaluate_hybrid.py --eval_apf_baseline --apf_mode centroid --deployment random \
                --n_uavs "$N" --area_size "$DA" --failure_ratios "0.8" --seed "$seed" --out "$OUT/eval_scale_N${N}_apf_s${seed}.csv"
        run_if_missing "Scale N=$N Hull-IST (s$seed)" "$OUT/eval_scale_N${N}_hull_ist_s${seed}.csv" \
            python scripts/evaluate_hybrid.py --ckpt "$OUT/hull_ist_random_s${seed}.pt" --deployment random \
                --n_uavs "$N" --area_size "$DA" --failure_ratios "0.8" --seed "$seed" --out "$OUT/eval_scale_N${N}_hull_ist_s${seed}.csv"
    done

    # 2C. Regional Clustered Failure (2 large voids, 60% & 80%)
    for tag in hac_cf hac_cs apf hull_ist gac; do
        out_f="$OUT/eval_regional_${tag}_s${seed}.csv"
        if [ "$tag" = "hac_cf" ]; then
            run_if_missing "Regional HAC-CF (s$seed)" "$out_f" \
                python scripts/evaluate_hybrid.py --ckpt "$OUT/hac_steep_random_s${seed}.pt" --deployment random \
                    --eval_variant fixed --failure_mode regional --n_zones 2 --failure_ratios "0.4,0.6,0.8" --seed "$seed" --out "$out_f"
        elif [ "$tag" = "hac_cs" ]; then
            run_if_missing "Regional HAC-CS (s$seed)" "$out_f" \
                python scripts/evaluate_hybrid.py --ckpt "$OUT/hac_steep_random_s${seed}.pt" --deployment random \
                    --eval_variant adaptive --eval_awf_k 5.0 --eval_awf_s0 0.7 --failure_mode regional --n_zones 2 --failure_ratios "0.4,0.6,0.8" --seed "$seed" --out "$out_f"
        elif [ "$tag" = "apf" ]; then
            run_if_missing "Regional APF (s$seed)" "$out_f" \
                python scripts/evaluate_hybrid.py --eval_apf_baseline --apf_mode centroid --deployment random \
                    --failure_mode regional --n_zones 2 --failure_ratios "0.4,0.6,0.8" --seed "$seed" --out "$out_f"
        elif [ "$tag" = "hull_ist" ]; then
            run_if_missing "Regional Hull-IST (s$seed)" "$out_f" \
                python scripts/evaluate_hybrid.py --ckpt "$OUT/hull_ist_random_s${seed}.pt" --deployment random \
                    --failure_mode regional --n_zones 2 --failure_ratios "0.4,0.6,0.8" --seed "$seed" --out "$out_f"
        elif [ "$tag" = "gac" ]; then
            run_if_missing "Regional GAC (s$seed)" "$out_f" \
                python scripts/evaluate_hybrid.py --ckpt "$OUT/gac_random_s${seed}.pt" --deployment random \
                    --failure_mode regional --n_zones 2 --failure_ratios "0.4,0.6,0.8" --seed "$seed" --out "$out_f"
        fi
    done

    # 2D. Sequential Mid-Rollout Failure (+20% extra node loss at t=100, initial 60% failure)
    run_if_missing "Sequential HAC-CS (s$seed)" "$OUT/eval_seq_hac_cs_s${seed}.csv" \
        python scripts/evaluate_hybrid.py --ckpt "$OUT/hac_steep_random_s${seed}.pt" --deployment random \
            --eval_variant adaptive --eval_awf_k 5.0 --eval_awf_s0 0.7 --failure_mode sequential --sequential_step 100 --sequential_ratio 0.2 \
            --failure_ratios "0.6" --seed "$seed" --out "$OUT/eval_seq_hac_cs_s${seed}.csv"
    run_if_missing "Sequential APF (s$seed)" "$OUT/eval_seq_apf_s${seed}.csv" \
        python scripts/evaluate_hybrid.py --eval_apf_baseline --apf_mode centroid --deployment random \
            --failure_mode sequential --sequential_step 100 --sequential_ratio 0.2 \
            --failure_ratios "0.6" --seed "$seed" --out "$OUT/eval_seq_apf_s${seed}.csv"
    run_if_missing "Sequential Hull-IST (s$seed)" "$OUT/eval_seq_hull_ist_s${seed}.csv" \
        python scripts/evaluate_hybrid.py --ckpt "$OUT/hull_ist_random_s${seed}.pt" --deployment random \
            --failure_mode sequential --sequential_step 100 --sequential_ratio 0.2 \
            --failure_ratios "0.6" --seed "$seed" --out "$OUT/eval_seq_hull_ist_s${seed}.csv"

    # 2E. Stochastic Communication Range Shadowing (sigma_c = 10m and 20m at 80% failure)
    for sig in 10 20; do
        run_if_missing "Noise sig=$sig HAC-CS (s$seed)" "$OUT/eval_noise${sig}_hac_cs_s${seed}.csv" \
            python scripts/evaluate_hybrid.py --ckpt "$OUT/hac_steep_random_s${seed}.pt" --deployment random \
                --eval_variant adaptive --eval_awf_k 5.0 --eval_awf_s0 0.7 --comm_noise_std "$sig" \
                --failure_ratios "0.8" --seed "$seed" --out "$OUT/eval_noise${sig}_hac_cs_s${seed}.csv"
        run_if_missing "Noise sig=$sig APF (s$seed)" "$OUT/eval_noise${sig}_apf_s${seed}.csv" \
            python scripts/evaluate_hybrid.py --eval_apf_baseline --apf_mode centroid --deployment random \
                --comm_noise_std "$sig" --failure_ratios "0.8" --seed "$seed" --out "$OUT/eval_noise${sig}_apf_s${seed}.csv"
    done
done

# 2F. Onboard CPU Single-Step Latency Benchmark across Swarm Scale (seed 1, 10 trials)
for N in 100 200 300 500; do
    run_if_missing "CPU timing N=$N HAC-CS" "$OUT/eval_cpu_N${N}_hac_cs.csv" \
        python scripts/evaluate_hybrid.py --ckpt "$OUT/hac_steep_random_s1.pt" --deployment random --cpu \
            --eval_variant adaptive --eval_awf_k 5.0 --eval_awf_s0 0.7 --n_uavs "$N" --failure_ratios "0.4" --n_trials 10 --seed 1 --out "$OUT/eval_cpu_N${N}_hac_cs.csv"
    run_if_missing "CPU timing N=$N Hull-IST" "$OUT/eval_cpu_N${N}_hull_ist.csv" \
        python scripts/evaluate_hybrid.py --ckpt "$OUT/hull_ist_random_s1.pt" --deployment random --cpu \
            --n_uavs "$N" --failure_ratios "0.4" --n_trials 10 --seed 1 --out "$OUT/eval_cpu_N${N}_hull_ist.csv"
done

echo "==================== BATCH 3: TRAJECTORY SNAPSHOT EXPORT FOR IEEE FIGURES ===================="
run_if_missing "Traj HAC-CS" "$TRAJ/traj_hac_cs.npz" \
    python scripts/evaluate_hybrid.py --ckpt "$OUT/hac_steep_random_s1.pt" --deployment random \
        --eval_variant adaptive --eval_awf_k 5.0 --eval_awf_s0 0.7 --failure_ratios "0.8" --n_trials 1 --seed 1 \
        --save_traj_npz "$TRAJ/traj_hac_cs.npz" --out "$TRAJ/tmp_cs.csv"
run_if_missing "Traj HAC-Steep" "$TRAJ/traj_hac_steep.npz" \
    python scripts/evaluate_hybrid.py --ckpt "$OUT/hac_steep_random_s1.pt" --deployment random \
        --failure_ratios "0.8" --n_trials 1 --seed 1 --save_traj_npz "$TRAJ/traj_hac_steep.npz" --out "$TRAJ/tmp_steep.csv"
run_if_missing "Traj GAC" "$TRAJ/traj_gac.npz" \
    python scripts/evaluate_hybrid.py --ckpt "$OUT/gac_random_s1.pt" --deployment random \
        --failure_ratios "0.8" --n_trials 1 --seed 1 --save_traj_npz "$TRAJ/traj_gac.npz" --out "$TRAJ/tmp_gac.csv"
run_if_missing "Traj HSC-Smooth" "$TRAJ/traj_hsc_smooth.npz" \
    python scripts/evaluate_hybrid.py --ckpt "$OUT/hsc_smooth_random_s1.pt" --deployment random \
        --failure_ratios "0.8" --n_trials 1 --seed 1 --save_traj_npz "$TRAJ/traj_hsc_smooth.npz" --out "$TRAJ/tmp_hsc.csv"
run_if_missing "Traj APF" "$TRAJ/traj_apf.npz" \
    python scripts/evaluate_hybrid.py --eval_apf_baseline --apf_mode centroid --deployment random \
        --failure_ratios "0.8" --n_trials 1 --seed 1 --save_traj_npz "$TRAJ/traj_apf.npz" --out "$TRAJ/tmp_apf.csv"
run_if_missing "Traj Hull-IST" "$TRAJ/traj_hull_ist.npz" \
    python scripts/evaluate_hybrid.py --ckpt "$OUT/hull_ist_random_s1.pt" --deployment random \
        --failure_ratios "0.8" --n_trials 1 --seed 1 --save_traj_npz "$TRAJ/traj_hull_ist.npz" --out "$TRAJ/tmp_hull.csv"

echo "=== IEEE Full Suite Complete! Running aggregation & plotting ==="
python scripts/aggregate_ieee.py --results_dir "$OUT"
python scripts/plot_ieee_figures.py --results_dir "$OUT" --out_dir "../paper/figs" || echo "[warn] matplotlib missing, skip plotting for now"
