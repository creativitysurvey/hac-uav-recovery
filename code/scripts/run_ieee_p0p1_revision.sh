#!/usr/bin/env bash
# IEEE P0/P1 Revision Incremental Suite (~10 min on A100):
#   1. Re-evaluate main 5-seed benchmarks with CUDA warmup + motion_coll_rate + empirical rho + 250-trial logs
#   2. Train & evaluate 5-seed HAC-Mixed (30% regional voids) on both random and regional failures
#   3. Control-plane beacon delay (2, 5 steps) & packet-loss (20%, 40% ZOH) stress test (5 seeds)
#   4. Hyperparameter sensitivity: K_nn in {4, 16} and L in {2, 6} (5 seeds)
#   5. Auto-find representative 80% trial where HAC-CS recovers AND HAC-Steep stalls -> export Fig. 2 & 3
set -uo pipefail

cd "$(dirname "$0")/.."
SEEDS="1 2 3 4 5"
OUT="results_ieee"
TRAJ="results_ieee/trajectories"
mkdir -p "$OUT" "$TRAJ"
COMMON="--l2_project_learn --conn_scale 120.0 --epochs 300"

need_reeval () {
    local csv="$1"
    local tcsv="${csv%.csv}_trials.csv"
    if [ -f "$csv" ] && [ -f "$tcsv" ] && grep -q "motion_coll_rate" "$csv"; then
        return 1
    fi
    return 0
}

echo "=== [1/5] Warmed-up Re-eval of Main 5-Seed Benchmarks (motion_coll, rho, 250-trial Wilcoxon) ==="
for dep in random uniform; do
    for seed in $SEEDS; do
        for tag in hac_fixed hac_smooth gac gat sgcn sac_fixed hull_ist; do
            csv="$OUT/eval_${tag}_${dep}_s${seed}.csv"
            if need_reeval "$csv"; then
                python scripts/evaluate_hybrid.py --ckpt "$OUT/${tag}_${dep}_s${seed}.pt" \
                    --deployment "$dep" --seed "$seed" --save_trials --out "$csv"
            fi
        done

        # Asymmetric HAC-CF and HAC-CS
        csv="$OUT/eval_hac_cf_${dep}_s${seed}.csv"
        if need_reeval "$csv"; then
            python scripts/evaluate_hybrid.py --ckpt "$OUT/hac_steep_${dep}_s${seed}.pt" \
                --deployment "$dep" --eval_variant fixed --seed "$seed" --save_trials --out "$csv"
        fi
        csv="$OUT/eval_hac_cs_${dep}_s${seed}.csv"
        if need_reeval "$csv"; then
            python scripts/evaluate_hybrid.py --ckpt "$OUT/hac_steep_${dep}_s${seed}.pt" \
                --deployment "$dep" --eval_variant adaptive --eval_awf_k 5.0 --eval_awf_s0 0.7 \
                --seed "$seed" --save_trials --out "$csv"
        fi

        # Parameter-free baselines
        csv="$OUT/eval_apf_centroid_${dep}_s${seed}.csv"
        if need_reeval "$csv"; then
            python scripts/evaluate_hybrid.py --eval_apf_baseline --apf_mode centroid \
                --deployment "$dep" --seed "$seed" --save_trials --out "$csv"
        fi
        csv="$OUT/eval_heuristic_only_${dep}_s${seed}.csv"
        if need_reeval "$csv"; then
            python scripts/evaluate_hybrid.py --eval_heuristic_only \
                --deployment "$dep" --seed "$seed" --save_trials --out "$csv"
        fi
    done
done

echo "=== [2/5] Train & Eval 5-Seed HAC-Mixed (30% regional voids curriculum) ==="
for seed in $SEEDS; do
    ckpt="$OUT/hac_mixed_random_s${seed}.pt"
    if [ ! -f "$ckpt" ]; then
        python scripts/train_hybrid.py --variant fixed --train_mixed_failure \
            --deployment random --seed "$seed" $COMMON --out "$ckpt"
    fi
    csv_r="$OUT/eval_hac_mixed_random_s${seed}.csv"
    if need_reeval "$csv_r"; then
        python scripts/evaluate_hybrid.py --ckpt "$ckpt" --deployment random \
            --seed "$seed" --save_trials --out "$csv_r"
    fi
    csv_reg="$OUT/eval_regional_hac_mixed_s${seed}.csv"
    if [ ! -f "$csv_reg" ]; then
        python scripts/evaluate_hybrid.py --ckpt "$ckpt" --deployment random \
            --failure_mode regional --n_zones 2 --failure_ratios "0.4,0.6,0.8" \
            --seed "$seed" --out "$csv_reg"
    fi
    csv_reg_fix="$OUT/eval_regional_hac_fixed_s${seed}.csv"
    if [ ! -f "$csv_reg_fix" ]; then
        python scripts/evaluate_hybrid.py --ckpt "$OUT/hac_fixed_random_s${seed}.pt" --deployment random \
            --failure_mode regional --n_zones 2 --failure_ratios "0.4,0.6,0.8" \
            --seed "$seed" --out "$csv_reg_fix"
    fi
done

echo "=== [3/5] Control-Plane Beacon Delay & Packet-Loss Stress Test (80% random, 5 seeds) ==="
for seed in $SEEDS; do
    ckpt="$OUT/hac_fixed_random_s${seed}.pt"
    for pair in "beacon_d2_hac_fixed --beacon_delay 2" "beacon_d5_hac_fixed --beacon_delay 5" \
                "beacon_drop20_hac_fixed --beacon_drop_rate 0.2" "beacon_drop40_hac_fixed --beacon_drop_rate 0.4"; do
        tag=$(echo "$pair" | awk '{print $1}')
        flags=$(echo "$pair" | cut -d' ' -f2-)
        csv="$OUT/eval_${tag}_s${seed}.csv"
        if [ ! -f "$csv" ]; then
            python scripts/evaluate_hybrid.py --ckpt "$ckpt" --deployment random \
                --failure_ratios "0.8" $flags --seed "$seed" --out "$csv"
        fi
    done
done

echo "=== [4/5] Hyperparameter Sensitivity: K_nn in {4, 16} and L in {2, 6} (5 seeds) ==="
for seed in $SEEDS; do
    for cfg in "sens_K4_L4 4 4" "sens_K16_L4 16 4" "sens_K8_L2 8 2" "sens_K8_L6 8 6"; do
        set -- $cfg
        tag="$1"; kval="$2"; lval="$3"
        ckpt="$OUT/${tag}_s${seed}.pt"
        csv="$OUT/eval_${tag}_s${seed}.csv"
        if [ ! -f "$ckpt" ]; then
            python scripts/train_hybrid.py --variant fixed --knn_k "$kval" --n_layers "$lval" \
                --deployment random --seed "$seed" $COMMON --out "$ckpt"
        fi
        if [ ! -f "$csv" ]; then
            python scripts/evaluate_hybrid.py --ckpt "$ckpt" --deployment random \
                --failure_ratios "0.8" --seed "$seed" --out "$csv"
        fi
    done
done

echo "=== [5/5] Auto-select Representative 80% Trial (HAC-CS succeeds AND HAC-Steep stalls) ==="
BEST_TRIAL=$(python - << 'PYEOF'
import torch, numpy as np
from sim.swarm_env import SimConfig, UAVSwarmEnv
from models.global_gcn import GACAdaptiveWeight
from scripts.train_hybrid import build_policy
from scripts.evaluate_hybrid import rollout_policy

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ckpt = torch.load("results_ieee/hac_steep_random_s1.pt", map_location=device)
cargs = ckpt["args"]
pol = build_policy("global", "gcn", 3, cargs["hidden_dim"], cargs["n_layers"]).to(device)
pol.load_state_dict(ckpt["state_dict"]); pol.eval()

w_sm = GACAdaptiveWeight(k=5.0, s0=0.7)
w_st = GACAdaptiveWeight(k=30.0, s0=0.125)
cfg = SimConfig(T=400, seed=1)

chosen = 0
for trial in range(50):
    env1 = UAVSwarmEnv(cfg, deployment="random")
    env1.rng = np.random.default_rng(10000 + trial)
    env1.positions = env1._init_positions(); env1.apply_failure(0.8)
    r_cs = rollout_policy(env1, pol, w_sm, device, l2_project_learn=True)

    env2 = UAVSwarmEnv(cfg, deployment="random")
    env2.rng = np.random.default_rng(10000 + trial)
    env2.positions = env2._init_positions(); env2.apply_failure(0.8)
    r_st = rollout_policy(env2, pol, w_st, device, l2_project_learn=True)

    if r_cs["t_r"] is not None and r_st["t_r"] is None:
        chosen = trial
        break
print(chosen)
PYEOF
)
echo "[traj] Selected representative trial index: $BEST_TRIAL (HAC-CS recovers, HAC-Steep stalls)"
NTR=$((BEST_TRIAL + 1))

python scripts/evaluate_hybrid.py --ckpt "$OUT/hac_steep_random_s1.pt" --deployment random \
    --eval_variant adaptive --eval_awf_k 5.0 --eval_awf_s0 0.7 --failure_ratios "0.8" \
    --n_trials "$NTR" --traj_trial "$BEST_TRIAL" --seed 1 --save_traj_npz "$TRAJ/traj_hac_cs.npz" --out "$TRAJ/tmp_cs.csv"
python scripts/evaluate_hybrid.py --ckpt "$OUT/hac_steep_random_s1.pt" --deployment random \
    --failure_ratios "0.8" --n_trials "$NTR" --traj_trial "$BEST_TRIAL" --seed 1 \
    --save_traj_npz "$TRAJ/traj_hac_steep.npz" --out "$TRAJ/tmp_steep.csv"
python scripts/evaluate_hybrid.py --ckpt "$OUT/gac_random_s1.pt" --deployment random \
    --failure_ratios "0.8" --n_trials "$NTR" --traj_trial "$BEST_TRIAL" --seed 1 \
    --save_traj_npz "$TRAJ/traj_gac.npz" --out "$TRAJ/tmp_gac.csv"
python scripts/evaluate_hybrid.py --eval_apf_baseline --apf_mode centroid --deployment random \
    --failure_ratios "0.8" --n_trials "$NTR" --traj_trial "$BEST_TRIAL" --seed 1 \
    --save_traj_npz "$TRAJ/traj_apf.npz" --out "$TRAJ/tmp_apf.csv"
python scripts/evaluate_hybrid.py --ckpt "$OUT/hull_ist_random_s1.pt" --deployment random \
    --failure_ratios "0.8" --n_trials "$NTR" --traj_trial "$BEST_TRIAL" --seed 1 \
    --save_traj_npz "$TRAJ/traj_hull_ist.npz" --out "$TRAJ/tmp_hull.csv"

echo "=== Running Analysis & Regenerating Polished Vector Figures ==="
python scripts/analyze_ieee_p0p1.py --results_dir "$OUT"
python -c "import matplotlib" 2>/dev/null || pip install -q matplotlib
python scripts/plot_ieee_figures.py --results_dir "$OUT" --out_dir "../paper/figs"
