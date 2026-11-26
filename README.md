# HAC: Node-Level Hybrid Force–Graph Control and Smooth Handover Scheduling for Resilient UAV Swarm Connectivity Recovery

Official repository for the IEEE journal manuscript **"Node-Level Hybrid Force–Graph Control and Smooth Handover Scheduling for Resilient UAV Swarm Connectivity Recovery"** (`paper/main_ieee.pdf`).

## Overview

Self-healing communication connectivity (SCC) for unmanned aerial vehicle (UAV) swarms requires rapidly reconnecting fractured air-to-air topologies after severe partial node failures while preserving wide ground coverage. This repository implements **Hybrid Adaptive Convolution (HAC)**, a lightweight dual-plane node-level hybrid controller that fuses a parameter-free 3-zone buffered virtual-force anchor with a compact 4-layer global $K_{\mathrm{nn}}$-NN Graph Convolutional Network (`66,818` parameters) under strict $L_2$-ball velocity projection and a dimensionless, cardinality-invariant soft-minimum connectivity surrogate.

### Key Empirical Findings (5 Locked Seeds x 50 Trials per Configuration, 75 Configs)
1. **Lowest Unconditional Joint Cost ($\tilde{J}_c$) & Zero-Collision Safety:** Under 80% node loss, `HAC-Fixed` achieves the lowest unconditional cost in random deployment ($\tilde{J}_c = 1.073 \pm 0.034$, $47.4 \pm 1.0 / 50$ successes), while `HAC-Smooth` achieves $\tilde{J}_c = 1.047 \pm 0.010$ ($49.4 \pm 0.5 / 50$ successes) with **0.0% collisions** and $69.3\,\mathrm{m}$ minimum spacing under uniform deployment.
2. **External Baseline Separations:**
   - **vs. Rendezvous-APF (Global Centroid):** HAC delivers $+8.7$ to $+9.6\text{ pp}$ higher post-recovery coverage ($p=0.0625$ unanimous 5/5 seed win) and cuts safety-distance violations from $28.8\%\text{--}34.0\%$ down to $0.0\%\text{--}2.4\%$.
   - **vs. Hull-IST (Convex-Hull Multipartite Subnetwork Rigid Translation):** Hull-IST collapses to $19.6\text{--}22.8 / 50$ successes ($\tilde{J}_c = 1.204\text{--}1.243$, $p=0.0625$) at 80% failure despite higher per-step overhead.
   - **vs. Purely Learned GNNs (GAC / 4-Head GAT / Multi-Hop SGCN):** All collapse to $5.4\text{--}10.8 / 50$ successes, $0.34\text{--}0.36$ coverage, and $99.6\%\text{--}100\%$ collision rates at 80% failure.
3. **Decoupled $3 \times 3$ Schedule Falsification & Phase Transition:** Cross-evaluating `Fixed`, `Smooth (5, 0.7)`, and `Steep (30, 0.125)` training and inference schedules proves column-wise collapse strictly under Steep evaluation ($14.8\text{--}15.0 / 50$), falsifying training-time corruption. Constant-$w_T$ sweeps confirm a sharp phase transition between $w_T=0.75$ and $w_T=0.90$.
4. **Scale Transfer, Stress Tests & Onboard CPU Speed:** Without retraining, `HAC-CS` transfers across $N_0 \in [100, 500]$, leads under cascading mid-rollout failures ($\tilde{J}_c = 0.564$) and stochastic channel shadowing ($\sigma_c \in \{10, 20\}\,\mathrm{m}$), and runs at $3.63\text{--}12.57\,\mathrm{ms/step}$ on CPU ($4.49\,\mathrm{ms/step}$ at $N_0=200$, $1.46\times$ faster than `Hull-IST`).

## Repository Structure

```text
├── paper/
│   ├── main_ieee.tex             # IEEEtran double-column journal manuscript
│   ├── main_ieee.pdf             # Compiled IEEE journal manuscript
│   ├── references.bib            # IEEE-formatted BibTeX database
│   └── figs/                     # Publication vector PDF figures (Fig. 2-5)
└── code/
    ├── environment.yml           # Conda environment specification
    ├── models/
    │   ├── global_gcn.py         # Global k-NN GCN & subnetwork policies
    │   ├── heuristic_force.py    # 3-zone buffered virtual-force branch
    │   ├── baselines.py          # Rendezvous-APF, GAT, SGCN, Hull-IST
    │   └── losses.py             # Dimensionless cardinality-invariant surrogate losses
    ├── sim/
    │   ├── graph_utils.py        # Component detection & MC point sampling
    │   └── swarm_env.py          # Random/regional/sequential failures, shadowing, L2 kinematics
    ├── scripts/
    │   ├── train_hybrid.py       # Differentiable rollout training
    │   ├── evaluate_hybrid.py    # Closed-loop eval, ms/step timing, J_c & trajectory export
    │   ├── run_ieee_full_suite.sh# End-to-end 5-seed IEEE benchmark & stress suite
    │   ├── aggregate_ieee.py     # Multi-seed aggregation & exact paired permutation tests
    │   └── plot_ieee_figures.py  # Vector PDF figure generator
    └── results_ieee/             # Aggregated 5-seed CSV logs (summary_ieee_all.csv)
```

## Quick Reproduction

```bash
conda env create -f code/environment.yml
conda activate hac-uav-recovery

# 1. Run full 5-seed IEEE suite
bash code/scripts/run_ieee_full_suite.sh

# 2. Aggregate statistics and regenerate vector figures
python code/scripts/aggregate_ieee.py --results_dir code/results_ieee
python code/scripts/plot_ieee_figures.py --results_dir code/results_ieee --out_dir paper/figs

# 3. Compile IEEEtran double-column PDF
cd paper
pdflatex main_ieee.tex && bibtex main_ieee && pdflatex main_ieee.tex && pdflatex main_ieee.tex
```
