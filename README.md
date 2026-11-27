# HAC: Node-Level Hybrid Force–Graph Control and Persistent Heuristic Damping for Resilient UAV Swarm Connectivity Recovery

Official repository for the IEEE journal manuscript **"Node-Level Hybrid Force–Graph Control and Persistent Heuristic Damping for Resilient UAV Swarm Connectivity Recovery"** (`paper/main_ieee.pdf`).

## Key Verified Results (5 Locked Seeds x 50 Matched Trials = 250 Trials/Cell)

1. **Lowest Strict Unconditional Cost ($\tilde{J}_c^{\mathrm{strict}}$) & Zero Motion-Induced Collisions:**
   - **Random 80% Failure:** `HAC-Fixed` achieves $\tilde{J}_c^{\mathrm{strict}} = 1.077 \pm 0.034$ ($47.4 \pm 1.0/50$, **0.0% motion collisions**, paired Wilcoxon $p \le 1.08\times 10^{-6}$ vs. every external baseline); `HAC-CS` reaches $0.628 \pm 0.002$ coverage ($+9.6\text{ pp}$ over Rendezvous-APF, $p < 10^{-35}$).
   - **Uniform 80% Failure:** `HAC-Smooth` achieves $\tilde{J}_c^{\mathrm{strict}} = 1.048 \pm 0.010$ ($49.4 \pm 0.5/50$, **0.0% motion collisions**, $88.8\,\mathrm{m}$ terminal spacing, $p \le 1.86\times 10^{-14}$ vs. every baseline).
2. **External Baselines:**
   - `Rendezvous-APF`: coverage drops $8.7\text{--}9.6\text{ pp}$ ($0.520\text{--}0.532$) with $28.8\%\text{--}30.8\%$ motion collisions.
   - `Hull-IST` (R2C-style convex-hull multipartite rigid translation): recovery collapses to $19.6\text{--}22.8/50$ ($\tilde{J}_c^{\mathrm{strict}} = 1.235\text{--}1.288$).
   - `GAC / GAT / SGCN` (purely learned): collapse to $5.6\text{--}11.0/50$, $99.6\%\text{--}100\%$ motion collisions, $\tilde{J}_c^{\mathrm{strict}} > 1.72$.
3. **Dual-Plane Beacon Fault Tolerance & Generalization:**
   - Invariant under **5-step beacon delay** ($\tilde{J}_c^{\mathrm{strict}} = 1.078$, `47.4/50`) and **40% packet drop** ($\tilde{J}_c^{\mathrm{strict}} = 1.077$, `47.8/50`).
   - Zero-shot transfer up to $N_0=500$, $3.63\text{--}12.57\,\mathrm{ms/step}$ onboard CPU latency, and `HAC-Mixed` closes regional-void OOD gaps (`43.6/50` at 40% voids, `0.839` coverage).

## Quick Reproduction

```bash
conda env create -f code/environment.yml
conda activate hac-uav-recovery

# Run complete 5-seed IEEE benchmarks + P0/P1 revision stress tests
bash code/scripts/run_ieee_full_suite.sh
bash code/scripts/run_ieee_p0p1_revision.sh

# Aggregate 250-trial Wilcoxon stats and regenerate figures
python code/scripts/analyze_ieee_p0p1.py --results_dir code/results_ieee
python code/scripts/plot_ieee_figures.py --results_dir code/results_ieee --out_dir paper/figs

# Compile IEEEtran PDF
cd paper
pdflatex main_ieee.tex && bibtex main_ieee && pdflatex main_ieee.tex && pdflatex main_ieee.tex
```
