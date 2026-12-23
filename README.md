# alz-composite-ai: Coupled Nonlinear ODE & Physics-Informed Modeling of Longitudinal Alzheimer's Progression (OASIS-2)

[![Python](https://img.shields.io/badge/Python-3.13-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-PINN%20%2F%20CUDA-ee4c2c.svg)](https://pytorch.org/)
[![Tests](https://img.shields.io/badge/pytest-16%2F16%20passed-brightgreen.svg)](#reproducible-pipeline)
[![Dataset](https://img.shields.io/badge/Dataset-OASIS--2-lightgrey.svg)](#citation--references)

This repository upgrades a static, visit-level OASIS-2 Alzheimer's classification study into a **leakage-free, continuous-time dynamical modeling benchmark**. It pairs a mechanistic coupled nonlinear ODE system and from-scratch numerical integrators (Explicit Euler and RK4) with a PyTorch **Composite Physics-Informed Neural Network (PINN)** evaluated strictly on unseen subjects.

📄 **Technical Report:** [`report/alz_composite_ai_report.pdf`](report/alz_composite_ai_report.pdf) *(LaTeX source: [`report/alz_composite_ai_report.tex`](report/alz_composite_ai_report.tex))*

---

## 1. Key Upgrades Over the Static Baseline

Auditing the earlier IEEE visit-level pipeline exposed four methodological issues common in longitudinal clinical ML. Each is eliminated before modeling in `src/alz_composite_ai/data_prep.py`:

| Pipeline Dimension | Prior Static Study | Upgraded `alz-composite-ai` Benchmark |
| :--- | :--- | :--- |
| **Splitting strategy** | Visit-level stratified split | Subject-level 5-fold `StratifiedKFold` (zero patient overlap) |
| **Target leakage control** | `CDR` included as input feature | `CDR`, `Group`, `MRI ID`, `Hand` strictly excluded |
| **Temporal axis** | `MR Delay` dropped | Continuous $t = \text{MR Delay} / 365.25$ yr (Visit 1 anchored at $t = 0$) |
| **Missing `SES` imputation** | Global intra-class median | Training-fold baseline median only (`2.0` across folds) |
| **Missing `MMSE` targets** | Not explicitly masked | Binary mask (`mmse_mask`); zero gradient on `NaN` |
| **Validation target** | Diagnostic class label | Continuous unseen trajectories $V(t)$ (`nWBV`) and $C(t)$ (`MMSE/30`) |

---

## 2. Mechanistic Core & Numerical Solvers

We model normalized whole-brain volume $V(t)$ (`nWBV`) and normalized cognition $C(t)$ (`MMSE/30`) as a one-way coupled bilinear ODE system:

$$
\frac{dV}{dt} = -k_v \max\!\big(V(t) - V_{\min},\; 0\big), \qquad V(0) = V_0
$$

$$
\frac{dC}{dt} = -k_c \max\!\big(V_0 - V(t),\; 0\big)\max\!\big(C(t),\; 0\big), \qquad C(0) = C_0
$$

* **Identifiability:** Because OASIS-2 spans only 2–5 years, $k_v$ and $V_{\min}$ are collinear; nonlinear least squares consistently hits the lower bound, so $V_{\min} = 0.40$ is fixed inside the Composite PINN (below the cohort's lowest observed `nWBV` $\approx 0.64$).
* **From-Scratch Solvers (`src/alz_composite_ai/solvers.py`):** Custom NumPy **Explicit Euler** and **4th-Order Runge–Kutta (RK4)** integrators verified against exact analytical decay and `scipy.integrate.solve_ivp` (including stiff implicit `Radau`/`BDF`).
  * Empirical global convergence orders: **Euler = `0.975`** (theory `1.0`), **RK4 = `4.054`** (theory `4.0`).

![Solver Verification](figures/fig1_solver_verification.png)

---

## 3. Repository Structure

```text
alz-composite-ai/
├── data/
│   ├── raw/
│   │   └── oasis_longitudinal.csv         # Original OASIS-2 CSV (Marcus et al., 2010)
│   └── processed/
│       ├── oasis_longitudinal_clean.csv   # Cleaned longitudinal table (373 visits, 150 subjects)
│       ├── splits.json                    # Deterministic 5-fold subject-level splits
│       └── benchmark_results.json         # Full 5-fold benchmark & significance results
├── figures/
│   ├── fig1_solver_verification.png       # Convergence orders & Dahlquist stability demo
│   ├── fig2_patient_trajectories.png      # Representative unseen patient forecasts
│   ├── fig3_low_data_benchmark.png        # 30% / 60% / 100% low-data sample efficiency
│   ├── fig4_subgroup_and_plausibility.png # Subgroup MAE & lambda_ODE sensitivity
│   └── fig5_learned_rates_and_horizon.png # Horizon error & group-blind learned k_v(x)
├── report/
│   ├── alz_composite_ai_report.tex        # LaTeX source for the technical report
│   └── alz_composite_ai_report.pdf        # Compiled PDF report
├── src/alz_composite_ai/
│   ├── data_prep.py                       # Leakage-free preprocessing & subject-level splits
│   ├── solvers.py                         # From-scratch Euler/RK4 + verification plot
│   ├── ode_models.py                      # Pure ODE baseline (Model 1) via least_squares
│   ├── pinn_model.py                      # PyTorch Black-Box MLP (Model 2) & PINN (Model 3)
│   └── evaluate.py                        # 5-fold sweep, significance tests & Plots 2–5
├── tests/                                 # 16 unit tests (data, solvers, PINN, evaluate)
├── pyproject.toml
└── uv.lock
```

---

## 4. Reproducible Pipeline

This project uses [`uv`](https://docs.astral.sh/uv/) for deterministic Python environment management. Run all commands from the repository root:

```bash
# 1. Clean raw OASIS-2 data & build subject-level 5-fold splits
uv run python -m alz_composite_ai.data_prep

# 2. Run custom Euler/RK4 verification & generate Plot 1
uv run python -m alz_composite_ai.solvers

# 3. Run the unit test suite (16 passed)
uv run pytest -v

# 4. Run the full 5-fold benchmark suite (CUDA if available, else CPU)
uv run python -m alz_composite_ai.evaluate
```

To recompile the technical report locally (from the repository root so `figures/*.png` resolve automatically):

```bash
latexmk -lualatex -outdir=report report/alz_composite_ai_report.tex
latexmk -c -outdir=report report/alz_composite_ai_report.tex   # optional: clean temp files
```

---

## 5. Key Benchmark Results (5-Fold Subject-Grouped CV)

All metrics below are **mean ± std on unseen test subjects** for follow-up visits ($t > 0$):

### Main Comparison & $\lambda_{\mathrm{ODE}}$ Sensitivity Sweep

| Model / Weight | `nWBV` MAE | `MMSE` MAE (0–30) | *Converted* `MMSE` | Regrowth Viol. (%) | Bounds Viol. (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Pure ODE (Model 1)** | **0.0088 ± 0.0006** | **1.51 ± 0.40** | 1.61 ± 0.82 | 0.0% | 0.0% |
| **Black-Box MLP** ($\lambda_{\mathrm{ODE}} = 0.0$) | 0.0135 ± 0.0005 | 1.94 ± 0.40 | 1.89 ± 0.66 | 66.0% ± 14.8% | 2.84% ± 2.29% |
| **Composite PINN** ($\lambda_{\mathrm{ODE}} = 1.0$) | 0.0119 ± 0.0016 | 1.72 ± 0.40 | 1.64 ± 0.81 | **46.7% ± 23.2%** | 0.79% ± 1.01% |
| **Composite PINN** ($\lambda_{\mathrm{ODE}} = 5.0$) | 0.0121 ± 0.0022 | 1.59 ± 0.41 | **1.59 ± 0.89** | 47.3% ± 19.4% | 0.20% ± 0.40% |
| **Composite PINN** ($\lambda_{\mathrm{ODE}} = 10.0$) | 0.0124 ± 0.0024 | 1.57 ± 0.41 | 1.59 ± 0.89 | 49.3% ± 18.5% | **0.00% ± 0.00%** |

### Low-Data Sample Efficiency (`MMSE` MAE, 0–30 scale)

| Training Cohort Size | Pure ODE | Black-Box MLP ($\lambda=0$) | Composite PINN ($\lambda=5$) |
| :--- | :---: | :---: | :---: |
| **30%** (36 subjects) | 1.51 ± 0.41 | 2.40 ± 0.52 | **1.63 ± 0.41** *(−32.1% vs. MLP)* |
| **60%** (72 subjects) | 1.50 ± 0.41 | 1.96 ± 0.39 | **1.57 ± 0.43** |
| **100%** (120 subjects) | 1.51 ± 0.40 | 1.94 ± 0.40 | **1.59 ± 0.41** *(−17.9% vs. MLP)* |

### Paired Significance Tests (Black-Box MLP → Composite PINN, $\lambda_{\mathrm{ODE}} = 5.0$)

| Metric | Mean Diff. | Paired $t$-stat | Paired $t$ $p$ | Wilcoxon $p$ |
| :--- | :---: | :---: | :---: | :---: |
| `nWBV` MAE | −0.0014 | +1.48 | 0.2126 | 0.1875 |
| **`MMSE` MAE (pts)** | **−0.3478** | **+3.34** | **0.0290** | 0.0625 |
| *Converted* `MMSE` MAE (pts) | −0.3046 | +1.05 | 0.3525 | 0.4375 |
| Brain Regrowth Violations (%) | −18.67 | +2.59 | 0.0604 | 0.1250 |

---

## 6. Key Limitations & Trade-Offs

* **Pure ODE vs. PINN under high measurement noise:** With 120 training patients and $\pm 1\text{--}2$ pt `MMSE` test–retest jitter, the 3-parameter strictly monotonic Pure ODE slightly edges out the Composite PINN on raw global MAE.
* **Soft physics penalty:** At $\lambda_{\mathrm{ODE}} = 5.0$, minor upward volume bumps ($\Delta \hat{V} > 10^{-4}$) still occur in `47.3%` of dense test trajectories.
* **Zero initial-slope artifact:** Measuring atrophy from Visit 1 ($\Delta V(t) = V_0 - V(t)$) forces $C'(0) = 0$ even for already-`Demented` subjects with pre-baseline loss.

---

## Citation & References

* **Dataset (OASIS-2):** D. S. Marcus, A. F. Fotenos, J. G. Csernansky, J. C. Morris, and R. L. Buckner, *"Open Access Series of Imaging Studies: Longitudinal MRI Data in Nondemented and Demented Older Adults,"* *Journal of Cognitive Neuroscience*, 22(12), 2677–2684, 2010.
* **Prior Study:** L. Singh and P. Bojja, *"A comparison of multi-tier feature selection techniques for classifying Alzheimer's disease,"* *IEEE Conference Proceedings*, 2025.
* **PINNs:** M. Raissi, P. Perdikaris, and G. E. Karniadakis, *"Physics-informed neural networks,"* *Journal of Computational Physics*, 378, 686–707, 2019.
* **ODE Solvers:** E. Hairer, S. P. Nørsett, and G. Wanner, *Solving Ordinary Differential Equations I: Nonstiff Problems*, 2nd ed., Springer, 1993.