# OptimalCrossTowerAGNN

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24654103.svg)](https://doi.org/10.5281/zenodo.24654103)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)

Official pure-NumPy implementation and experimental benchmark suite for **OptimalCrossTowerAGNN** — a constructive multi-tower adaptive growing neural network that synthesizes sparse, hierarchical topologies directly from residual error geometry.

- **GitHub Repository:** `Research-Allen/AGNN`
- **Zenodo Permanent Archive:** [https://doi.org/10.5281/zenodo.24654103](https://doi.org/10.5281/zenodo.24654103)

---

## Overview

**OptimalCrossTowerAGNN** eliminates the quadratic parameter scaling $\mathcal{O}(H^2)$ of classical cascade architectures (such as Cascade-Correlation) and avoids the accuracy collapse of aggressive post-hoc magnitude pruning on dense networks. It builds sub-kilobyte models ($175\,\text{B}$ to $1,124\,\text{B}$ in `float64`) through four core mechanisms:

1. **Informative Subspace Filtering:** Combines pairwise $1$-nearest-neighbor ($1$-NN) separability with multi-class Fisher discriminant ratios to discard uninformative or pure-noise dimensions prior to graph initialization.
2. **Kernel-Weighted Regional Residual Energy:** Partitions high-residual samples ($r_i = 1 - p(y_i \mid x_i) \ge \tau_{85}$) via locality-sensitive hyperplane hashing and smooths residuals with Gaussian spatial kernels to distinguish coherent misclassified manifolds from isolated label noise—instantiating either localized radial domes (`local_dome`, `NEW_SEED`) or hierarchical rectified projections (`deep_axis`, `DEEPEN`).
3. **Hybrid Discrete Golden-Section Cardinality Optimization:** Ranks candidate inputs by variance-weighted residual correlation and minimizes a sparsity-penalized prototype objective via exact search ($M \le 20$) or discrete golden-section search ($M > 20$).
4. **First-Order Cross-Tower Bridges & Dual-Stage Pruning:** Synthesizes gradient-aligned inter-tower connections when multiple towers exist ($S \ge 2$) and applies weak-link pruning alongside joint Accuracy/Macro-F1 readout pruning ($\Delta \text{CE} \le 0.002$).

---

## Repository Structure

```text
Research-Allen/AGNN/
├── AGNN/          # Core OptimalCrossTowerAGNN class and reference baselines (CasCor, MLP-32, MagPrune)
├── Datasets/      # Benchmark CSV/NPZ datasets (Two Spirals 32D, Iris, Breast Cancer, Wine, UCI Digits)
├── Examples/      # Quick-start training and inference examples
├── Experiments/   # Sensitivity, ablation, optimizer comparison, and compression-accuracy scripts
├── Paper/         # LaTeX and Word manuscript drafts, booktabs tables, and bibliography
├── Results/       # Summary logs and benchmark metrics across 15 stratified splits
├── LICENSE        # MIT License
└── README.md      # Repository documentation
```

---

## Installation & Dependencies

The core algorithm is implemented in pure **NumPy** with **SciPy** and **scikit-learn** used for dataset loading, standardization, stratified splitting, and Wilcoxon signed-rank testing:

```bash
git clone https://github.com/Research-Allen/AGNN.git
cd AGNN
pip install numpy scipy scikit-learn pandas
```

---

## Quick Start

```python
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score

from AGNN.AGNN import OptimalCrossTowerAGNN

# 1. Load and standardize data
X, y = load_wine(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

scaler = StandardScaler()
X_tr = scaler.fit_transform(X_tr)
X_te = scaler.transform(X_te)

# 2. Train OptimalCrossTowerAGNN
model = OptimalCrossTowerAGNN(
    output_dim=3,
    max_axes=13,
    max_units=45,
    learning_rate=0.04,
    sparsity_penalty=0.025,
    max_bridges_per_unit=4,
    seed=42,
)
model.fit(X_tr, y_tr)

# 3. Evaluate predictive performance and structural footprint
preds = model.predict(X_te)
stats = model.get_topology_stats()

print(f"Test Accuracy : {accuracy_score(y_te, preds):.4f}")
print(f"Macro-F1      : {f1_score(y_te, preds, average='macro'):.4f}")
print(f"Active Links  : {stats['active_links']} ({stats['model_bytes']} Bytes)")
```

---

## Reproducing Paper Benchmarks & Ablations

All experiments use a 15-split stratified Monte Carlo cross-validation protocol (`80%` train / `20%` test, seeds `0..14`):

1. **Main 5-Dataset Benchmark (`AGNN/AGNN.py`):** Evaluates `OptimalCrossTowerAGNN`, `Cascade-Correlation`, `Baseline MLP-32`, and `MagnitudePruningMLP (Iso-Links)` across *Two Spirals (32D)*, *Iris (4D)*, *Breast Cancer Wisconsin (30D)*, *Wine Recognition (13D)*, and *UCI Handwritten Digits (64D)*.
2. **Subspace Sensitivity (`Experiments/Sensitivity-to-max_axes.py`):** Sweeps `max_axes` $\in \{8, 16, 24, 32, 40, 48, 56, 64\}$ on UCI Digits.
3. **Cross-Tower Bridge Ablation (`Experiments/Cross-Tower-Bridge-Ablation.py`):** Compares multi-tower bridge synthesis against isolated class towers.
4. **Growth Policy Ablation (`Experiments/Growth-Policy-Ablation-OptimalCrossTowerAGNN.py`):** Benchmarks *Regional Residual Energy* against *Classic Local Growth* and *Random Candidate Growth*.
5. **Residual Formulation Study (`Experiments/Residual-Function-Study.py`):** Compares bounded *Probability Gap* ($1 - p$) against *Classification Margin* and *Normalized Cross-Entropy*.
6. **Cardinality Optimizer Comparison (`Experiments/Search-Strategy-Ablation.py` & `GoldeVSsipelMethodVSoptim.py`):** Compares *Hybrid Golden Search* against *Nelder–Mead Simplex*, *LP Simplex*, *Orthogonal Matching Pursuit (OMP)*, and *Exhaustive Search*.
7. **Compression–Accuracy Tradeoff:** Evaluates Pareto efficiency across unit budgets `max_units` $\in \{0, 5, 10, 15, 20, 30, 45\}$.

---

## Code Availability & Citation

The source code for the Adaptive Growing Neural Network (AGNN) used in this study is publicly available through the GitHub repository **Research-Allen/AGNN** and has been permanently archived on Zenodo at [https://doi.org/10.5281/zenodo.24654103](https://doi.org/10.5281/zenodo.24654103).

If you use this software or experimental framework in your research, please cite:

```bibtex
@software{nurmagambetov2026agnn,
  author    = {Nurmagambetov, Dias},
  title     = {{OptimalCrossTowerAGNN: Constructive Multi-Tower Neural Networks via Regional Residual Energy and Discrete Golden-Section Cardinality Optimization}},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24654103},
  url       = {https://doi.org/10.5281/zenodo.24654103}
}
```

---

## License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.