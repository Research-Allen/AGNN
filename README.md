# OptimalCrossTowerAGNN

Pure NumPy implementation of **OptimalCrossTowerAGNN**, a constructive adaptive growing neural network that combines informative subspace filtering, Regional Residual Energy–guided growth, hybrid cardinality optimization, cross-tower bridge synthesis, and compression-aware pruning.

---

## Repository Structure

```text
OptimalCrossTowerAGNN/
│
├── AGNN/                # Core OptimalCrossTowerAGNN implementation
├── Datasets/            # Benchmark datasets and dataset loaders
├── Examples/            # Minimal reproducible examples
├── Experiments/         # Ablation, sensitivity, and benchmark studies
├── Results/             # Experimental outputs, figures, and tables
├── README.md
├── requirements.txt
└── LICENSE
```

---

## Key Contributions

### 1. Informative Subspace Filtering

A preprocessing stage that combines:

- Pairwise 1-nearest-neighbor separability
- Multi-class Fisher discriminant ratios

to identify and retain discriminative dimensions while suppressing noisy or redundant features before network growth.

### 2. Regional Residual Energy

A locality-aware growth criterion based on:

- Probability-gap residuals
- Locality-sensitive hyperplane hashing
- Gaussian spatial weighting

which identifies coherent error regions rather than isolated misclassified samples, enabling more stable neuron recruitment and faster convergence.

### 3. Hybrid Cardinality Optimization

Input subsets for newly recruited units are selected using:

- Exhaustive evaluation for small candidate pools (M ≤ 20)
- Discrete golden-section search for larger candidate pools (M > 20)

providing an efficient balance between computational cost and predictive performance.

### 4. Cross-Tower Bridge Synthesis

When multiple towers emerge, gradient-aligned bridge connections are synthesized to improve information exchange between independently grown structures.

### 5. Compression-Aware Pruning

Weak connections are removed using joint constraints on:

- Accuracy
- Macro-F1 score
- Cross-entropy loss

to reduce model complexity while preserving predictive performance.

---

## Benchmark Datasets

Experiments were conducted on:

- Iris
- Wine
- Breast Cancer Wisconsin
- UCI Digits
- Two Spirals (32-dimensional synthetic benchmark)

---

## Reproducing the Results

### Main Benchmark

Run the full benchmark suite:

```bash
python AGNN/AGNN.py
```

### Sensitivity Analysis

```bash
python Experiments/Sensitivity-to-max_axes.py
```

### Cross-Tower Bridge Ablation

```bash
python Experiments/Cross-Tower-Bridge-Ablation.py
```

### Growth Policy Ablation

```bash
python Experiments/Growth-Policy-Ablation.py
```

### Residual Function Study

```bash
python Experiments/Residual-Function-Study.py
```

### Cardinality Optimization Study

```bash
python Experiments/GoldenVSsimpleMethodVSoptim.py
```

### Compression–Accuracy Tradeoff

```bash
python Experiments/Compression-Accuracy-Tradeoff.py
```

---

## Requirements

- Python 3.10+
- NumPy
- SciPy
- scikit-learn
- pandas
- matplotlib

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Citation

If you use this code or experimental framework in academic work, please cite:

Dias Nurmagambetov,
Department of Mathematics,
Prairie View A&M University.

```bibtex
@software{optimalcrosstoweragnn,
  author = {Dias Nurmagambetov},
  title = {OptimalCrossTowerAGNN},
  year = {2026},
  institution = {Prairie View A&M University}
}
```

---

## License

Released under the MIT License.
