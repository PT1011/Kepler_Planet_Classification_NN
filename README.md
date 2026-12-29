# NASA Kepler Exoplanet Classification

Binary classification of NASA Kepler Objects of Interest (KOIs) to distinguish **Confirmed Exoplanets (`1`)** from **False Positives (`0`)**. This project benchmarks classical tabular models (Logistic Regression and Random Forest) against a custom PyTorch Multi-Layer Perceptron (MLP) through iterative architecture and regularization tuning.

---

## Dataset & Preprocessing

* **Source:** NASA Kepler cumulative KOI dataset (`9,564` rows, `49` columns).
* **Data Cleaning & Leakage Prevention:** Dropped identifiers, target-leaking flags (`koi_score`, `koi_fpflag_*`, `koi_pdisposition`), and uncertainty columns (`*_err1`, `*_err2`), leaving `16` numerical astrophysics features.
* **Target Filtering:** Removed ambiguous `CANDIDATE` rows, keeping **`7,587` labeled stars**:
  * `0` (False Positive): `4,839` rows
  * `1` (Confirmed Exoplanet): `2,748` rows
* **Split & Scaling:** Stratified `80/20` train/test split (`1,518` unseen test rows: `968` False Positives, `550` Confirmed). Missing values were handled with `SimpleImputer(strategy='median')`, and features were standardized with `StandardScaler()` for Logistic Regression and PyTorch.

---

## Final Model Comparison

All models were evaluated on the exact same `1,518` unseen test samples.

| Metric | Logistic Regression | PyTorch MLP (`16→64→32→2`) | Random Forest |
| :--- | :---: | :---: | :---: |
| **Accuracy** | 0.84 | 0.91 | **0.93** |
| **Confirmed (`1`) Precision** | 0.77 | 0.86 | **0.91** |
| **Confirmed (`1`) Recall** | 0.81 | **0.91** | 0.89 |
| **Confirmed (`1`) F1-Score** | 0.79 | 0.88 | **0.90** |
| **False Positive (`0`) Precision** | 0.89 | **0.94** | **0.94** |
| **False Positive (`0`) Recall** | 0.86 | 0.92 | **0.95** |
| **False Positive (`0`) F1-Score** | 0.87 | 0.93 | **0.94** |

### Key Takeaways
* **Best Overall F1 & Accuracy:** Random Forest (`0.90` F1, `93%` accuracy) leads slightly, which is typical for medium-sized structured tabular datasets.
* **Best Confirmed Exoplanet Recall:** The tuned PyTorch MLP achieved **`0.91` recall** (vs. Random Forest's `0.89`), meaning it missed fewer real exoplanets on the test set.
* **Strong Generalization:** Final MLP **Train Loss (`0.2025`)** and **Test Loss (`0.2071`)** converged with a gap of just `0.0046`.

---

## PyTorch MLP Tuning Progression

Iterative experiments conducted to close the gap with the Random Forest baseline:

| Iteration | Architecture & Regularization | Epochs | Train Loss | Test Loss | Accuracy | Confirmed (`1`) F1 | Notes |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| 1 | `16→8→8→2` (ReLU) | 500 | 0.2404 | 0.2606 | 0.90 | 0.86 | Baseline MLP; slight underfitting bottleneck |
| 2 | `16→64→32→2` (ReLU) | 500 | 0.2024 | 0.2480 | 0.90 | 0.86 | Lower loss, wider train/test gap (`0.0456`) |
| 3 | `16→64→32→2` (BN + Dropout `0.2`) | 500 | 0.2584 | 0.3162 | 0.86 | 0.82 | Missing `model.eval()` left Dropout active at test time |
| 4 | `16→64→32→2` (BN + Dropout `0.2` + WD `1e-4`) | 500 | 0.2571 | 0.2486 | 0.89 | 0.86 | Added `model.eval()`; gap closed, model still undertrained |
| **5** | **`16→64→32→2` (BN + Dropout `0.2` + WD `1e-4`)** | **1000** | **0.2025** | **0.2071** | **0.91** | **0.88** | **Best NN run; `0.91` recall and near-zero overfitting** |

---

## Final Neural Network Architecture

* **Input Layer:** `16` scaled orbital and stellar features
* **Hidden Layer 1:** `Linear(16, 64)` → `BatchNorm1d(64)` → `ReLU` → `Dropout(0.2)`
* **Hidden Layer 2:** `Linear(64, 32)` → `BatchNorm1d(32)` → `ReLU` → `Dropout(0.2)`
* **Output Layer:** `Linear(32, 2)` (raw logits)
* **Loss & Optimizer:** `CrossEntropyLoss()` with `Adam(lr=0.001, weight_decay=1e-4)`

---

## Tech Stack

* **Data & Preprocessing:** `pandas`, `numpy`, `scikit-learn`
* **Deep Learning:** `PyTorch` (`torch.nn`, `torch.optim`)
* **Visualization:** `matplotlib`

## Future Improvements

* Tune the PyTorch probability decision threshold (e.g., adjusting from `0.50`) to balance precision and recall toward `0.90` F1.
* Benchmark gradient-boosted trees (`XGBoost`, `LightGBM`) against Random Forest.
* Add confusion matrix visualizations and feature importance plots.
