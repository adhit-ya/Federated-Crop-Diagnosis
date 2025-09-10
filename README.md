# Federated Incentive Learning on MNIST & EMNIST (Keras/TensorFlow)

This repo contains three Jupyter notebooks that demonstrate a **simulated federated learning** setup with a simple **dense neural network** trained on **MNIST** and **EMNIST (letters)**, plus a companion notebook for **generating analysis plots** of contribution/reward dynamics.

> **Core idea:** multiple clients contribute different amounts of data in each round. Local models are trained per round and then **aggregated via weighted model ensembling**. A **reward function** combines (i) each client's *relative data contribution* and (ii) a performance/efficiency signal to incentivize good contributors. The graphs notebook visualizes how rewards track contributions and compares the proposed scheme against baselines.

---

## 📦 Contents

- `BITS_Internship_Code_MNIST.ipynb` — MNIST pipeline (10 classes)
- `BITS_Internship_Code_EMNIST.ipynb` — EMNIST **letters** split (27 classes)
- `Adhitya_BITS_Internship_Graphs.ipynb` — plotting utilities for contribution vs. reward and baseline comparisons

---

## 🔧 Environment & Dependencies

- Python 3.8+
- TensorFlow 2.x / Keras
- NumPy, Matplotlib, (optional) Pandas
- **EMNIST** Python package (for the letters split): `pip install emnist`

Quick start:

```bash
python -m venv .venv
source .venv/bin/activate  # on Windows: .venv\Scripts\activate
pip install tensorflow numpy matplotlib pandas emnist
```

> On some systems you may prefer `tensorflow-cpu`. GPU users can install the appropriate `tensorflow` build and CUDA/CuDNN as needed.

---

## 🧠 Model & Training Setup (both MNIST/EMNIST notebooks)

- **Model:** 2-layer MLP (dense-only) implemented in Keras:
  - Input: flattened image (784 for MNIST; 28×28 for EMNIST letters as well)
  - Dense(ReLU, units = `num_pixels`)
  - Dense(Softmax, units = `num_classes` = 10 for MNIST, 27 for EMNIST letters)
  - Loss: `categorical_crossentropy`, Optimizer: `adam`, Metrics: `accuracy`
- **Preprocessing:**
  - Images are reshaped to `[N, 28*28]` and scaled to `[0, 1]`
  - Labels are one-hot encoded via `tensorflow.keras.utils.to_categorical`
- **Federated Simulation:**
  - `num_clients` clients over `num_iterations` rounds
  - In each round, a random partition of the training set simulates per-client data contributions
  - Each local client trains a copy of the baseline model for `num_epochs` using `batch_size = bs`
  - After local training, the **global model** is updated via **weighted model ensembling**

### 🔗 Weighted Model Ensembling

A helper function combines a list of trained local members by **averaging corresponding layer weights** with a list of weights (one per model):

```python
def model_weight_ensemble(members, weights):
    n_layers = len(members[0].get_weights())
    avg_model_weights = []
    for layer in range(n_layers):
        layer_weights = np.array([m.get_weights()[layer] for m in members])
        avg_layer_weights = np.average(layer_weights, axis=0, weights=weights)
        avg_model_weights.append(avg_layer_weights)
    model = clone_model(members[0])
    model.set_weights(avg_model_weights)
    return model
```

> In round 0 the notebooks pick the **best single model** (by validation accuracy) as the initial global; in subsequent rounds they ensemble local models using weightages derived from the **reward** logic described below.

---

## 🎯 Reward Function (Incentivization)

The notebooks implement a simple linear reward of the form:

\[
\text{Reward} = \lambda_1 \alpha_1 + \lambda_2 \alpha_2 + \lambda_3
\]

- **\(\alpha_1\)** — normalized *data contribution share* for a client in the round (client’s data / total round data).
- **\(\alpha_2\)** — a performance/efficiency signal (e.g., proportional to validation accuracy or data per unit system resource).  
- **\(\lambda_1, \lambda_2, \lambda_3\)** — user-set weights (e.g., \(1,2,4\) in the default cells).

Rewards can then be used as **ensemble weights** and/or for **post‑hoc analysis** of client behavior across rounds.

> The notebooks also keep per-client counters for *positive* vs *negative* contributions (e.g., whether a client’s update improved the round’s global accuracy), which can be used for ablation/analysis.

---

## 📓 Notebook‑Specific Notes

### 1) `BITS_Internship_Code_MNIST.ipynb`
- Loads MNIST via `tensorflow.keras.datasets.mnist`
- Builds the MLP classifier and simulates federated rounds
- Tracks global validation accuracies (`global_models_accs`) and a baseline centralized run for comparison (`ml_acc`)
- Adjustable knobs: `num_clients`, `num_iterations`, `num_epochs`, `bs`

### 2) `BITS_Internship_Code_EMNIST.ipynb`
- Uses **EMNIST letters split** via `from emnist import extract_training_samples, extract_test_samples`
- Same MLP classifier but with **27-way** softmax output
- Identical federated simulation and reward/aggregation logic

> **Note**: EMNIST letters are lowercase letter classes merged into 26 + 1 (often due to a mapping/labeling detail). Make sure the `emnist` package downloads the dataset on first run.

### 3) `Adhitya_BITS_Internship_Graphs.ipynb`
- Stand‑alone plotting utilities using Matplotlib (and optional Pandas)
- Produces figures such as:
  - **Bar plot**: client **normalized data share (\(\alpha_1\))** vs **normalized reward (\(\iota\))** across rounds
  - **Line plot**: “**bad participant**” comparisons under different sharing rules (e.g., **Uniform sharing**, **0/1 method**, **Proposed**)
- Saves figures to **EPS** (and can be toggled to PDF) for paper‑quality graphics

---

## ▶️ How to Run

1. **Launch Jupyter** (or Colab) and open a notebook.
2. **Run all cells** in order. The dataset will be downloaded on first use.
3. Use the notebook variables to tune:
   - `num_clients`, `num_iterations`, `num_epochs`, `bs`
   - reward weights `lambda1, lambda2, lambda3`
4. Inspect outputs:
   - Global accuracy per round: `global_models_accs`
   - Baseline centralized accuracy: `ml_acc` (where present)
   - Per‑client data/reward dictionaries in `iteration_data`

> On Colab, the graphs notebook uses `google.colab.files` to download the saved plots automatically.

---

📈 Expected Outputs

- Training curves / Accuracies:
  - Federated global accuracy per round (after aggregation)
  - Centralized baseline accuracy for reference
- Visualizations (Graphs notebook):
  - Reward vs. contribution alignment
  - Sensitivity to “bad”/low‑quality participants under different rules

> Exact metrics will vary depending on the random partitioning of data and hyperparameters.

---

## 🗂️ Suggested Repo Structure

```

├── BITS_Internship_Code_MNIST.ipynb
├── BITS_Internship_Code_EMNIST.ipynb
└── Adhitya_BITS_Internship_Graphs.ipynb
├── README.md
└── LICENSE
```

---

## 🔬 Research Notes & Extensions

- Replace the dense‑only MLP with **CNN** layers for better image accuracy.
- Swap simple linear rewards for **non‑linear** or **game‑theoretic** mechanisms.
- Compare **model‑weight ensembling** with **FedAvg**/**FedProx**.
- Add **client sampling**, **non‑IID** splits, and **straggler** simulation.
- Track **per‑round validation set** composition and **fairness** metrics.

---

## 📚 References

- Cohen, G., Afshar, S., Tapson, J., & van Schaik, A. (2017). **EMNIST: Extending MNIST to handwritten letters**. *IJCNN 2017*.
- LeCun, Y., Bottou, L., Bengio, Y., & Haffner, P. (1998). **Gradient-based learning applied to document recognition**. *Proc. IEEE* (MNIST).

---

## 📝 License

Add an OSI‑approved license (e.g., MIT) that matches your distribution needs.

---

## 🙌 Acknowledgments

Developed as part of a BITS internship project exploring **incentive‑aligned federated learning** on digit/letter datasets.
