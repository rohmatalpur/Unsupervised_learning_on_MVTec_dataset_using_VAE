# VAE Anomaly Detection — MVTec Industrial Dataset

Unsupervised anomaly detection using a Variational Autoencoder trained **only on normal (defect-free) images**. No defect labels are ever used. At test time, anything the model cannot reconstruct well is flagged as anomalous.

**Mean AUROC across all 15 categories: 0.7776**  
**Best category: toothbrush — AUROC 0.9806**  
**Training platform: Kaggle (T4 GPU)**

---

## How It Works

```
Input Image
    │
    ▼
┌─────────────┐
│   ENCODER   │  4× strided conv (3 → 32 → 64 → 128 → 256 channels)
│             │  Outputs μ and log σ² → samples z ~ N(μ, σ²)
└─────────────┘
    │  z ∈ ℝ^256  (or 512 for texture categories)
    ▼
┌─────────────┐
│   DECODER   │  4× transposed conv → reconstructed image
└─────────────┘
    │
    ▼
Reconstructed Image
```

**The key insight:** The VAE only ever sees normal images during training, so its latent space only encodes normal patterns. At test time:

- Normal image → reconstructed well → **low MSE → not anomalous**
- Defect image → never seen this pattern → **high MSE → anomalous**

The pixel-wise reconstruction error is the anomaly score. No labels. No supervision.

---

## Loss Function

```
Total Loss = MSE Reconstruction + β × KL Divergence + 0.1 × Perceptual Loss
```

| Term | Role |
|---|---|
| **MSE** | Pixel-level fidelity — trains the VAE to reconstruct accurately |
| **KL divergence** | Regularises the latent space — prevents memorisation, forces generalisability |
| **Perceptual (VGG16)** | Captures structural/texture differences MSE alone misses |
| **β** | Weight on KL term — higher β = smoother latent space, lower β = sharper reconstruction |

---

## Dataset — MVTec Anomaly Detection

15 industrial product categories. Each has:
- `train/good/` — normal images only (used for training)
- `test/good/` — normal test images
- `test/<defect_type>/` — multiple anomaly types (used for evaluation only, never during training)

| Stat | Value |
|---|---|
| Total categories | 15 |
| Training data | Normal images only |
| Test data | Normal + multiple defect types |
| Image size (object categories) | 128 × 128 |
| Image size (texture categories) | 64 × 64 (carpet/grid: 128 × 128) |

---

## Results — All 15 Categories

| Category | AUROC | Accuracy | β | Latent Dim | Img Size | Epochs |
|---|---|---|---|---|---|---|
| toothbrush | **0.9806** | 0.93 | 2.0 | 256 | 128 | 150 |
| bottle | **0.9548** | 0.90 | 2.0 | 256 | 128 | 150 |
| wood | 0.8886 | 0.90 | 4.0 | 512 | 64 | 200 |
| hazelnut | 0.8607 | 0.77 | 2.0 | 256 | 128 | 150 |
| screw | 0.8563 | 0.76 | 2.0 | 256 | 128 | 150 |
| cable | 0.8347 | 0.74 | 2.0 | 256 | 128 | 150 |
| transistor | 0.8171 | 0.77 | 2.0 | 256 | 128 | 150 |
| zipper | 0.7983 | 0.75 | 2.0 | 256 | 128 | 150 |
| leather | 0.7734 | 0.69 | 4.0 | 512 | 64 | 200 |
| pill | 0.7575 | 0.73 | 2.0 | 256 | 128 | 150 |
| grid | 0.7427 | 0.63 | 4.0 | 512 | 64 | 200 |
| tile | 0.6854 | 0.59 | 4.0 | 512 | 64 | 200 |
| capsule | 0.6215 | 0.46 | 2.0 | 256 | 128 | 150 |
| metal_nut | 0.6080 | 0.42 | 2.0 | 256 | 128 | 150 |
| carpet | 0.4843 | 0.62 | 1.5 | 512 | 128 | 200 |
| **MEAN** | **0.7776** | | | | | |

---

## Visual Results

### Bottle — Reconstruction Grid (Input \| Reconstruction \| Error Map)

![Bottle reconstruction grid](results/combined/bottle_reconstruction_grid.png)

Green labels = normal images, red labels = defect images. The error heatmap (bottom row) lights up precisely at defect locations.

### Bottle — Latent Space

![Bottle latent space](results/combined/bottle_latent_space.png)

### Bottle — Generated Samples

![Bottle generated samples](results/combined/bottle_generated_samples.png)

### Bottle — Score Distribution

![Bottle score distribution](results/combined/bottle_score_distribution.png)

Normal and anomalous score distributions are well separated — the threshold (dashed line) cleanly partitions them.

### Bottle — ROC Curve

![Bottle ROC curve](results/combined/bottle_roc_curve.png)

---

## Project Structure

```
unsupervised_learning/
├── unsupervised-learning-on-mvtec-dataset-using-vae.ipynb   ← training notebook
├── vae-evaluation-notebook.ipynb                             ← evaluation notebook
├── result.txt                                                ← benchmark output
└── results/                                                  ← per-category outputs
    ├── bottle/
    │   ├── results/                                          ← plots + classification report
    │   └── logs/bottle_training.csv                         ← per-epoch loss log
    ├── cable/
    └── ... (15 categories total)
```

---

## How to Run

**Prerequisites:** Kaggle account with T4 GPU enabled. MVTec dataset mounted at `/kaggle/input/datasets/ipythonx/mvtec-ad`.

**Step 1 — Training**  
Run `unsupervised-learning-on-mvtec-dataset-using-vae.ipynb` in order, cell by cell.  
- Cell 3 sets global config — edit `CATEGORIES_TO_RUN` to train a subset
- Cell 10 is the main multi-category training loop (~2 hrs per 15 categories on T4)
- Checkpoints are saved per-category and zipped automatically to survive Kaggle's 20GB disk limit

**Step 2 — Evaluation**  
Run `vae-evaluation-notebook.ipynb`.  
- Loads best checkpoint per category
- Computes AUROC, generates ROC curves, reconstruction grids, score distributions
- Saves benchmark CSV

**Resuming across sessions:**  
Set `RESUME_INPUT_DIR` in Cell 3 to the path of a previously saved output dataset. The loader checks for existing checkpoints before training from scratch.

---

## Key Concepts Demonstrated

- **Reparameterisation trick** — moves the random sampling outside the computational graph so gradients flow through μ and σ
- **β-VAE regularisation** — KL weight controls the tradeoff between reconstruction sharpness and latent space regularity
- **Unsupervised anomaly detection** — train on normal, score by reconstruction error; no labels ever used
- **AUROC** — threshold-free metric; right for anomaly detection where the operating threshold is unknown
- **KL collapse** — failure mode where the encoder stops encoding (KL → 0); diagnosed on carpet, fixed by reducing β
- **Score inversion on texture categories** — why MSE-based scoring breaks on fine-texture data (carpet, tile)
