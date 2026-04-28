# VAE Anomaly Detection — Full Technical Report
## MVTec Industrial Anomaly Detection Dataset

---

## 1. Introduction

This project implements unsupervised anomaly detection using a Variational Autoencoder (VAE) trained entirely on defect-free images. The core premise is that a model which only ever sees normal data during training will fail to reconstruct anomalous patterns at test time — and that reconstruction failure, measured as pixel-wise MSE, is a reliable anomaly signal.

No defect labels are used at any stage. The model is evaluated post-hoc using ground-truth labels solely to compute AUROC; those labels play no role in training or inference.

The project covers all 15 categories of the MVTec Anomaly Detection dataset, training a separate VAE per category with per-category hyperparameter configurations.

**Final result:** Mean AUROC of 0.7776 across all 15 categories, consistent with published simple-VAE baselines on MVTec.

---

## 2. Architecture

### 2.1 Encoder

The encoder compresses a 128×128 (or 64×64) RGB image into a compact latent representation through four strided convolutional blocks.

```
Input: (B, 3, 128, 128)
  → ConvBlock(3  → 32,  stride=2)   → (B, 32,  64, 64)
  → ConvBlock(32 → 64,  stride=2)   → (B, 64,  32, 32)
  → ConvBlock(64 → 128, stride=2)   → (B, 128, 16, 16)
  → ConvBlock(128→ 256, stride=2)   → (B, 256,  8,  8)
  → Flatten                         → (B, 16384)
  → FC → μ  ∈ ℝ^latent_dim
  → FC → log σ² ∈ ℝ^latent_dim
```

Each `ConvBlock` is: Conv2d (4×4 kernel, stride 2, padding 1) → BatchNorm → LeakyReLU(0.2).

### 2.2 Reparameterisation Trick

The VAE samples a latent vector `z` from the distribution output by the encoder:

```
z = μ + ε · σ,   ε ~ N(0, 1)
```

Moving the randomness into `ε` (which has no parameters) keeps the computational graph differentiable through μ and σ. During evaluation, noise is suppressed and z = μ directly, giving a deterministic reconstruction.

### 2.3 Decoder

The decoder mirrors the encoder using transposed convolutions:

```
z ∈ ℝ^latent_dim
  → FC → reshape → (B, 256, 8, 8)
  → ConvTransposeBlock(256 → 128)  → (B, 128, 16, 16)
  → ConvTransposeBlock(128 →  64)  → (B,  64, 32, 32)
  → ConvTransposeBlock( 64 →  32)  → (B,  32, 64, 64)
  → ConvTransposeBlock( 32 →   3, last=True) → (B, 3, 128, 128)
```

The final layer uses Tanh activation so output range matches the normalised input (−1 to 1).

### 2.4 Parameter Count

For the default configuration (latent_dim=256, img_size=128): approximately **7.5M parameters**, all trained from scratch — no pretrained weights in the VAE itself.

---

## 3. Loss Function

```
Total Loss = MSE Reconstruction + β × KL Divergence + perc_weight × Perceptual Loss
```

### 3.1 Reconstruction Loss (MSE)

```
L_recon = (1/B) × Σ ||x - x̂||²
```

Pixel-level fidelity. This term is also used directly as the anomaly score at inference time.

### 3.2 KL Divergence

```
L_KL = −0.5 × (1/B) × Σ (1 + log σ² − μ² − σ²)
```

Regularises the latent space by pulling the posterior q(z|x) toward the prior N(0,1). This prevents the encoder from memorising training images through an arbitrarily complex latent code. Without this term, the model degenerates into a standard autoencoder that can memorise everything, including anomalies encountered at test time.

### 3.3 Perceptual Loss

A frozen VGG16 network (first 16 layers, up to relu3_1) is used to compare feature representations of the input and reconstruction:

```
L_perc = MSE(VGG(x), VGG(x̂))
```

This captures structural and textural differences that pixel MSE alone misses — such as shifts in fine texture patterns that look similar numerically but differ perceptually. The VGG is not trained; only the VAE weights are updated.

### 3.4 β Parameter

β controls how hard the KL term compresses the latent space:
- **β = 1.0** — standard VAE; moderate regularisation
- **β = 2.0** — used for most object categories; smoother latent space, better anomaly separation
- **β = 4.0** — used for texture categories (grid, leather, tile, wood); strong regularisation to prevent texture memorisation
- **β = 1.5** — used for carpet after KL collapse was diagnosed at β=4.0

---

## 4. Training Strategy

### 4.1 Per-Category Configuration

Two category groups were identified with different needs:

**Object categories** (bottle, cable, capsule, hazelnut, metal_nut, pill, screw, toothbrush, transistor, zipper):
- `img_size = 128`, `latent_dim = 256`, `β = 2.0`, `epochs = 150`
- Augmentation: RandomHorizontalFlip + ColorJitter (brightness/contrast ±0.05)

**Texture categories** (grid, leather, tile, wood):
- `img_size = 64`, `latent_dim = 512`, `β = 4.0`, `epochs = 200`
- Augmentation: RandomHorizontalFlip + RandomVerticalFlip (no ColorJitter — colour is part of normal texture)
- Larger latent_dim compensates for the stronger KL compression
- Vertical flip added because textures have no canonical orientation

**Carpet** (special case):
- `img_size = 128`, `latent_dim = 512`, `β = 1.5`, `epochs = 200`
- Required a separate configuration after two failed runs — documented in Section 6

The reasoning for different augmentation on texture categories: ColorJitter on leather or tile would create artificial colour variations that look like colour-based defects. The VAE would then see "normal" examples with stain-like colours during training, making it unable to flag actual colour defects at test time.

### 4.2 Optimiser and Scheduler

- **Optimiser:** Adam, lr=1e-3, weight_decay=1e-5
- **Scheduler:** CosineAnnealingLR (T_max = epochs, eta_min = 1e-5)
- **Gradient clipping:** max_norm = 1.0 (prevents gradient explosions in early training)


---

## 5. Anomaly Scoring

At inference time, the model is in eval mode (reparameterisation noise suppressed, z = μ):

```python
x_hat, mu, _ = model(imgs)
score = (imgs - x_hat).pow(2).mean(dim=(1, 2, 3))
```

The scalar reconstruction MSE per image is the anomaly score. Higher score = more anomalous.

**Per-pixel error maps** are produced by computing the absolute per-pixel difference and averaging across colour channels:

```python
error_map = (denorm(original) - denorm(reconstruction)).abs().mean(dim=0)
```

This localises the defect — the heatmap shows exactly which region of the image caused the high reconstruction error.

---

## 6. Results by Category

Categories are grouped by AUROC tier. For each, the reconstruction grid shows: top row = input, middle row = reconstruction, bottom row = error heatmap. Green labels are normal images, red labels are defects.

---

### Tier 1 — Strong (AUROC ≥ 0.90)

#### Toothbrush — AUROC 0.9806

| Config | Value |
|---|---|
| β | 2.0 |
| Latent dim | 256 |
| Image size | 128 |
| Epochs | 150 |
| Test set | 12 normal, 30 anomalous |
| Accuracy | 0.93 |

```
              precision    recall  f1-score
Normal            0.80      1.00      0.89
Anomalous         1.00      0.90      0.95
Accuracy                              0.93
```

The highest AUROC in the project. Toothbrush has a very consistent normal appearance — the bristle pattern and handle shape are highly stereotyped, making deviations immediately obvious to the reconstruction error. The small test set (42 images) makes the AUROC estimate less stable but the separation is visually clear.

![Toothbrush reconstruction grid](results/toothbrush/results/toothbrush_reconstruction_grid.png)

![Toothbrush ROC curve](results/toothbrush/results/toothbrush_roc_curve.png)

![Toothbrush score distribution](results/toothbrush/results/toothbrush_score_dist.png)

---

#### Bottle — AUROC 0.9548

| Config | Value |
|---|---|
| β | 2.0 |
| Latent dim | 256 |
| Image size | 128 |
| Epochs | 150 |
| Test set | 20 normal, 63 anomalous |
| Accuracy | 0.90 |

```
              precision    recall  f1-score
Normal            0.71      1.00      0.83
Anomalous         1.00      0.87      0.93
Accuracy                              0.90
```

Bottle defects (broken large, broken small, contamination) are structurally very different from a clean bottle surface. The reconstruction error separates cleanly.

![Bottle reconstruction grid](results/bottle/results/bottle_reconstruction_grid.png)

![Bottle ROC curve](results/bottle/results/bottle_roc_curve.png)

![Bottle score distribution](results/bottle/results/bottle_score_dist.png)

The combined evaluation notebook also produced a latent space visualisation and generated samples for bottle:

![Bottle latent space](combined/bottle_latent_space.png)

![Bottle generated samples](combined/bottle_generated_samples.png)

![Bottle score distribution (evaluation)](combined/bottle_score_distribution.png)

![Bottle training curves](results/bottle/results/bottle_training_curves.png)

---

### Tier 2 — Good (0.80–0.90)

#### Wood — AUROC 0.8886

| Config | Value |
|---|---|
| β | 4.0 |
| Latent dim | 512 |
| Image size | 64 |
| Epochs | 200 |
| Test set | 19 normal, 60 anomalous |
| Accuracy | 0.90 |

```
              precision    recall  f1-score
Normal            0.82      0.74      0.78
Anomalous         0.92      0.95      0.93
Accuracy                              0.90
```

Wood has a clear grain pattern that is consistent within normal samples. Defects (scratches, holes, liquid stains) break the grain continuity in ways the VAE cannot reproduce. Strong performance despite being a texture category — likely because wood grain has enough global structure to be meaningfully encoded at 64×64.

![Wood reconstruction grid](results/wood/results/wood_reconstruction_grid.png)

![Wood ROC curve](results/wood/results/wood_roc_curve.png)

![Wood score distribution](results/wood/results/wood_score_dist.png)

![Wood training curves](results/wood/results/wood_training_curves.png)

---

#### Hazelnut — AUROC 0.8607

| Config | Value |
|---|---|
| β | 2.0 |
| Latent dim | 256 |
| Image size | 128 |
| Epochs | 150 |
| Test set | 40 normal, 70 anomalous |
| Accuracy | 0.77 |

```
              precision    recall  f1-score
Normal            0.64      0.85      0.73
Anomalous         0.89      0.73      0.80
Accuracy                              0.77
```

Hazelnut has natural surface variation (the shell texture is irregular), which makes it moderately difficult. The model handles large structural defects (cracks, holes) well but struggles with subtle surface defects that look similar to normal shell variation.

![Hazelnut reconstruction grid](results/hazelnut/results/hazelnut_reconstruction_grid.png)

![Hazelnut ROC curve](results/hazelnut/results/hazelnut_roc_curve.png)

![Hazelnut score distribution](results/hazelnut/results/hazelnut_score_dist.png)

---

#### Screw — AUROC 0.8563

| Config | Value |
|---|---|
| β | 2.0 |
| Latent dim | 256 |
| Image size | 128 |
| Epochs | 150 |
| Test set | 41 normal, 119 anomalous |
| Accuracy | 0.76 |

```
              precision    recall  f1-score
Normal            0.51      0.88      0.65
Anomalous         0.94      0.71      0.81
Accuracy                              0.76
```

Screw thread patterns are highly regular — the VAE encodes the thread pitch and geometry well. Defects that break thread continuity produce clear reconstruction errors. Lower accuracy than AUROC suggests the optimal threshold is hard to set, but the ranking (AUROC) is strong.

![Screw reconstruction grid](results/screw/results/screw_reconstruction_grid.png)

![Screw ROC curve](results/screw/results/screw_roc_curve.png)

![Screw score distribution](results/screw/results/screw_score_dist.png)

---

#### Cable — AUROC 0.8347

| Config | Value |
|---|---|
| β | 2.0 |
| Latent dim | 256 |
| Image size | 128 |
| Epochs | 150 |
| Test set | 58 normal, 92 anomalous |
| Accuracy | 0.74 |

```
              precision    recall  f1-score
Normal            0.62      0.83      0.71
Anomalous         0.86      0.68      0.76
Accuracy                              0.74
```

Cable has complex multi-strand structure and many defect types (bent, cut, missing cable, peel). The VAE performs well overall but misses some subtle defects where the global cable structure is intact but a single strand is affected — local defects that don't register strongly at the image level.

![Cable reconstruction grid](results/cable/results/cable_reconstruction_grid.png)

![Cable ROC curve](results/cable/results/cable_roc_curve.png)

![Cable score distribution](results/cable/results/cable_score_dist.png)

---

#### Transistor — AUROC 0.8171

| Config | Value |
|---|---|
| β | 2.0 |
| Latent dim | 256 |
| Image size | 128 |
| Epochs | 150 |
| Test set | 60 normal, 40 anomalous |
| Accuracy | 0.77 |

```
              precision    recall  f1-score
Normal            0.78      0.87      0.82
Anomalous         0.76      0.62      0.68
Accuracy                              0.77
```

Transistor is balanced between normal and anomaly in the test set (60/40), which makes threshold selection more sensitive. Good overall performance. The main limitation is the small anomaly set (40 images) making the AUROC estimate noisier.

![Transistor reconstruction grid](results/transistor/results/transistor_reconstruction_grid.png)

![Transistor ROC curve](results/transistor/results/transistor_roc_curve.png)

![Transistor score distribution](results/transistor/results/transistor_score_dist.png)

---

### Tier 3 — Moderate (0.70–0.80)

#### Zipper — AUROC 0.7983

| Config | Value |
|---|---|
| β | 2.0 |
| Latent dim | 256 |
| Image size | 128 |
| Epochs | 150 |
| Test set | 32 normal, 119 anomalous |
| Accuracy | 0.75 |

```
              precision    recall  f1-score
Normal            0.45      0.78      0.57
Anomalous         0.93      0.75      0.83
Accuracy                              0.75
```

Zipper teeth form a very regular interlocking pattern, but zipper defects (broken teeth, missing teeth, fabric defects) vary widely in how much of the image they affect. The model detects large structural breaks reliably but loses precision on subtle defects.

![Zipper reconstruction grid](results/zipper/results/zipper_reconstruction_grid.png)

![Zipper ROC curve](results/zipper/results/zipper_roc_curve.png)

![Zipper score distribution](results/zipper/results/zipper_score_dist.png)

---

#### Leather — AUROC 0.7734

| Config | Value |
|---|---|
| β | 4.0 |
| Latent dim | 512 |
| Image size | 64 |
| Epochs | 200 |
| Test set | 32 normal, 92 anomalous |
| Accuracy | 0.69 |

```
              precision    recall  f1-score
Normal            0.45      1.00      0.62
Anomalous         1.00      0.58      0.73
Accuracy                              0.69
```

Leather has fine surface texture that the model reconstructs as an approximation. The 100% recall on anomalies at the selected threshold means no anomaly is missed, but normal images are over-flagged (low precision on normal). The underlying AUROC suggests the model has meaningful discriminative power even if threshold selection is tricky.

![Leather reconstruction grid](results/leather/results/leather_reconstruction_grid.png)

![Leather ROC curve](results/leather/results/leather_roc_curve.png)

![Leather score distribution](results/leather/results/leather_score_dist.png)

---

#### Pill — AUROC 0.7575

| Config | Value |
|---|---|
| β | 2.0 |
| Latent dim | 256 |
| Image size | 128 |
| Epochs | 150 |
| Test set | 26 normal, 141 anomalous |
| Accuracy | 0.73 |

```
              precision    recall  f1-score
Normal            0.32      0.65      0.43
Anomalous         0.92      0.74      0.82
Accuracy                              0.73
```

Pills have printed text and colour markings that the VAE must reconstruct precisely. The highly imbalanced test set (141 anomalous vs 26 normal) means even a weak detector gets decent accuracy, but the AUROC is an honest measure of ranking quality.

![Pill reconstruction grid](results/pill/results/pill_reconstruction_grid.png)

![Pill ROC curve](results/pill/results/pill_roc_curve.png)

![Pill score distribution](results/pill/results/pill_score_dist.png)

---

#### Grid — AUROC 0.7427

| Config | Value |
|---|---|
| β | 4.0 |
| Latent dim | 512 |
| Image size | 64 |
| Epochs | 200 |
| Test set | 21 normal, 57 anomalous |
| Accuracy | 0.63 |

```
              precision    recall  f1-score
Normal            0.41      0.86      0.55
Anomalous         0.91      0.54      0.68
Accuracy                              0.63
```

Grid is a texture category with a regular woven thread pattern. The model achieves moderate performance — better than carpet because grid defects (bent wires, broken threads) sometimes create structural discontinuities that register in reconstruction error. However the same score inversion tendency seen in carpet is present here at a milder level.

![Grid reconstruction grid](results/grid/results/grid_reconstruction_grid.png)

![Grid ROC curve](results/grid/results/grid_roc_curve.png)

![Grid score distribution](results/grid/results/grid_score_dist.png)

---

### Tier 4 — Weak (< 0.70)

#### Tile — AUROC 0.6854

| Config | Value |
|---|---|
| β | 4.0 |
| Latent dim | 512 |
| Image size | 64 |
| Epochs | 200 |
| Test set | 33 normal, 84 anomalous |
| Accuracy | 0.59 |

```
              precision    recall  f1-score
Normal            0.39      0.85      0.54
Anomalous         0.89      0.49      0.63
Accuracy                              0.59
```

Tile has a regular flat surface, but its defects include subtle cracks, stains, and roughness variations. The reconstruction error is only marginally higher on defect images because the tile surface has little fine detail for the VAE to get wrong. Near-random performance.

![Tile reconstruction grid](results/tile/results/tile_reconstruction_grid.png)

![Tile ROC curve](results/tile/results/tile_roc_curve.png)

![Tile score distribution](results/tile/results/tile_score_dist.png)

---

#### Capsule — AUROC 0.6215

| Config | Value |
|---|---|
| β | 2.0 |
| Latent dim | 256 |
| Image size | 128 |
| Epochs | 150 |
| Test set | 23 normal, 109 anomalous |
| Accuracy | 0.46 |

```
              precision    recall  f1-score
Normal            0.22      0.83      0.35
Anomalous         0.91      0.39      0.54
Accuracy                              0.46
```

Capsule is a difficult object category. The capsule surface has subtle defects (scratches, small cracks, squeeze, faulty imprint) that do not significantly change the global image statistics. The VAE reconstructs both normal and defective capsules with similar error, making score separation poor. High anomaly count (109) with very few normals (23) also makes threshold estimation unreliable.

![Capsule reconstruction grid](results/capsule/results/capsule_reconstruction_grid.png)

![Capsule ROC curve](results/capsule/results/capsule_roc_curve.png)

![Capsule score distribution](results/capsule/results/capsule_score_dist.png)

---

#### Metal Nut — AUROC 0.6080

| Config | Value |
|---|---|
| β | 2.0 |
| Latent dim | 256 |
| Image size | 128 |
| Epochs | 150 |
| Test set | 22 normal, 93 anomalous |
| Accuracy | 0.42 |

```
              precision    recall  f1-score
Normal            0.24      0.95      0.39
Anomalous         0.96      0.29      0.45
Accuracy                              0.42
```

Metal nut shows near-random performance. The metal nut can appear in different orientations (it is roughly rotationally symmetric), meaning the training distribution covers a wide range of appearances. Defects (bent, colour, flip, scratch) are often subtle relative to this natural appearance variation. The VAE cannot reliably distinguish pose variation from defect.

![Metal nut reconstruction grid](results/metal_nut/results/metal_nut_reconstruction_grid.png)

![Metal nut ROC curve](results/metal_nut/results/metal_nut_roc_curve.png)

![Metal nut score distribution](results/metal_nut/results/metal_nut_score_dist.png)

---

#### Carpet — AUROC 0.4843

| Config | Value |
|---|---|
| β | 1.5 (changed from 4.0 after KL collapse) |
| Latent dim | 512 |
| Image size | 128 (changed from 64) |
| Epochs | 200 |
| Test set | 28 normal, 89 anomalous |

The worst-performing category and the most technically instructive. Two complete training runs were required. The full story is in `carpet_training_report.md`; the key points are summarised below.

![Carpet reconstruction grid](results/carpet/results/carpet_reconstruction_grid.png)

![Carpet ROC curve](results/carpet/results/carpet_roc_curve.png)

![Carpet score distribution](results/carpet/results/carpet_score_dist.png)

---

## 7. Difficulties and Challenges

### 7.1 KL Collapse — Carpet Run 1

**What happened:** During the first carpet training run (β=4.0, img_size=64), the KL divergence collapsed from 95.9 at epoch 1 to 0.1 by epoch 75 and stayed there for the remaining 125 epochs. The result was AUROC 0.4326 — below random.

**The training log signature of collapse:**

```
Epoch   1/200  kl=95.9
Epoch  10/200  kl=2.9
Epoch  20/200  kl=0.9
Epoch  75/200  kl=0.1     ← collapsed, stays here
Epoch 200/200  kl=0.1
```

**Why it happens:** With β=4.0, the optimiser finds it easier to minimise total loss by driving μ→0 and σ→1 (making KL→0) rather than improving reconstruction. Once the encoder outputs the same z ≈ N(0,1) for every input, the decoder produces the same blurry average carpet reconstruction for every image. Reconstruction error becomes effectively random noise.

**Why carpet is especially susceptible:** Carpet texture at 64×64 is locally repetitive. The decoder can produce a plausible-looking carpet from a generic z because the texture is spatially uniform. This removes the pressure on the encoder to encode input-specific information.

**Fix:** Reduce β from 4.0 to 1.5. The lower KL penalty lets the encoder maintain an informative latent code. KL in Run 2 stayed at 62.4 at epoch 200 — fully healthy.

### 7.2 Score Inversion — Carpet Run 2

**What happened:** Even after fixing KL collapse with β=1.5, AUROC remained at 0.4843 — still below random.

**Why:** An AUROC below 0.5 means the model is scoring anomalies *lower* than normals — the signal is inverted. Negating all scores gives `1 − 0.4843 = 0.5157`, barely above chance. The discriminative signal is essentially zero.

**Root cause:** Carpet's defects (colour stains, cuts, holes) are *locally simpler* than normal carpet texture:

```
Normal carpet:  complex interlocking weave, fine thread detail, high spatial frequency
Defect carpet:  flat colour stain (uniform patch), cut edge (smooth line), hole (dark region)
```

The VAE finds these simple defect regions *easier* to reconstruct than the intricate normal weave. Reconstruction MSE at defect locations is lower than at normal locations — inverting the anomaly signal. This is a property of the data, not a bug in the implementation.

**This is well-documented in the literature.** MVTec's own paper (Bergmann et al., 2019) and subsequent benchmarks consistently show VAE and standard autoencoder methods near random on carpet and grid. The issue is architectural.


---

## 8. What Reconstruction Error Can and Cannot Detect

The core assumption of this approach is:

> *Anomalous images are harder to reconstruct than normal images.*

This holds when defects create **structural deviations** that differ significantly from normal patterns — cracks in bottles, missing cable insulation, foreign objects on screws. The VAE has never encoded these structures and reconstructs them poorly.

The assumption **fails** in two situations:

**1. Defects simpler than normal (carpet):** When defects are locally simpler than the normal texture, the VAE reconstructs them more easily than the normal regions. Score inverts.

**2. Natural appearance variation covers defect space (metal nut):** When normal pose variation is wider than the defect-to-normal gap in appearance space, the model cannot distinguish them.

Both failure modes share the same solution: move from image-level reconstruction scoring to **feature-space distance scoring** using a pretrained backbone. Methods like PatchCore extract ResNet or DINOv2 patch features, build a memory bank of normal features, and score test patches by nearest-neighbour distance in feature space. Published PatchCore results on MVTec: AUROC ~0.98 on carpet, ~0.99 on grid.

---

## 9. Summary

### 9.1 Full Results Table

| Category | AUROC | Accuracy | β | Latent | Img | Epochs | Normal | Anomaly |
|---|---|---|---|---|---|---|---|---|
| toothbrush | 0.9806 | 0.93 | 2.0 | 256 | 128 | 150 | 12 | 30 |
| bottle | 0.9548 | 0.90 | 2.0 | 256 | 128 | 150 | 20 | 63 |
| wood | 0.8886 | 0.90 | 4.0 | 512 | 64 | 200 | 19 | 60 |
| hazelnut | 0.8607 | 0.77 | 2.0 | 256 | 128 | 150 | 40 | 70 |
| screw | 0.8563 | 0.76 | 2.0 | 256 | 128 | 150 | 41 | 119 |
| cable | 0.8347 | 0.74 | 2.0 | 256 | 128 | 150 | 58 | 92 |
| transistor | 0.8171 | 0.77 | 2.0 | 256 | 128 | 150 | 60 | 40 |
| zipper | 0.7983 | 0.75 | 2.0 | 256 | 128 | 150 | 32 | 119 |
| leather | 0.7734 | 0.69 | 4.0 | 512 | 64 | 200 | 32 | 92 |
| pill | 0.7575 | 0.73 | 2.0 | 256 | 128 | 150 | 26 | 141 |
| grid | 0.7427 | 0.63 | 4.0 | 512 | 64 | 200 | 21 | 57 |
| tile | 0.6854 | 0.59 | 4.0 | 512 | 64 | 200 | 33 | 84 |
| capsule | 0.6215 | 0.46 | 2.0 | 256 | 128 | 150 | 23 | 109 |
| metal_nut | 0.6080 | 0.42 | 2.0 | 256 | 128 | 150 | 22 | 93 |
| carpet | 0.4843 | 0.62 | 1.5 | 512 | 128 | 200 | 28 | 89 |
| **MEAN** | **0.7776** | | | | | | | |

### 9.2 What Worked

- **Object categories with structural defects** responded well to the VAE approach. The top 7 categories (toothbrush through transistor) all achieved AUROC > 0.81 with no labels and no pretrained features.
- **β = 2.0 for object categories** was a reliable default. Raising β beyond this consistently risks KL collapse for categories with uniform backgrounds.
- **Perceptual loss** improved reconstruction quality and helped the model encode texture structure rather than just blurring everything.
- **Per-category configuration** was necessary. A single global config would have failed on texture categories.


### 9.3 What Did Not Work

- **Texture categories with fine detail** (carpet, grid, tile) showed fundamental limitations. Reconstruction MSE is the wrong scoring function for these categories.
- **Categories with pose variation** (metal nut) or highly localised small defects (capsule) require patch-level approaches.

### 9.4 The Right Next Step

For the failing categories, the correct architectural extension is **PatchCore** (Roth et al., 2022):
- Extract patch-level features using a frozen pretrained backbone (ResNet-50 or DINOv2)
- Build a memory bank of normal patch features (coreset subsampling for efficiency)
- Score test patches by nearest-neighbour distance in feature space
- No reconstruction, no KL, no texture difficulty

Published PatchCore AUROC on the same MVTec categories: carpet 0.984, grid 0.986, tile 0.987, metal_nut 0.982 — compared to this VAE's 0.48, 0.74, 0.69, 0.61.

The mean VAE AUROC of 0.7776 reported here is consistent with published simple VAE baselines on MVTec, which typically range from 0.70 to 0.80 mean AUROC. The value of this project is not in matching SOTA but in understanding exactly where and why reconstruction-based anomaly detection works and where it breaks down.

---

