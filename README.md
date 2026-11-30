# Source-Aware Crop Enrichment and Boundary Continuity–Fidelity Trade-Offs in Balinese Endek Text-to-Image Synthesis

**Manuscript:** IEEE Access submission-stage Word, 30 November 2026 (V3.7 final revision). **Method:** Endek T2I. Not accepted or published.

This repository supports a controlled empirical study of crop-enriched training and boundary continuity–fidelity–diversity trade-offs. The earlier EndekGAN-T2I prototype already used text/class conditioning and seam loss; the present work does not claim a novel GAN architecture or first-time seam regularization. No experiments were added in the November 30 manuscript synchronization.

[Research questions and contributions](#research-questions-and-contributions) · [Dataset](#dataset-and-preprocessing) · [Methods](#methods-and-comparators) · [Results](#results-and-evidence) · [Figures 1–13](#manuscript-figures-113) · [Code and data](#code-and-data-availability)

## Research questions and contributions

- **RQ1 — Source-aware preprocessing:** How do training-only crop enrichment and the resulting training protocol relate to checkpoint-validation KID under fixed source partitions, and are the observed differences consistent with exploratory held-out FID/KID?
- **RQ2 — Boundary continuity–fidelity–diversity trade-off:** Under crop enrichment, how does opposing-border regularization affect held-out border gap, FID, KID, and LPIPS diversity relative to the matched no-seam control, and how do these outcomes compare descriptively with adapted DF-GAN–MiniLM?

**C1.** Source-aware empirical assessment of crop-enriched training (C1, RQ1). We compare 944 full-frame/augmented views and 1,280 crop-enriched views from the same 296 training photographs. Three-seed validation KID and exploratory held-out FID/KID characterize distributional differences without treating derived views as new independent sources. Unequal realized training budgets constrain crop-specific causal attribution.

**C2.** Characterization of the boundary continuity–fidelity–diversity trade-off (C2, RQ2). A matched internal comparison of seam/no-seam configurations and a descriptive external comparison with adapted DF-GAN–MiniLM quantify boundary gap, pooled FID/KID, and within-prompt LPIPS using 37 held-out real references and 256 generated images per model–seed. The findings distinguish local border agreement from distributional fidelity and perceptual variation.

**C3.** Exploratory multi-width boundary and conditional-responsiveness diagnostics (C3, supporting RQ2). Post hoc analyses of 1-, 4-, and 8-pixel opposing-border gaps and 288 fixed-latent prompt pairs characterize the spatial extent of border improvements and sensitivity to wording changes. These diagnostics, supported by saved image panels and repeated tiles, distinguish local continuity from broader motif structure and validated semantic fidelity.

## Dataset and preprocessing

370 nominally distinct source photographs, split before preprocessing. All inputs are 256 × 256 RGB; derived views inherit source IDs and prompts. Only training views are augmented/cropped.

| Category | Source photos | Train sources | Arm A views | Added crops | Arm B views | Validation | Test |
|---|---:|---:|---:|---:|---:|---:|---:|
| Flora | 147 | 118 | 236 | 84 | 320 | 14 | 15 |
| Fauna | 53 | 42 | 236 | 84 | 320 | 6 | 5 |
| Decorative | 112 | 90 | 236 | 84 | 320 | 11 | 11 |
| Geometric | 58 | 46 | 236 | 84 | 320 | 6 | 6 |
| **Total** | **370** | **296** | **944** | **336** | **1,280** | **37** | **37** |

SHA-256 grouping found no exact source overlap. One dHash train/validation candidate was visually judged distinct; missing acquisition metadata leaves residual physical-source uncertainty. Crops are not independent new photographs; their inherited prompt semantics remain unverified.

[Dataset methods](docs/DATASET_PREPROCESSED_IEEE_20261117.md) · [Methods and provenance audit](docs/METHODS_AUDIT_NEAR_DUPLICATE_FAIRNESS_METRICS_20261120.md) · [Source counts](data/dataset_aggregate_counts.csv)

## Methods and comparators

| Role | Implementation/reference | Evaluation scope |
|---|---|---|
| Investigated method | Endek T2I, frozen multilingual MiniLM + class conditioning, seam weight 0.5 | Controlled internal Arm B comparison |
| Matched internal control | Transformer/no-seam, seam weight 0 | Same architecture/configured settings; realized steps may differ |
| RQ1 treatment | Arm A vs Arm B, transformer and seam configurations | Three paired seeds each; validation KID and exploratory held-out FID/KID |
| External T2I comparator | Adapted DF-GAN–MiniLM; Tao et al. [8], [CVPR 2022](https://doi.org/10.1109/CVPR52688.2022.01602) | Descriptive task/data-matched comparison, not compute- or architecture-matched |
| Primary textile reference | TiPGAN; He et al. [7], [Computer-Aided Design 2025](https://doi.org/10.1016/j.cad.2025.103866) | Four single-reference image-conditioned training fits; not a held-out T2I ranking |

**Training and architecture (Figs. 3–5):** Frozen 384-D MiniLM, independent 64-D class embeddings and 256-D G/D projectors, 128-D Gaussian latent vector, six up/downsampling blocks, 256 × 256 RGB output. The discriminator uses the sum of unconditional and affine condition-projection scores, including bias. Generator objective: L_G = L_adv + 5 L_FM + λ L_seam, with batch-mean feature matching and aligned four-pixel opposing strips on tanh outputs in [-1,1]. D hinge step and separate periodic R1 (γ=5, r=16); G EMA decay 0.999. The held-out edge-gap metric uses saved RGB / 255, one-pixel edges, and half the sum of horizontal and vertical MAEs. The extended diagnostic uses the same average at widths 1, 4 and 8. No reflection or reversal.

**Evidence coverage (Table V):** 24 internal training runs (6 Arm A + 18 Arm B), 3 independently adapted DF-GAN training runs, 4 TiPGAN train-only fits. 15 held-out model–seed evaluations (6 Arm A + 6 core Arm B + 3 adapted DF-GAN). Seeds 42, 123, 2025. Validation KID selects checkpoints; test data do not select checkpoints. Each held-out evaluation uses 37 real references and 256 generated images (64/class).

[Training/evaluation engine](scripts/endek_v2_preprocessing_training_engine.py) · [24 runs](results/all_24_runs.csv) · [TiPGAN status](results/TIPGAN_FOUR_CLASS_TRAINING_STATUS_20261120.csv)

## Results and evidence

### RQ1 / C1 — Crop-enriched protocol

| Checkpoint-validation KID (lower is better) | Arm A | Arm B |
|---|---:|---:|
| Transformer/no-seam | 0.23041 | 0.12669 |
| Seam-regularized | 0.24581 | 0.18445 |

Exploratory held-out FID/KID favored Arm B in all 6 pooled model–seed comparisons and 22/24 class–seed comparisons per metric. Unequal realized training budgets and devices limit crop-specific causal inference.

[Validation summary](results/three_seed_checkpoint_validation_summary.csv) · [Pooled Arm A/B](results/Arm_A_vs_B_heldout_pooled_20261120.csv) · [Class-wise Arm A/B](results/Arm_A_vs_B_heldout_classwise_20261120.csv)

### RQ2 / C2 — Three-seed continuity–fidelity–diversity trade-off

| Model | Pooled FID ↓ | Pooled KID ↓ | 1-pixel gap ↓ | LPIPS diversity |
|---|---:|---:|---:|---:|
| Transformer/no-seam | 254.474 | 0.12848 | 0.08993 | 0.25630 |
| Adapted DF-GAN–MiniLM | 265.696 | 0.17703 | 0.10984 | 0.44268 |
| Seam-regularized Endek T2I | 302.127 | 0.19085 | 0.05338 | 0.03315 |


The seam configuration lowers the one-pixel gap by 40.65% relative to its matched control, while FID and KID increase and within-prompt LPIPS diversity decreases. These observations characterize a trade-off, not overall superiority. LPIPS is measured within prompts (40 pairs per class/model–seed); near-zero LPIPS is not proof of a mode-collapse mechanism.

[Per-seed nine-model–seed table](results/DFGAN_EndekGAN_real_matched_three_seeds.csv) · [Internal per-class evaluations](results/heldout_B_transformer_vs_seam_all3seeds_allclasses.csv) · [TiPGAN train-only results](results/TIPGAN_FOUR_CLASS_TRAINING_STATUS_20261120.csv)

### C3 / RQ2 — Exploratory diagnostics

| Opposing-border width | No-seam gap | Seam gap | Lower seam gap, class–seed cells |
|---|---:|---:|---:|
| 1 px | 0.08993 | 0.05338 | 12/12 |
| 4 px | 0.10825 | 0.05643 | 12/12 |
| 8 px | 0.10582 | 0.08940 | 9/12 |

The 1,536 saved Arm B outputs support a post hoc spatial-sensitivity analysis. The 288 fixed-latent prompt pairs (two models, three seeds, four classes, three attributes, four latent vectors) show limited responsiveness, not validated semantics.

| Attribute | No-seam RMSE | Seam RMSE |
|---|---:|---:|
| Color | 0.01222 | 0.00443 |
| Layout | 0.00488 | 0.00159 |
| Technique | 0.01383 | 0.00510 |

[Multi-width pooled CSV](results/BAND_GAP_POOLED_1_4_8_20261120.csv) · [Paired class–seed CSV](results/BAND_GAP_PAIRED_12CELLS_20261120.csv) · [Prompt diagnostic CSV](results/PROMPT_FIXED_LATENT_SUMMARY_20261120.csv) · [Sanitized historical artifact audit](results/ARM_A_KAGGLE_AUDIT_PUBLIC_20261120.json)

Artifact verification (1,617 files in the historical Arm A audit) supports reproducibility but is not a main scientific contribution.

## Manuscript figures 1–13

The canonical gallery below contains exact embedded artwork from the 30 November Word file (SHA-256 verified). No resampling is applied; actual pixel dimensions and embedded DPI metadata are recorded in the manifest. Figures 3–5 are revised schematics; experimental images and scores were not regenerated. Historical 20 November figure exports are retained for traceability, not the current artwork.

[Current figure gallery](figures/paper_IEEE_Access_V37_20261130/README.md) · [SHA-256 manifest](figures/paper_IEEE_Access_V37_20261130/FIGURE_MANIFEST.json) · [CSV manifest](figures/paper_IEEE_Access_V37_20261130/FIGURE_MANIFEST.csv)

### Figure 1

<p align="center"><a href="figures/paper_IEEE_Access_V37_20261130/Fig_01_Endek_T2I.png"><img src="figures/paper_IEEE_Access_V37_20261130/Fig_01_Endek_T2I.png" alt="Manuscript Figure 1" width="850"></a></p>

*Fig. 1. Representative preprocessed Arm B training images: three original-source-derived full-frame samples per category (flora, fauna, decorative, and geometric). None is GAN-generated.*

### Figure 2

<p align="center"><a href="figures/paper_IEEE_Access_V37_20261130/Fig_02_Endek_T2I.png"><img src="figures/paper_IEEE_Access_V37_20261130/Fig_02_Endek_T2I.png" alt="Manuscript Figure 2" width="850"></a></p>

*Fig. 2. Source-aware data partitioning and preprocessing for the Arm A full-frame control and Arm B crop-enriched treatment.*

### Figure 3

<p align="center"><a href="figures/paper_IEEE_Access_V37_20261130/Fig_03_Endek_T2I.png"><img src="figures/paper_IEEE_Access_V37_20261130/Fig_03_Endek_T2I.png" alt="Manuscript Figure 3" width="850"></a></p>

*Fig. 3. Research framework integrating source-aware crop enrichment, the investigated Endek T2I method, controlled internal ablations, an adapted DF-GAN–MiniLM text-conditioned baseline [8], and the TiPGAN image-conditioned methodological reference [7]. The evaluation pathways address RQ1 and RQ2 through validation-based checkpoint selection, held-out quantitative and qualitative comparisons, and exploratory diagnostics supporting contributions C1–C3.*

### Figure 4

<p align="center"><a href="figures/paper_IEEE_Access_V37_20261130/Fig_04_Endek_T2I.png"><img src="figures/paper_IEEE_Access_V37_20261130/Fig_04_Endek_T2I.png" alt="Manuscript Figure 4" width="850"></a></p>

*Fig. 4. Architecture of the investigated seam-regularized Endek T2I model, incorporating frozen multilingual MiniLM text embeddings, independent generator and discriminator class embeddings and condition projectors, conditional image generation, and projection-based discrimination. The generator objective combines adversarial loss, batch-mean feature-matching loss, and an optional four-pixel opposing-border consistency regularizer. The seam weight is set to 0.5 for the proposed configuration and zero for the matched no-seam control.*

### Figure 5

<p align="center"><a href="figures/paper_IEEE_Access_V37_20261130/Fig_05_Endek_T2I.png"><img src="figures/paper_IEEE_Access_V37_20261130/Fig_05_Endek_T2I.png" alt="Manuscript Figure 5" width="850"></a></p>

*Fig. 5. Opposing-border seam regularization and boundary evaluation in Endek T2I. (a) Four-pixel opposing-border consistency loss incorporated into the generator objective, with λ = 0.5 for the proposed seam-regularized configuration and λ = 0 for the matched no-seam baseline. (b) One-pixel opposing-edge gap computed from normalized held-out generated images. (c) Exploratory multi-width boundary diagnostics at one-, four-, and eight-pixel widths to characterize the spatial extent of boundary consistency improvements. All opposing strips are compared without reflection or reversal.*

### Figure 6

<p align="center"><a href="figures/paper_IEEE_Access_V37_20261130/Fig_06_Endek_T2I.png"><img src="figures/paper_IEEE_Access_V37_20261130/Fig_06_Endek_T2I.png" alt="Manuscript Figure 6" width="850"></a></p>

*Fig. 6. Checkpoint-validation KID after source-aware preprocessing under the full-frame Arm A and crop-enriched Arm B protocols. This is a validation comparison, not a final held-out result.*

### Figure 7

<p align="center"><a href="figures/paper_IEEE_Access_V37_20261130/Fig_07_Endek_T2I.png"><img src="figures/paper_IEEE_Access_V37_20261130/Fig_07_Endek_T2I.png" alt="Manuscript Figure 7" width="850"></a></p>

*Fig. 7. Exploratory three-seed held-out model comparison showing (a) pooled FID, (b) pooled KID, (c) opposite-border gap, and (d) LPIPS diversity. Bars show mean ± sample SD across seeds, with 37 independent real references and 256 generated images per run.*

### Figure 8

<p align="center"><a href="figures/paper_IEEE_Access_V37_20261130/Fig_08_Endek_T2I.png"><img src="figures/paper_IEEE_Access_V37_20261130/Fig_08_Endek_T2I.png" alt="Manuscript Figure 8" width="850"></a></p>

*Fig. 8. Per-seed trajectories of pooled FID, KID, opposing-border gap, and LPIPS diversity for Transformer/no-seam, adapted DF-GAN–MiniLM, and seam-regularized Endek T2I. The horizontal axis denotes training seed, not independent dataset replication.*

### Figure 9

<p align="center"><a href="figures/paper_IEEE_Access_V37_20261130/Fig_09_Endek_T2I.png"><img src="figures/paper_IEEE_Access_V37_20261130/Fig_09_Endek_T2I.png" alt="Manuscript Figure 9" width="850"></a></p>

*Fig. 9. Actual prompt-matched generated samples at seed 42 and fixed within-class index 0 for flora, fauna, decorative, and geometric Endek motifs. Columns are Transformer/no-seam, proposed seam-regularized Endek T2I, and adapted DF-GAN–MiniLM. These are genuine saved model outputs; visual appearance is not expert-validated.*

### Figure 10

<p align="center"><a href="figures/paper_IEEE_Access_V37_20261130/Fig_10_Endek_T2I.png"><img src="figures/paper_IEEE_Access_V37_20261130/Fig_10_Endek_T2I.png" alt="Manuscript Figure 10" width="850"></a></p>

*Fig. 10. Two-by-two periodic tiling of the same prompt-matched seed-42 images in Fig. 9, displayed for all four motif categories and all three text-conditioned models. Tiling illustrates border transitions, while the numerical one-pixel border-gap metric is reported separately in Table VII.*

### Figure 11

<p align="center"><a href="figures/paper_IEEE_Access_V37_20261130/Fig_11_Endek_T2I.png"><img src="figures/paper_IEEE_Access_V37_20261130/Fig_11_Endek_T2I.png" alt="Manuscript Figure 11" width="850"></a></p>

*Fig. 11. Actual TiPGAN image-conditioned training outputs for Flora, Fauna, Decorative (50,000 iterations), and Geometric (last stored visual output at 47,500; checkpoint at 48,000). These are single-reference training samples and are not text-to-image or independently held-out results.*

### Figure 12

<p align="center"><a href="figures/paper_IEEE_Access_V37_20261130/Fig_12_Endek_T2I.png"><img src="figures/paper_IEEE_Access_V37_20261130/Fig_12_Endek_T2I.png" alt="Manuscript Figure 12" width="850"></a></p>

*Fig. 12. Class-wise three-seed mean FID/KID versus the one-pixel opposing-border gap for the two controlled Endek T2I variants. Arrows connect the no-seam control (circle) to the seam-regularized proposed model (square); lower ordinate values indicate closer border agreement. Class-level FID/KID are exploratory because each category has only 5–15 independent real test references.*

### Figure 13

<p align="center"><a href="figures/paper_IEEE_Access_V37_20261130/Fig_13_Endek_T2I.png"><img src="figures/paper_IEEE_Access_V37_20261130/Fig_13_Endek_T2I.png" alt="Manuscript Figure 13" width="850"></a></p>

*Fig. 13. Within-prompt LPIPS diversity for four Endek motif categories across three training seeds. Each estimate averages 40 reproducibly sampled same-prompt image pairs, with LPIPS evaluated using the AlexNet implementation. Near-zero values indicate very limited measured perceptual variation, not a mechanistic proof of mode collapse.*

## Scientific limitations and publication status

The real test references are small and class-imbalanced (5–15 per class), while generated samples are balanced. FID/KID remain exploratory; seed SD is not new-population uncertainty. Neither border agreement nor LPIPS validates cultural authenticity, semantic prompt fidelity, globally seamless structure or weaving feasibility. Expert assessment is reserved for subsequent dissertation development. No new experiments or claims of statistical superiority are made by this synchronization.

The earlier [EndekGAN-T2I repository](https://github.com/wiwik-instiki/EndekGAN-T2I) is separate methodological lineage and was not modified. The current IEEE Access manuscript is submission-stage, not accepted. Author approval, image rights, and any related-manuscript overlap require confirmation before submission.

## Code and data availability

Shareable evidence includes preprocessing/evaluation scripts, sanitized notebooks, aggregate source counts, three-seed metrics and selected figures. Full source photographs, derivative crops, private source-linked prompts/manifests, checkpoints and raw training outputs remain restricted. Selected Figure 1 examples were already publicly displayed; public reuse permissions remain unresolved. Public code supports inspection, not independent end-to-end retraining.

[Availability statement](docs/CODE_AND_DATA_AVAILABILITY_IEEE.md) · [Current manuscript alignment](docs/MANUSCRIPT_ALIGNMENT_C1_C2_C3_20261130.md) · [Scripts](scripts/) · [Notebooks](notebooks/) · [Results](results/) · [Tables](tables/) · [Historical evidence and references](docs/)

No external funding is reported in the manuscript. AI-assisted editorial revision and schematic diagrams are distinguished from original training outputs and numerical measurements; the authors retain responsibility for review and verification.
