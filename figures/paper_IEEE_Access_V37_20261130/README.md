# Exact manuscript figures — 30 November 2026 (V3.7)

Source-Aware Crop Enrichment and Boundary Continuity–Fidelity Trade-Offs in Balinese Endek Text-to-Image Synthesis

These 13 raster assets were extracted byte-for-byte from the final revised Word file, not regenerated. [Manifest](FIGURE_MANIFEST.json). The earlier 720-dpi export is historical. Figure 1 reuse permissions remain unresolved; no additional source-photo collection is published.

## Figure 1

![Figure 1](Fig_01_Endek_T2I.png)

Representative preprocessed Arm B training images: three original-source-derived full-frame samples per category (flora, fauna, decorative, and geometric). None is GAN-generated.

## Figure 2

![Figure 2](Fig_02_Endek_T2I.png)

Source-aware data partitioning and preprocessing for the Arm A full-frame control and Arm B crop-enriched treatment.

## Figure 3

![Figure 3](Fig_03_Endek_T2I.png)

Research framework integrating source-aware crop enrichment, the investigated Endek T2I method, controlled internal ablations, an adapted DF-GAN–MiniLM text-conditioned baseline [8], and the TiPGAN image-conditioned methodological reference [7]. The evaluation pathways address RQ1 and RQ2 through validation-based checkpoint selection, held-out quantitative and qualitative comparisons, and exploratory diagnostics supporting contributions C1–C3.

## Figure 4

![Figure 4](Fig_04_Endek_T2I.png)

Architecture of the investigated seam-regularized Endek T2I model, incorporating frozen multilingual MiniLM text embeddings, independent generator and discriminator class embeddings and condition projectors, conditional image generation, and projection-based discrimination. The generator objective combines adversarial loss, batch-mean feature-matching loss, and an optional four-pixel opposing-border consistency regularizer. The seam weight is set to 0.5 for the proposed configuration and zero for the matched no-seam control.

## Figure 5

![Figure 5](Fig_05_Endek_T2I.png)

Opposing-border seam regularization and boundary evaluation in Endek T2I. (a) Four-pixel opposing-border consistency loss incorporated into the generator objective, with λ = 0.5 for the proposed seam-regularized configuration and λ = 0 for the matched no-seam baseline. (b) One-pixel opposing-edge gap computed from normalized held-out generated images. (c) Exploratory multi-width boundary diagnostics at one-, four-, and eight-pixel widths to characterize the spatial extent of boundary consistency improvements. All opposing strips are compared without reflection or reversal.

## Figure 6

![Figure 6](Fig_06_Endek_T2I.png)

Checkpoint-validation KID after source-aware preprocessing under the full-frame Arm A and crop-enriched Arm B protocols. This is a validation comparison, not a final held-out result.

## Figure 7

![Figure 7](Fig_07_Endek_T2I.png)

Exploratory three-seed held-out model comparison showing (a) pooled FID, (b) pooled KID, (c) opposite-border gap, and (d) LPIPS diversity. Bars show mean ± sample SD across seeds, with 37 independent real references and 256 generated images per run.

## Figure 8

![Figure 8](Fig_08_Endek_T2I.png)

Per-seed trajectories of pooled FID, KID, opposing-border gap, and LPIPS diversity for Transformer/no-seam, adapted DF-GAN–MiniLM, and seam-regularized Endek T2I. The horizontal axis denotes training seed, not independent dataset replication.

## Figure 9

![Figure 9](Fig_09_Endek_T2I.png)

Actual prompt-matched generated samples at seed 42 and fixed within-class index 0 for flora, fauna, decorative, and geometric Endek motifs. Columns are Transformer/no-seam, proposed seam-regularized Endek T2I, and adapted DF-GAN–MiniLM. These are genuine saved model outputs; visual appearance is not expert-validated.

## Figure 10

![Figure 10](Fig_10_Endek_T2I.png)

Two-by-two periodic tiling of the same prompt-matched seed-42 images in Fig. 9, displayed for all four motif categories and all three text-conditioned models. Tiling illustrates border transitions, while the numerical one-pixel border-gap metric is reported separately in Table VII.

## Figure 11

![Figure 11](Fig_11_Endek_T2I.png)

Actual TiPGAN image-conditioned training outputs for Flora, Fauna, Decorative (50,000 iterations), and Geometric (last stored visual output at 47,500; checkpoint at 48,000). These are single-reference training samples and are not text-to-image or independently held-out results.

## Figure 12

![Figure 12](Fig_12_Endek_T2I.png)

Class-wise three-seed mean FID/KID versus the one-pixel opposing-border gap for the two controlled Endek T2I variants. Arrows connect the no-seam control (circle) to the seam-regularized proposed model (square); lower ordinate values indicate closer border agreement. Class-level FID/KID are exploratory because each category has only 5–15 independent real test references.

## Figure 13

![Figure 13](Fig_13_Endek_T2I.png)

Within-prompt LPIPS diversity for four Endek motif categories across three training seeds. Each estimate averages 40 reproducibly sampled same-prompt image pairs, with LPIPS evaluated using the AlexNet implementation. Near-zero values indicate very limited measured perceptual variation, not a mechanistic proof of mode collapse.
