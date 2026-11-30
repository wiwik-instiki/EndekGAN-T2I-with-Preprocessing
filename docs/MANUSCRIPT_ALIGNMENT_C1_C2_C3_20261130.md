# Manuscript alignment — 30 November 2026

Source-Aware Crop Enrichment and Boundary Continuity–Fidelity Trade-Offs in Balinese Endek Text-to-Image Synthesis

## Research questions

**RQ1:** How do training-only crop enrichment and the resulting training protocol relate to checkpoint-validation KID under fixed source partitions, and are the observed differences consistent with exploratory held-out FID/KID?

**RQ2:** Under crop enrichment, how does opposing-border regularization affect held-out border gap, FID, KID, and LPIPS diversity relative to the matched no-seam control, and how do these outcomes compare descriptively with adapted DF-GAN–MiniLM?

## Main contributions (from final Word)

Source-aware empirical assessment of crop-enriched training (C1, RQ1). We compare 944 full-frame/augmented views and 1,280 crop-enriched views from the same 296 training photographs. Three-seed validation KID and exploratory held-out FID/KID characterize distributional differences without treating derived views as new independent sources. Unequal realized training budgets constrain crop-specific causal attribution.

Characterization of the boundary continuity–fidelity–diversity trade-off (C2, RQ2). A matched internal comparison of seam/no-seam configurations and a descriptive external comparison with adapted DF-GAN–MiniLM quantify boundary gap, pooled FID/KID, and within-prompt LPIPS using 37 held-out real references and 256 generated images per model–seed. The findings distinguish local border agreement from distributional fidelity and perceptual variation.

Exploratory multi-width boundary and conditional-responsiveness diagnostics (C3, supporting RQ2). Post hoc analyses of 1-, 4-, and 8-pixel opposing-border gaps and 288 fixed-latent prompt pairs characterize the spatial extent of border improvements and sensitivity to wording changes. These diagnostics, supported by saved image panels and repeated tiles, distinguish local continuity from broader motif structure and validated semantic fidelity.

## Conclusion and evidence boundaries

For RQ1 (C1), Arm B expanded the training pool from 944 to 1,280 views by adding 336 crops from the same 296 original training sources. Mean checkpoint-validation KID fell from 0.23041 to 0.12669 without seam loss and from 0.24581 to 0.18445 with it. Exploratory held-out FID/KID favored Arm B in all six pooled model–seed comparisons and 22/24 class-wise pairs per metric. These observations support the crop-enriched protocol under the evaluated settings; unequal realized training budgets and the small held-out reference set prevent crop-specific causal or generalization claims.

For RQ2 (C2), seam regularization reduced the mean one-pixel border gap from 0.08993 to 0.05338 (40.65%), but worsened pooled FID (254.474 to 302.127), KID (0.12848 to 0.19085), and within-prompt LPIPS diversity (0.25630 to 0.03315). The seam model achieved a smaller gap than adapted DF-GAN–MiniLM, but not better overall image quality. One no-seam seed also exhibited very low variation. These results characterize a trade-off, not a new GAN architecture, proven mode-collapse mechanism, or globally seamless synthesis. TiPGAN remains a separate image-conditioned reference.

C3 supports RQ2 through exploratory diagnostics: four-pixel gap decreased from 0.10825 to 0.05643 (12/12 class–seed pairs), while eight-pixel gap decreased from 0.10582 to 0.08940 (9/12). The 288 fixed-latent prompt pairs showed limited responsiveness to color, layout, and technique wording, not verified semantic fidelity. Artifact checks support reproducibility. Limitations include small and class-imbalanced test data, unequal realized training budgets, uncertain acquisition provenance for one train/validation pair, inherited prompts, and no blinded artisan assessment. The findings motivate evaluation of multiple objectives rather than border agreement alone; wider generalization and cultural validity remain open.

## Artwork provenance

[Exact embedded figures](../figures/paper_IEEE_Access_V37_20261130/README.md) and [manifest](../figures/paper_IEEE_Access_V37_20261130/FIGURE_MANIFEST.json). No new training, checkpoints or evaluation data generated. The 20 November documentation is a historical snapshot.
