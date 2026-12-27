# Reproducibility gaps that must be resolved against the original experiment log

This repository implements the method and evaluation protocol described in the manuscript. It cannot independently recreate the paper's exact numerical tables from the manuscript alone. The following original-run details were not present in the supplied source files and must be confirmed before claiming bit-for-bit or exact numerical reproduction:

1. The exact 1,500 instance IDs (500 per dataset) and 700 image–query pair IDs.
2. Dataset release/version checksums and any filtering/annotation exclusions.
3. Exact detector checkpoints, Ultralytics versions, DETR checkpoint revision, image sizes, preprocessing and feature-layer indices.
4. Exact auxiliary YOLOv8-Seg checkpoint and whether segmentation inference uses the same image-size/preprocessing settings.
5. The random seed used for K-Means and Saltelli/Sobol sampling in the reported experiments.
6. The Gaussian-blur sigma and boundary handling used for the perturbation baseline.
7. The exact VLM model snapshot/API version, prompt templates, decoding settings, and raw model outputs.
8. The human-study participant-by-trial raw responses and method-rating records. Aggregate means, SDs, and votes cannot reconstruct valid participant-clustered inference or Krippendorff's alpha.
9. The ground-truth masks and thresholding rule used for localization mIoU. VOC detection XML and BDD detection boxes alone do not provide instance masks.
10. The exact official implementations/configurations for ODAM, D-RISE, CRAFT, Cross-Modal, RAG-XAI, and VideoLLaMB. The included D-RISE-style and NMF/CRAFT-inspired utilities are explicitly labelled reimplementations, not official baseline repositories.
11. The exact latency timing boundary and whether segmentation inference, image I/O, preprocessing, warm-up, and model initialization are included.
12. The exact ablation construction for “K-Means concepts only” and “K-Means + Sobol” (including the heatmap used when concept ranking or instance masking is absent).
13. The exact Grad-CAM/ODAM, CRAFT, Cross-Modal, RAG-XAI, and VideoLLaMB configurations used to produce the comparative table and qualitative examples.

The supplied default configuration uses explicit reproducibility defaults (seed 42, blur sigma 11, feature layer -2) where the paper did not record an original value. These are operational defaults, not a claim that they were the original experiment settings. The Otsu implementation uses a binary bright-pixel threshold; if it returns an empty mask, the default safeguard is the target bounding box. That safeguard and polarity must be checked against the original implementation. Update the configuration to the logged values before reproducing the reported tables.
