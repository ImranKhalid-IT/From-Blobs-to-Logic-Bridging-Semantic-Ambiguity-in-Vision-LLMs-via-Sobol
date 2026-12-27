# Sobol-Verified Instance-Level Concept Attribution for Grounded Vision-Language Explanations in Object Detection

This repository is a reproducible **implementation package** for the method described in the manuscript. It includes the proposed three-stage pipeline, detector adapters, instance masking, Saltelli/Jansen Sobol verification, heatmap/crop generation, VLM interfaces, faithfulness/localization evaluation, robustness utilities, latency benchmarking, VLM error aggregation, and participant-cluster-aware human-study analysis.

> **Important distinction:** this code is not evidence that the manuscript's reported numbers have been independently reproduced. The manuscript does not contain the raw 1,500-instance manifest, 700 VLM annotation records, participant-level human-study responses, all checkpoint revisions, or every implementation hyperparameter. See [`REPRODUCIBILITY_GAPS.md`](REPRODUCIBILITY_GAPS.md) before using the outputs as a reproduction claim.

## 1. Repository structure

```text
causal_dual_modal_repro/
├── configs/default.yaml              # Method, detector and VLM settings
├── data/manifest_schema.csv          # Unified target-instance manifest schema
├── data/HUMAN_STUDY_SCHEMA.md        # Raw participant-level study schema
├── src/cdme/
│   ├── concepts.py                   # Feature standardization + K-means concepts
│   ├── masking.py                    # YOLOv8-Seg matching + Otsu fallback
│   ├── sobol.py                      # Saltelli binary design + Jansen total effects
│   ├── pipeline.py                   # End-to-end three-stage method
│   ├── detectors/                    # Ultralytics, Faster R-CNN, DETR adapters
│   ├── vlm.py                        # Hosted OpenAI vision model / local LLaVA-1.5
│   ├── metrics.py                    # Insertion, deletion, localization, size groups
│   ├── robustness.py                 # Blur, salt-pepper and dark-image conditions
│   ├── human_eval.py                 # Participant-level repeated-measures analysis
│   ├── baselines.py                  # D-RISE-style and NMF/CRAFT-inspired utilities
│   └── evaluation.py                 # Manifest execution and result aggregation
├── scripts/                          # Command-line experiment entry points
├── tests/                            # Core unit and pipeline smoke tests
└── outputs/                          # Generated results (not included in version control)
```

## 2. Environment setup

Recommended environment: Python 3.10, PyTorch 2.1.x, torchvision 0.16.x, and CUDA-compatible PyTorch wheels for the target GPU. Install PyTorch/torchvision from the official PyTorch installation selector first if a GPU build is required, then:

```bash
cd causal_dual_modal_repro
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -e ".[all]"
```

The `all` extra installs Ultralytics, Transformers, OpenAI, pycocotools, statsmodels, Krippendorff, and SALib. The Sobol sampler has a SciPy QMC fallback if SALib is unavailable. For a CPU-only smoke test, the core dependencies and PyTorch CPU build are sufficient.

Check the package:

```bash
pytest -q
```

## 3. Dataset preparation

The repository does not redistribute MS COCO, PASCAL VOC, or BDD100K. Download each dataset from its official source and retain the applicable research-use terms. Convert object annotations into the common CSV manifest.

### MS COCO

```bash
python scripts/build_manifest.py coco \
  --annotations /data/coco/annotations/instances_val2017.json \
  --image-root /data/coco/val2017 \
  --split val \
  --output data/processed/coco_val.csv
```

### PASCAL VOC

```bash
python scripts/build_manifest.py voc \
  --annotation-dir /data/VOCdevkit/VOC2007/Annotations \
  --image-root /data/VOCdevkit/VOC2007/JPEGImages \
  --split test \
  --output data/processed/voc2007_test.csv
```

### BDD100K detection

```bash
python scripts/build_manifest.py bdd \
  --labels /data/bdd100k/labels/bdd100k_labels_images_val.json \
  --image-root /data/bdd100k/images/100k/val \
  --split val \
  --output data/processed/bdd_val.csv
```

Merge the three CSV files using pandas, preserving unique `sample_id` values. The manifest columns are:

| Column | Meaning |
|---|---|
| `sample_id` | Unique object-instance identifier |
| `dataset` | `COCO`, `VOC`, or `BDD100K` |
| `image_path` | Image file path; relative paths are resolved from the manifest directory |
| `x1,y1,x2,y2` | Target bounding box in pixel coordinates, half-open XYXY convention |
| `class_name` | Target category name; matched case-insensitively to detector labels |
| `class_id` | Optional detector class ID (not the raw dataset category ID); leave blank if category-name matching is used |
| `query` | User query passed to the VLM prompt |
| `gt_mask_path` | Optional binary ground-truth instance mask path for localization evaluation |
| `split` | Dataset split label |

The COCO and BDD converters produce boxes, not instance masks. For mIoU, provide a ground-truth mask path for every instance whose localization score is to be evaluated. Do not use the auxiliary predicted YOLOv8-Seg mask as ground truth.

To sample 500 instances per dataset deterministically:

```bash
python scripts/create_subset.py \
  --manifest data/processed/all_instances.csv \
  --per-dataset 500 --seed 42 \
  --output data/processed/faithfulness_1500.csv
```

Use the original study's exact sample IDs instead of a new random sample if the goal is to reproduce the published tables. The seed 42 is a package default, not a recovered original seed.

## 4. Configure the models and method

Edit `configs/default.yaml`. The default operational settings include:

- `K=6` K-means concepts;
- relative support threshold `delta=0.02`;
- segmentation box IoU threshold `0.5`;
- Sobol noise threshold `0.06`;
- `N_base=64`, no second-order indices, yielding `64*(6+2)=512` evaluations;
- binary threshold `0.5`;
- heatmap blend `alpha=0.4`;
- 20 insertion/deletion steps;
- batch size 64 for YOLO and 16 for Faster R-CNN/DETR;
- default seed 42 and Gaussian blur sigma 11.0 where the manuscript did not specify the original logged values.

`feature_layer_index` is configurable for each Ultralytics detector. The supplied `-2` is an initial default; confirm it against the exact model/checkpoint architecture used in the experiment. DETR uses the encoder's final spatial token representation, while Faster R-CNN uses the highest-resolution FPN feature map.

Model weights are downloaded by their respective libraries on first use. For archival reproducibility, record the exact checkpoint file, version, SHA-256 checksum, library version, input resolution, and device in your experiment log.

## 5. Run the proposed explanation method

Example with YOLOv8n and the auxiliary segmentation model:

```bash
python scripts/run_explain.py \
  --config configs/default.yaml \
  --manifest data/processed/faithfulness_1500.csv \
  --detector yolo_v8n \
  --segmenter \
  --output outputs/yolov8n_explanations
```

For Otsu fallback on all samples (no segmenter loaded), omit `--segmenter`. The output directory contains one subfolder per sample:

```text
outputs/yolov8n_explanations/<sample_id>/
├── explanation.npz       # concept maps, instance mask, Sobol scores, heatmap
├── overlay.png           # blended heatmap
├── winning_crop.png      # crop of the highest-ranked concept
└── result.json            # scores, configuration and timing metadata
```

Repeat with `--detector yolo_v5s`, `faster_rcnn`, and `detr` for detector compatibility experiments. If you need text generation, configure `vlm.provider` as `openai` or `llava`, then run with `--generate-text`. Hosted VLM usage requires your own API credentials and may incur charges. A current API model name is not necessarily the same archived GPT-4V endpoint used in the original study; record the exact model identifier and date.

### Hosted vision-language model

```bash
export OPENAI_API_KEY="your-own-key"
python scripts/run_explain.py --manifest data/processed/vlm_700.csv \
  --detector yolo_v8n --segmenter --generate-text --vlm-provider openai
```

The code does not store API keys. Do not commit `.env` or credentials.

### Local LLaVA-1.5

Set `vlm.provider: llava` and `vlm.model: llava-hf/llava-1.5-7b-hf` in the YAML, then use `--generate-text --vlm-provider llava`. Local inference requires sufficient GPU memory and a compatible Transformers version.

## 6. Faithfulness and localization evaluation

After generating explanation artifacts:

```bash
python scripts/evaluate_faithfulness.py \
  --config configs/default.yaml \
  --manifest data/processed/faithfulness_1500.csv \
  --detector yolo_v8n \
  --explanations outputs/yolov8n_explanations \
  --output outputs/yolov8n_faithfulness.csv
```

Insertion starts from the Gaussian-blurred image and reveals pixels in descending heatmap order. Deletion starts from the original image and replaces pixels in the same order with the blurred baseline. AUC is trapezoidal over 21 points (0 to 1, 20 intervals). Localization IoU is computed only when `gt_mask_path` is present. The threshold `0.5` is an explicit operational default; match it to the original annotation protocol before comparing with the reported mIoU.

## 7. VLM hallucination / relational / OCR evaluation

VLM outputs need adjudicated ground-truth labels. The repository does not invent annotations or infer hallucination from text automatically. Create a CSV with one row per image-query pair and VLM setup:

```text
sample_id,dataset,vlm_setup,object_hallucination,relational_error,ocr_error
```

Each error column is binary `0` or `1`. Run:

```bash
python scripts/evaluate_vlm_annotations.py \
  --csv data/annotations/vlm_adjudication.csv \
  --output-dir outputs/vlm_eval
```

This produces dataset-level and overall counts/rates plus macro-averages. Keep the annotator guidelines, adjudication process, and raw generated VLM text with the dataset release.

## 8. Detector compatibility and latency

Benchmark one detector at a time, using the same image/target and hardware protocol:

```bash
python scripts/run_latency.py --manifest data/processed/latency_targets.csv \
  --detector yolo_v8n --segmenter --warmup 5 --runs 40 \
  --output outputs/latency_yolov8n.csv
```

Run all four detectors:

```bash
bash scripts/benchmark_detectors.sh data/processed/latency_targets.csv
```

The timing records exclude target-detection latency (reported separately) and VLM generation. Report the sample, GPU, CUDA/PyTorch versions, warm-up count, run count, batch size, mean, standard deviation, and whether segmenter time is included. The paper's revised Table XI lists the reported stage values; this code remeasures them and does not hard-code them as runtime outputs.

## 9. K sweep and ablations

```bash
python scripts/run_k_sweep.py \
  --manifest data/processed/k_sweep_subset.csv \
  --detector yolo_v8n --segmenter --max-samples 50 \
  --output outputs/k_sweep.csv
```

The script evaluates `K={2,4,6,8,10}` with the same detector and target set. For an exact ablation, keep the sample IDs, segmentation masks, random seed, blur baseline, and evaluation settings fixed across all K values.

## 10. Baselines

A D-RISE-style random-mask implementation is provided:

```bash
python scripts/run_drise_baseline.py --manifest data/processed/faithfulness_1500.csv \
  --detector yolo_v8n --n-masks 1000 --output outputs/drise
```

`nmf_concepts` in `cdme.baselines` is a CRAFT-inspired NMF concept-map utility. It is not the official CRAFT implementation. The repository does not claim exact ODAM, official CRAFT, Cross-Modal, RAG-XAI, or VideoLLaMB reproduction without their original code, weights, prompts, and evaluation settings. For publication-grade baseline comparison, integrate the official repositories and export each baseline's heatmap to the same per-sample NPZ schema before running the common metric code.

## 11. Human evaluation

Supply participant-level long-form data following `data/HUMAN_STUDY_SCHEMA.md`. Run:

```bash
python scripts/analyze_human_study.py \
  --csv data/annotations/human_study_long.csv \
  --output outputs/human_study
```

The script counts preferences by unique participant/trial, averages repeated ratings within participant × method, and performs Friedman/Wilcoxon tests only on participant-level summaries with complete method coverage. Holm adjustment is applied to the paired post-hoc comparisons. Krippendorff's nominal alpha is computed when the optional package is installed and enough raw preference data are present. Do not reconstruct participant-level responses from aggregate means, SDs, or the 500-vote table.

## 12. Robustness conditions

`cdme.robustness.degrade_image` implements:

- Gaussian blur with sigma 1.5;
- salt-and-pepper corruption at 5% of spatial pixels;
- darkening by multiplying intensity by 0.35.

These are explicit code defaults. Verify the exact original darkening and noise-generation protocol before comparing to the manuscript's robustness table. Compare clean/degraded heatmaps using SSIM and record detector confidence separately.

## 13. Unit tests and smoke test

```bash
pytest -q
```

The tests check the 512-row Saltelli budget, K-means concept map dimensions, relative-support masking, zero-variance Sobol behavior, localization IoU, and an end-to-end synthetic detector smoke test. Passing tests validates the implementation mechanics; it does not validate the paper's experimental claims.

## 14. Scientific interpretation

The paper uses “causal” in the restricted sense of perturbation-based sensitivity attribution. Sobol indices quantify response variance under the selected binary concept design and Gaussian-blur replacement distribution; they do not establish structural causal effects. The segmentation mask constrains the spatial analysis region, while the detector response—not the segmenter output—is used to estimate Sobol scores.

### Export format for official baseline maps

To evaluate a heatmap produced by an official ODAM/CRAFT/Cross-Modal implementation with the same metric code, create `outputs/<baseline>/<sample_id>/explanation.npz` containing a 2-D float array named `heatmap` at the original image resolution. Then pass that directory to `scripts/evaluate_faithfulness.py --explanations ...`. Preserve each baseline's official preprocessing, target-selection, and map normalization; do not silently substitute the D-RISE-style or NMF/CRAFT-inspired utilities for official methods.
