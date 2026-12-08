# BeachGuard: Detecting Swimmers at Risk in Open Water

*Synthetic data augmentation for lifeguard-view images — GenAI course project, HIT*

## Overview

BeachGuard detects people in the water from a single image taken by a fixed
lifeguard-view camera and classifies each person's visible state. The output
is a cue for the lifeguard to review, not a diagnosis.

## Classes

| Class | Visual definition |
|---|---|
| **Swimmer** | Normal activity: horizontal or controlled body position, visible swimming stroke |
| **Active distress** | Struggling at the surface: vertical body, head low at the waterline or tilted back, arms pressing down at the sides or waving for help, no effective stroke |
| **Passive** | Face-down and motionless at the surface |

**Out of scope:** fully submerged people, behavior over time (single images, not
video), and the cause of distress.

## Research question

Does synthetic training data improve at-risk detection on real beach images?

| Run | Training setup |
|---|---|
| A | Existing pretrained baseline |
| B | Fine-tune on real data |
| C | Fine-tune on real + synthetic data |

All runs are evaluated on the same real, manually labeled test set.
Primary measure: recall on the at-risk classes, reported with precision and
false positives per image; additional measure: mAP@0.5.

## Synthetic data

Generated with SDXL + ControlNet (depth for camera geometry, OpenPose for body
poses): beach background → controlled people and poses → varied sea conditions.
Seeds, prompts, masks and YOLO labels are kept for reproducibility.

## Repository contents

- `drowning_synth.ipynb` – early synthetic data generation pipeline (Colab, T4 GPU)
- `notebooks/02_people_v7c.ipynb` – full-image people generation (v7c, Kaggle)
- `notebooks/02_people_v8.ipynb` – full-image people generation, crawl swimmers via `blob_init` (v8, Kaggle)
- `notebooks/02_people_v9.ipynb` – v8 + distress poses with the `prompt_solid` prompt/negative from lab 05 (v9)
- `notebooks/02_people_v10.ipynb` – v9 + waving gets the same opaque prompt/negative (v10)
- `notebooks/03_review_build_dataset.ipynb` – review flagged people, remove bad ones (restore background), split by background, write the YOLO dataset zip (CPU)
- `notebooks/04_swimmers_crawl_methods.ipynb` – crawl-swimmer lab, 5 methods (swim_v1)
- `notebooks/04_swimmers_crawl_v2.ipynb` – crawl-swimmer lab, `prompt_head` vs `blob_init` (swim_v2)
- `notebooks/05_distress_ghost_lab.ipynb` – distress lab: which generation setting causes "ghost" (translucent) people (dis_v1)
- `results/swimlab/` – per-trial CSVs and comparison sheets for swim_v1 / swim_v2
- `docs/swimlab_conclusions.md` – crawl-swimmer lab conclusions
- `docs/distress_lab_conclusions.md` – distress "ghost" lab conclusions
- `docs/pipeline_v10_dataset_conclusions.md` – v10 pilot, ds_v1 dataset check, decisions and production plan
- Generated images and model weights are not stored in this repo.

## Status

Synthetic generation pipeline ready for production (02 v10 + 03 dataset builder).
Crawl swimmers via `blob_init` (lab 04); distress and waving via an "opaque" prompt (lab 05).
Next: production batches on Kaggle; real labeled beach images (dev/test) still to be collected.
