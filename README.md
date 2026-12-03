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

- `drowning_synth.ipynb` – synthetic data generation pipeline (run on Colab, T4 GPU)
- `notebooks/02_people_v7c.ipynb` – adds swimmers and people in distress to beach
  backgrounds with SDXL + ControlNet-OpenPose, verifies every person with YOLO-pose and
  SAM, and writes YOLO labels (run on Kaggle, T4 GPU). Documentation:
  [`docs/people_v7c.md`](docs/people_v7c.md)
- Generated images are stored outside this repo (Google Drive / Kaggle outputs).

## Status

Synthetic data generation in progress. The people-generation notebook (v7c) produces
images with a fixed mix of swimmers and people in distress; in the latest pilot
(7 images × 7 people) 46 of 49 people passed verification. It currently generates two
classes (swimmer, active distress); the passive class is not generated yet.
No detection results yet.
