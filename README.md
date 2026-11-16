# GenAI Project – Synthetic Drowning Detection Test Set

Synthetic test images of swimmers and drowning people at a Mediterranean beach,
seen from a camera on a lifeguard tower roof. Generated with SDXL + ControlNet
(depth for camera geometry, OpenPose for body poses), used to evaluate a
pool-trained drowning detector on sea conditions.

- `notebooks/drowning_synth.ipynb` – full pipeline (run on Colab, T4 GPU)
- Generated images are stored in Google Drive, not in this repo.
