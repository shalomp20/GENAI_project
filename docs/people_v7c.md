# Adding swimmers to beach backgrounds – `02_people_v7c.ipynb`

This notebook takes empty beach backgrounds (output of the backgrounds notebook) and
inpaints people into the water with SDXL + ControlNet-OpenPose. Every person is checked
automatically before it is kept, so each YOLO label describes a person that was actually
generated.

Runs on Kaggle (GPU T4 ×2, **Internet on**). The CPU cells (setup, geometry, skeletons,
placement preview) also run on a laptop.

## Classes and poses

| Class (YOLO id) | Pose key | What it looks like |
|---|---|---|
| `swimmer` (0) | `crawl` | Horizontal body, stroke; generated **without** a skeleton (ControlNet weight 0) |
| `swimmer` (0) | `standing`, `treading` | Upright, no raised arms |
| `swimmer` (0) | `waving` | One arm up, **shoulders above** the water |
| `distress` (1) | `distress_1arm`, `distress_2arms` | Upright, **shoulders at/below** the waterline, arm(s) above the head |

The border between `waving` and distress is the shoulder height relative to the water.
Silent (instinctive) drowning looks like `treading` and is labeled `swimmer`: a stated
limitation. The *passive* class from the proposal is not generated yet.

## Pipeline

1. **Scale first, distance second.** Each person gets a scale bin in pixels per metre
   (S 30–45, M 45–65, L 65–95 px/m, anchored to the DORI standard). The distance in metres
   is derived from px/m and the background's camera model.
2. **Stratified sampling:** bin → class → pose, so scale does not predict class.
3. **Skeleton in metres** (average body proportions), projected through the camera model.
   Whatever is below the person's waterline is not drawn.
4. **Placement rules:** at least 5 m from the measured waterline; not on another person;
   foam (relative to the water brightness in the same image) allowed up to 30% of the
   context – but a person in foam **must show a face** to YOLO (otherwise SDXL tends to
   draw a lone arm).
5. **Fixed-fill crop:** the person fills ~45% of the 1024 px inpainting crop at every
   distance.
6. **Generate → verify → retry.** YOLO-pose and SAM check every attempt:
   - a person is found inside the inpainting ellipse (second pass on a 1024 px zoom of the
     ellipse for small people);
   - the pose matches the label (wrist above head, shoulders vs. waterline);
   - the SAM mask covers the head/hand where the skeleton put them;
   - `box_mask`: the mask is not a filled rectangle ("sticker");
   - `low_contrast`: the person differs from the surrounding water (median-based);
   - `too_small_rel`: the person is not much smaller than the planned size for that
     distance.
   After `no_person` / `no_mask` / `low_contrast`, the next attempt moves the person to
   another column **at the same distance** (same bin, class, pose and size). A person that
   fails every attempt is left out.
7. **Paste only the person** (SAM mask, slightly dilated and feathered), so the water around
   it stays the original background.
8. Far-to-near drawing order.

## Key settings (cell 0)

| Setting | Value | Meaning |
|---|---|---|
| `VERSION` | `'v7c'` | Output name: `people_pose_v7c.zip`, `persons_pose_v7c.csv`, `rejects_pose_v7c.csv` |
| `N_IMAGES_TOTAL` | `7` | Cumulative target; a rerun continues where it stopped |
| `COMPOSITION` | `['crawl']*3 + ['distress']*3 + ['waving']` | Exact people per image. `'distress'` / `'swimmer'` draw a pose from the class. `None` = random count (1..`MAX_PEOPLE`) |
| `COMP_MIN_TRIES` | `4` | Attempts per person in composition mode |
| `FOAM_MAX` / `FOAM_FACE` | `0.30` / `0.05` | Max foam in context / foam level that requires a face |
| `CONTRAST_MIN` | `12` | Minimum person-vs-water contrast |
| `MASK_FILL_MAX` | `0.88` | Mask fill above this = rectangular sticker |
| `SIZE_RATIO_MIN` | `0.50` (crawl `0.40`) | Generated / planned size (long side) |
| `SKIN_MIN` | `0` (off) | See history below |
| `PASTE_DILATE_M` | `0.03` | Mask dilation when pasting (metres) |

## Outputs

- `images/`, `labels/` (YOLO format), `review/` (image + zoomed strip of every person),
  `rejects/` (every failed attempt, file name ends with the reason) – inside the zip.
- `persons_*.csv` – one row per accepted person, including the verification metrics
  (`contrast`, `mask_fill`, `size_ratio`, `foam_frac`, `moves`, `zoom`) for calibrating
  the thresholds. `rejects_*.csv` – people that never made it in.
- Generated images are not stored in this repository.

## Version history (12-image pilots unless noted)

| Version | Problem found | Change |
|---|---|---|
| v2–v4 | Lone arms, swimmers on wet sand, people in breaking foam | Higher head in skeleton, head/hand coverage checks, min distance from waterline, foam filter, per-pose ControlNet weight (crawl without skeleton) |
| v5 | Fixed foam threshold missed sunset foam; "halo" of different water; transparent "ghost" accepted | v6: relative foam, paste the person only, contrast check |
| v6 | ~5/16 rejects were good people; retries repeated a bad location; sticker, tiny person and bluish bodies accepted | v7: relocate on retry, YOLO matched by ellipse + zoom pass, median contrast, `box_mask`, `too_small_rel`, foam allowed with face |
| v7 | New `no_skin` check rejected ~10/11 good people (blue light renders skin grey-blue; no threshold separates them from ghosts) | Check turned off: 19 → 23 people accepted with the same seeds |
| v7 rerun | ~Half the people wore shirts; light rim around some people | Clothing terms in the negative prompt, smaller paste dilation |
| **v7c** (7 images × 7 people) | **46/49 people accepted.** Distress and crawl look right. ~2–4 false accepts (orange blob in a wave, cap without body); ~4/28 false rejects, both `low_contrast` rejects were good people | Next: calibrate `CONTRAST_MIN` from the CSV, mark false accepts in review |

Measured cost: about 50 GPU minutes for 49 people (v7c).
