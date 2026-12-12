# UEVAVD single-frame evaluation with held-out regions

Local analysis plan, 2026-12-10. Written before training the new models. Both historical test splits and the original seven-number geometry probe have been inspected. This is an exploratory rerun with stricter separation. No blind test or unseen-vehicle inference is available from these files.

## Data separation

Keep the original simple and hard scenes as test only. Quarantine every training scene in a connected component containing a test scene. Edges are (1) median border-block RGB RMS below 10 over 605 aligned views or (2) a pair from the existing cross-partition near-duplicate audit with whole-image or resized-crop RGB RMS at most 5. Use all audited edges among scenes 1–150, ignoring split 00 and unannotated aliases. Conservatively include even an isolated similar pair. Do not choose thresholds according to model results. Pin the source annotations, PNG bytes and the graph. Never fit on the old test scenes, even in reference runs.

Within each test scene, leave out the three contiguous thirds of the ordered X coordinates (4, 4 and 3 columns). Also exclude the next 10 m column on both sides where available. Apply exactly the same excluded coordinates to all five classes of train_605 and all scene-level fits. Repeat along Y as a sensitivity check. Each test frame is scored once per axis and seed. The matched-count control for X uses the same test frames, drawing without replacement from all positions of each eligible training scene and each train_605 class, matching training counts within each. This control intentionally allows familiar coordinates. No checkpoint or hyperparameter selection by validation or test results. No historical UEVAVD-trained checkpoint, cached logits or test-fitted normalizer.

## Models and evaluation

Seeds 42, 43 and 44 for X. Run Y and the matched-count controls with seed 42 and compare with the corresponding X seed. Use the original ImageNet ResNet18 initialization, fixed RGB normalization and 128-square bilinear inputs. Fine-tune on the allowed train_605 images for eight epochs, then use that same fold-specific initialization for three independent four-epoch fits on allowed visible scene images. Use AdamW, label smoothing 0.03, cosine learning rate schedule, weight decay 0.0001, initial learning rates 0.0003 upstream and 0.0001 downstream. Use the last epoch only. Apply moderate brightness and contrast augmentation. Keep scene fit examples in the same order across the three image models for a given repeat.

1. Original bbox crop RGB, no explicit coordinates.
2. The same crop classifier with training views drawn uniformly from clean, ±2 or ±4 pixel corner perturbations. Invalid perturbed training boxes fall back to their original crop.
3. The entire published 256-square frame with no box or coordinate input. It still benefits from the dataset's target-centering convention and crop-based upstream initialization.
4. A 64-tree ExtraTrees classifier using only the four box corners and three view coordinates, trained on the same eligible visible scene frames. Include position alone as a negative control. Fit a second geometry model on a fixed clean/noisy mixture for robustness comparisons.
5. Equal-weight probability average of the clean image and geometry classifiers. A secondary average uses their noise-trained versions. Weights are fixed and uncalibrated.

Score on clean data and independently perturbed corner coordinates with discrete uniform errors from −2 to +2 or −4 to +4 pixels. Recompute the RGB crop and numerical coordinates together. The full-frame image is unchanged. For the clean fusion also vary each channel in isolation to separate the effects of crop movement and explicit coordinate error. Treat an unusable crop or box as a missing prediction for that stream. Count every originally invisible observation as wrong in the all-start score, including for the full-frame control. Report originally visible-frame results separately. Synthetic jitter does not model a real tracker.

## Analysis

Primary contrast is clean fusion minus geometry on the hard split with buffered X holdout, in percentage points across all starts averaged over the three paired seeds. Report all directions of effect. Resample entire test background components with replacement 10,000 times, keeping the seeds paired and each scene's full view grid together. This describes sensitivity to the observed scene mix. Include rescue/harm counts, scene and class results, a matched-count comparison, clean versus perturbed performance, and per-seed counts. Do not select a winning checkpoint or revise the primary contrast after seeing outcomes. A difference from the historical geometric probe also reflects the changed training scenes. No claim about the internals of the historical policy follows from this single-frame experiment.
