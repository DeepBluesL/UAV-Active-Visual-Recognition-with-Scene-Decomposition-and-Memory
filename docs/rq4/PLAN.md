# RQ4. When does the gate help a visual verifier?

Exploratory follow-up on the previously inspected UEVAVD buffered X split. This local plan precedes the new intervention runs. The original 128-pixel and full-frame/SAM results are known. No novel test set or universal reliability threshold is claimed.

## Controlled intervention

Freeze paths, target predictions, candidate sets, source sorted gates and the class-balanced ridge heads learned on clean crops. Alter only the verifier's 128-pixel crop by average pooling to side lengths 128 (identity), 64, 32, 16 and 8, followed by bilinear resizing to 128. Use the same boxes, frozen ImageNet ResNet50, 2048 features and fitted head throughout. This reduces spatial detail. It can also change error correlations, margins and calibration. Report observed verifier quality rather than assuming monotonic degradation.

Keep the original training protocol in each spatial fold. Before evaluating any held scene, fit inverse temperatures separately for each resolution using the same four groups of out-of-fold predictions on training scenes. Each inner model is fitted on clean images only. Retain the clean temperature as a second control. Also scale clean verification logits by 0.25, 0.5, 1, 2 or 4 without changing their ranking. Use training labels only for fitting. Fixed fusion coefficient 1. Reuse the frozen upstream classifiers and controllers in the downstream Hatchback exclusion.

## Matched endpoints

On every history compare (G) sorted gate alone, (V) verification sign alone at supported disagreements and (F) the sum of the two margins. All three share the gate for same-label updates and unsupported candidates. Replay the original latest-on-agreement visual baseline separately. Keep the missing-frame, first-visible and repeat overrides. Include cached raw/SAM scores as a reference. Match the clean legacy actions against the earlier archive. Score complete trajectories and restrict an additional paired test to the first supported conflict with a correct candidate, fixing the pre-conflict memory. Count rescues and harms for the endpoints.

Primary condition is hard excluding true Hatchback, active18 paths, 18 to 50 transfer, all training scenes, calibrated scores. Primary contrast is (F−V) at 16 minus (F−V) at 128, in percentage points on all starts. Report both F−V and F−G so a gain over a degraded verifier alone is not taken as evidence of complementarity. Repeat on simple, reverse transfer, active50 paths, vertical sweep, all five classes and downstream training without Hatchback. Report all resolutions regardless of sign. No test-set weight or threshold selection.

Use seeds 42/43/44 in the full 3 by 3 grid. Average source correctness within each target start without voting. Resample whole background components jointly across seeds, starts and interventions using the existing 10,000-draw paired bootstrap. Report target-seed effects, positive pairs and 95% percentile intervals. Within-study stability requires all three target-seed means above zero and a strictly positive interval. Secondary results are descriptive, with no multiplicity correction. Repeated starts, a single vehicle per class and the already examined splits limit external inference.
