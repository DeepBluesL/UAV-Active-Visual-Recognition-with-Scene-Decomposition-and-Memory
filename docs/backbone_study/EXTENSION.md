# Exploratory follow-up after the first four-family results

14 December 2026. The main comparison, unrestricted clean results and clean equal-weight sum have been inspected. The new checks below reuse these scenes. They cannot establish an independent replication.

## Candidate width

Keep the original active18 paths and all downstream training scenes. Compare the historical ResNet50 target with each new target under common training. At each k from 1 to 5, form the union of the top k predictions of each distinct visible visit, breaking exact ties by class index. Rank the union with identical mean verifier logits. Measure support size, true-class coverage, rescues, harms, terminal accuracy and paired change from k = 1 and k = 5. A gain from k = 1 to k = 5 may be recoverable with a much smaller expansion. Test all four native verifiers and retain the same trained models throughout.

## Can a learned reliability rule beat the simple five-way sum?

A first pass found that the gain from allowing all labels depended on the upstream classifier. An equal log-score sum was particularly competitive with a common-recipe Swin-T target and ConvNeXt verifier. Use this pair and the historical target with the same verifier as two *retrospective* examples. Keep every common-recipe target and verifier in the tables, including the failed upstream DINOv2 recipe. Compare the mean upstream probability, mean log probability, mean verifier logits, their equal log-score sum, a constant weight selected for training accuracy, a constant logistic correction, and adaptive weights. Compare a score-based rule with and without an explicit measure of disagreement, and with an additional image sharpness input.

For each verifier and X fold, use only existing source ResNet18 predictions (seeds 42–44 combined) on permitted training stripes. Use the same clean ridge features with nested, held-background scores and temperatures as the primary study. Train on all eligible individual visible views at 128, 32 and 8, without using a trajectory, mask indicator, classifier identity, position, label identity or test-set calibration. Select the fixed multiplier on the prior grid by five-way training accuracy. For logistic fits use the disagreements on which exactly one top label is correct. Predict whether the verifier wins, with the log ratio of the two margins as offset, and the prior 0.005 quadratic penalty. No target-side tuning.

For each observation let u be the upstream log probabilities and v the verifier logits. The correction r is a positive verifier-to-upstream weight ratio. Use (u + r v) / (1 + r) and average these vectors over distinct visible visits. The learned rules use r = 1 on agreement. The fixed rule uses the same r on every view. The output can include a label that neither branch ranked first. The training surrogate and the five-class terminal decision differ. Report clean and masked results against the equal sum and the selected constant, plus a severe 8-pixel detail control. Keep the interventions on the verifier side only.

Check the principal non-Hatchback population. Also evaluate hard all, simple all, simple non-Hatchback and alternative movement paths as controls. Treat results and comparisons after inspecting this note as hypothesis generation. No changes to any trained controller or to the two-label primary outcome are permitted in this analysis.
