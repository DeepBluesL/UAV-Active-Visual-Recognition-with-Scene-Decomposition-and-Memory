# Paired evidence selection after classifier replacement

Local analysis plan, 2026-12-12. This is an exploratory follow-up. Historical end points, cross-trained gates and previous three-seed agreement summaries are known. The plan is local and has no external registration. All original results and training code stay frozen.

## Population

Use the existing three buffered X folds for each seed 42, 43 and 44, 82 training scenes and 50 previously inspected scenes. Hard on archived controller 18 paths is primary. Repeat on controller 50 paths and the fixed vertical sweep, with simple as a second sensitivity analysis. Never change a path in response to a newly evaluated readout. Within each test classifier hold each probability and observed frame fixed across gates. Retain empty starts and immediate stops in end-to-end accuracy. Report pooled counts, seed variation and 10,000 paired resamples of background components within split, preserving all seeds. No selection of methods using held-out results.

## Conflict identity

At the first new visible view that disagrees with any prior visible view, all prior visible labels agree. Record the time, first visible label, incoming label and whether the deployed matched gate keeps memory. Split common conflicts into different times, same time but different ordered labels, and identical time and ordered labels. Report the complete 5 by 5 counts, both exclusive groups, and the actual first decision in each cohort. Shared labels need not imply the same held frame. For a controlled decision, always pair the first visible frame with the first conflicting frame. Check how often the deployed old frame differs from this anchor.

## Where supervision enters

Keep training scores fixed to ResNet50 and generate the two correctness targets using either classifier on paired training histories. Assign each row to C if both candidate scores are nonempty and their top labels under ResNet50 differ, and R otherwise. The old training candidate can be an aggregate. Cross which target source is used in C and R, reproducing both original endpoints. Include a placebo that transfers the same number of changed target rows within each of the 16 possible transitions between two-bit correctness vectors, selected randomly with a fixed seed per fold. This is one matched placebo, not a permutation test. Record actual counts, including overlap with C.

Primary outcome is change in retaining the old prediction when the incoming class is Pickup on ResNet50 test conflicts. Report both replacement orders averaged, individual seeds and group intervals. Include the fixed-anchor decision, all other incoming labels, agreement with the veto rule, and final accuracy. Preserve order, features, initialization, actions and optimization schedule. All new fits finish before paired test evaluation.

## Class dependence and transfer

1. On fixed anchors permute the five coordinates of both probability vectors together through all 120 permutations, keeping the images, relative score sets and class correspondence unchanged. For each class k measure the difference in retention when the new top score occupies channel k versus when the old top score occupies it (24 assignments each). The sign is positive for avoidance. Inspect all five channels. Cross the four existing score/target training sources. This is a synthetic input sensitivity probe. It can violate image–score consistency and gives no counterfactual recognition accuracy.
2. Test both source classifiers' matched gates on both test classifiers. Compare two additional controls trained with the same histories and correctness targets. Sort the two probability vectors independently, or sort class columns jointly by descending old score and then descending new score to preserve class correspondence. The latter is invariant to a simultaneous class permutation. Image features remain informative. Evaluate on natural inputs, report all-start accuracy and agreement. No claim of an unseen classifier family.
3. For a movement control use only the first move chosen by controller 18. At the same start enumerate all other legal directions with exactly the same distance and fold. Require a visible start, visible chosen endpoint and at least one visible alternative. Average the alternatives uniformly within start before pooling. Compare conflict incidence, gate outcomes and accuracy. This conditional replay uses visibility to define a comparison set and is not a deployable policy. Do not interpret it as the value of stopping.

All exploratory contrasts are descriptive. No multiplicity correction, causal claims about aircraft motion, generalization to new assets, or external confirmation.

### Amendment after the training count check

Before inspecting new outcome contrasts, the transition-matched sample contained 32,954 of the 36,428 changed conflict rows. As a weaker matching condition, draw the same number of changed rows per fold without stratifying on the two-bit transition. Retain both controls, report overlap and compare each directly to switching C alone. The unstratified draw also changes the composition of target transitions. Neither control isolates a pure effect of the conflict flag.
