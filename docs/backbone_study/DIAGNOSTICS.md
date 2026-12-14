# Additional controls for the decision space

Local note, 14 December 2026. These analyses complement the original terminal comparisons. They are exploratory. The original path lengths, proposal coverage and historical classifier scores are known. We have not used the new four-family terminal accuracies to specify these checks.

## More classes or more views?

On the active18 paths with the original ResNet50 proposals, score every native verifier in the all-training regime. Compare unrestricted five-way mean logits with (i) the same scores restricted to proposals, (ii) the first distinct visible verifier, (iii) the last distinct visible verifier, and (iv) the mean over the identical path with the last distinct view omitted. Control (iv) falls back to the only visible view on singleton paths. The first visible observation can occur after moving. Report the initial verifier separately, including initially invisible starts. Attribute the difference from the initial view to first obtaining any evidence and to further accumulation. Check that singleton paths cannot improve by averaging. Include clean, pooled masks, each mask separately, and clean through 8-pixel detail levels. Stratify hard non-Hatchback paths by visit count and by whether the original proposals ever disagreed. Evaluate active50 and vertical trajectories as sensitivity analyses. Counts use the three matched path seeds. No source gate is used for this analysis.

## Effects of training the upstream model

Compare the split-rate and isolated-linear recipes with common fine-tuning within each family. Keep the historical trajectories fixed. Measure paired changes in initial, latest, mean probability, transferred gate, clean unit decision with the same-family verifier, and visited top-1 coverage. The frozen linear model is deterministic per fold. Its repeated predictions pair to different paths. Separate gains on paths where both target versions had a correct candidate from gains due to newly covered paths and losses due to dropped coverage. Report first conflicts with the same time and proposed labels, and the subset with the same retained old evidence view. Use only the hard non-Hatchback target population for this diagnostic.

None of these analyses changes the primary endpoint, identifies a causal policy effect or provides a new holdout.
