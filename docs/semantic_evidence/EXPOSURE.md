# Post hoc factorial test of occlusion exposure

The frozen primary result on the center/corners mean was 82.051% for SVC versus 82.121% for its nested base and 82.289% for unit fusion. Test whether the gap is mainly due to the fusion rule not having seen masked images. Do not replace the original run.

Keep the same classifier probabilities, paths, gates, clean ridge heads, cross-fit groups, regularization and feature definitions. Only augment the training inputs to the fusion model. For each visible allowed training crop generate one 48 by 80 and one 80 by 48 mask (23.4375% area), at locations sampled uniformly by a fixed RNG independent of predictions and labels. Use normalized zero as in RQ4. No training mask has a test mask shape. Append the two conditions to the three original levels, one example per pairing for each condition, using the existing nested temperature. Refit the nested base and all seven feature extensions on this common population.

Compare the change from exposure in each rule, the change from new features at the same exposure, their paired interaction, and comparisons to unit fusion. Report center, corners, the strip stress test, clean and detail. Keep held test tasks separate from training. An improvement over the previous model is insufficient if the equally trained control is just as effective. No adaptation on target outputs or held test labels.
