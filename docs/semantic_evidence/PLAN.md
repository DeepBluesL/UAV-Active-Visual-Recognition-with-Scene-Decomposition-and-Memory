# Does candidate-specific support transfer under occlusion?

Exploratory continuation of RQ4 on the same UEVAVD buffered X split. Previous center/corners, five-size, joint fusion and sharpness results are known. Write this local plan before scoring new models. Use no new test labels for fitting or weight selection.

## Main contrast

At the same starts compare an extended positive-weight gate with the previous nested-calibration joint model on the average of center and corner masks. Primary setting: hard excluding true Hatchback, active18 paths, 18 to 50 transfer, all permitted training scenes. Demand positive target-seed means and a positive 95% interval to call an improvement stable in this study. Also compare against adding the two margins with unit coefficient. Separately examine center, corners, the original unmodified crop, five resolutions, and a new test of four equal-area strips (top, bottom, left, right, each 32 of 128 pixels). No mask training. Repeat on simple, five classes, downstream training exclusion, alternative paths and reverse transfer.

## Controlled additions

Keep the frozen gate, clean ridge head, encoder, proposals and prior topology. Use the archived held-background gate predictions and nested clean temperatures. Fit on the same 128, 32 and 8 sizes only. The gate and verifier are fit without the row's entire background fold. Cross-fit the temperature inside the other folds. Same logistic offset and penalty, training on informative disagreements only. Use all eight subsets of three feature blocks beyond the original joint model.

* S: spatial evidence for the proposed class contrast from the final 4 by 4 feature map of the same crop encoder. Describe agreement with the verifier, spatial spread and center versus periphery. Check the uncompressed spatial average against the original logits. Store quantized residuals only for spatial diagnostics. This is a proxy for candidate support, not a vehicle part annotation.
* V: agreement of the two separate verifier predictions, including both views' support against non-candidate classes and asymmetry between more and less detailed views.
* C: check the rival proposal using each upstream probability vector, including relative odds, rival rank and whether those signals agree with the verifier. Compare to a simple two-view log-probability vote over the same two candidates. No raw class indices or corruption indicators as inputs.

Also check whether swapping spatial features to a non-candidate contrast affects selection and whether spatial support is informative beyond raw scores. At the first supported, informative conflict, compare direct decisions, count available rescues and harms and distinguish cases where the two verifier views contradict each other. Probe one-sided center occlusion on this same first conflict by alternating which of its two frames is masked, with the pre-conflict memory fixed. No change to earlier views, classifier outputs, acquisition or target visibility. Test labels only determine evaluation subsets and outcomes.

## Statistics and limitations

Replay each rule recursively, including agreement updates and missing/repeat overrides. Grouped bootstrap of 19 background components (main), 10,000 draws. Preserve all conditions and seed pairs in each resample. Weight the three source seeds and interventions equally per target start. Report 42/43/44 target means, 3 by 3 sign counts, and counts of changed decisions. No multiplicity correction for secondary analyses. One simulated vehicle per class, previously inspected scenes and verifier-only corruptions limit claims. A positive multiplier cannot repair errors where both branches already agree.
