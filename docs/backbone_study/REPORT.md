# When the Conflicts Change

Paired Evaluation of Evidence Selection in Active Vision

UEVAVD research project · Technical report for computer vision faculty · 14 December 2026

## 01. What limits an active recognition system?

A camera can move to reveal a vehicle, yet its decision rule may still prevent the correct answer. We investigate this possibility in an independent implementation of UEVAVD. The project began with motion planning under occlusion. After auditing the data and replaying the same paths with different classifiers, we found that changing the classifier also changes which decisions a gate is asked to make.

The study separates three interventions. We replace the visual model that verifies two proposed labels. We change the classifier that supplies those labels. Finally, we keep the images and verifier scores identical and change which labels the decision rule permits.

### Findings on the fixed paths

| Intervention | Reference | Alternative | Paired change in pp [95% interval] |
| --- | ---: | ---: | ---: |
| ConvNeXt-Tiny vs ResNet50 V2 verifier, masked | 82.66% | 82.83% | +0.17 [−0.05, +0.45] |
| Swin-T vs ResNet50 V2 in both roles, clean | 84.18% | 90.95% | +6.77 [+3.82, +9.78] |
| Allow all five labels, historical proposals | 83.13% | 91.30% | +8.17 [+5.99, +10.43] |
| Same expansion, Swin-T proposals | 91.12% | 91.30% | +0.18 [−2.08, +2.44] |

All four rows use hard scenes excluding true Hatchback, with different interventions. The last two rows use the same clean ConvNeXt-Tiny scores. Changing the upstream classifier makes the candidate restriction far less costly. The first row was the primary comparison, specified before examining these four held-scene results. Its interval includes zero.

### Implications for system design

Combining Swin-T log probabilities and ConvNeXt-Tiny logits over visited crops reached **95.17%** on clean inputs. We identified this pairing after examining the full grid of configurations. Its accuracy fell to **51.06%** when both branches received 16-pixel detail. Training just the verifier head on three detail levels raised the result to **78.99%**. These follow-ups help diagnose failure and guide further tests.

> The data contain one simulated vehicle asset per class. The experiments measure transfer across scenes and viewpoints of those assets. Both historical test panels have been inspected repeatedly. The results remain exploratory.

## 02. The source paper and the dataset

We followed [UEVAVD: A Dataset for Developing UAV’s Eye View Active Object Detection](https://arxiv.org/abs/2411.04348v1) by Xinhua Jiang, Tianpeng Liu, Li Liu, Zhen Liu and Yongxiang Liu, first released in November 2024. A [journal article](https://doi.org/10.1109/LRA.2025.3566604) appeared in IEEE Robotics and Automation Letters in 2025. We used version 1 of the preprint for the reconstruction. The [authors’ dataset repository](https://github.com/Leo000ooo/UEVAVD_dataset) is the distribution reference. Our policy code, experimental controls and later readouts were developed independently.

### What an observation represents

UEVAVD provides simulated aerial views rendered with Unreal Engine and AirSim. A context is a scene containing one target. Each of five vehicle categories has 30 contexts. Target appearance and orientation are controlled. This makes changing the camera pose informative while also creating repeated geometric signatures.

| Quantity | Definition | Count |
| --- | --- | ---: |
| Horizontal position | X and Y from −50 to +50 m at 10 m spacing | 11 × 11 |
| Height | 60 to 100 m, with negative Z in filenames | 5 |
| Views per context | Cartesian product of the three axes | 605 |
| Contextual images | 150 contexts, 605 views each | 90,750 |
| Isolated target images | Separate train_605 set, 605 per category | 3,025 |

The source description starts with 4,096 × 2,160 renders and extracts 256 × 256 regions around the target. Segmentation provides bounding boxes. A zero box means complete occlusion. The classifier receives the visible region resized to 128 × 128. Tracking, detection from a full frame and recovery of a lost track remain outside the evaluated task.

Training and simple scenes use urban terrain. The hard panel also contains woodland. The two names describe the dataset split. Difficulty depends on the model, as some of our later results on simple scenes were lower than on hard scenes. We retain both panels and label them explicitly throughout.

### A consequential ambiguity in Table I

In the preprint, the second hard range extends from 56 through 80 and the final training range starts at 120. A literal reading overlaps other partitions. We reconstructed each consecutive 30-context block as 20 training, five simple and five hard contexts, yielding 100, 25 and 25 disjoint contexts. The five blocks correspond to Hatchback, Pickup, Sportscar, Sedan and SUV. The classifier order swaps Sedan and Sportscar. The [split code](../../strict_views/protocol.py) maps the two orders explicitly.

## 03. Reconstructing the active viewing task

We reconstructed the Multistep Action Prediction (MAP) baseline and the paper’s Inductive Biases Enhanced MAP (IBE-MAP) design. The environment looks up a pre-rendered image after each action. The controller receives the target box, with the true class reserved for training objectives and evaluation. It cannot inspect unvisited images.

![The movement and recognition branches in the project](figures/pipeline.png)

*Figure 1. The paper-inspired controller chooses the next observation. Later experiments replace the decision at the end of a recorded trajectory. The original baseline classified the terminal crop.*

### Actions, stopping and cost

At each step, the agent may move along one of six signed axes by 10, 20, 30 or 40 m, or stop. Invalid moves are masked. The fifth decision can include a move, so an episode can contain six observations. The final crop earns +0.5 for success or −0.5 for failure. An intermediate decision earns −0.1. Every move costs 0.02 per 10 m, and the return discounts later rewards by 0.9. Stopping adds no distance.

The implementation counts success when the target is visible, its correct class ranks first and its probability is strictly above 0.2. This resolves a threshold ambiguity in the paper. The [environment protocol](../../map_baseline/PROTOCOL.md) records the reward timing, invalid actions and implementation choices.

### Where the reconstruction differs

The source method fine-tunes the Segment Anything Model (SAM). The available copy lacked matching pixel masks and the authors’ tuned weights. We used pretrained SAM ViT-B to segment the target vicinity for the policy. We preserved target RGB and simplified its surroundings using locally segmented regions. Every policy shared a frozen, fine-tuned ResNet18 recognizer operating on original target crops. These choices make the experiment a controlled reconstruction. They preclude a claim of numerical replication.

## 04. The first controlled policy comparison

A [small preliminary demo](../../README-DEMO.md) used 27 fixed starts in each of 25 hard scenes. Across 675 starts, stationary recognition achieved 74.96%, random movement 86.07% and the sweep heuristic 89.93%. We then expanded evaluation to all 605 viewpoints per scene and aligned the decision horizon across methods.

### Identifying the roles of scene decomposition and memory

A frozen ImageNet ResNet50 supplies 2,048 visual features, projected to 512. A 32-dimensional box embedding brings the width to 544. The memory conditions use a single 544-unit gated recurrent unit (GRU) followed by a 512-dimensional projection. The policy uses a dueling Double DQN design. MAP uses original images, Memo-MAP adds memory, SAM-MAP uses decomposed images, and IBE-MAP uses both interventions.

| Hard test, 15,125 starts per seed | Success (%) | Discounted return | Travel (m) |
| --- | ---: | ---: | ---: |
| Stationary | 76.89 ± 0.00 | 0.2689 ± 0.0000 | 0.00 ± 0.00 |
| Random | 87.93 ± 0.14 | 0.2278 ± 0.0008 | 24.80 ± 0.14 |
| Sweep | 92.33 ± 0.00 | 0.2584 ± 0.0000 | 30.21 ± 0.00 |
| MAP | 89.11 ± 1.41 | 0.3247 ± 0.0049 | 11.03 ± 1.66 |
| Memo-MAP | 88.96 ± 0.81 | 0.3290 ± 0.0034 | 9.97 ± 1.06 |
| SAM-MAP | 90.14 ± 0.81 | 0.3182 ± 0.0018 | 14.96 ± 0.95 |
| IBE-MAP | 90.54 ± 0.93 | 0.3259 ± 0.0042 | 14.01 ± 1.42 |

*Table 1. Means and sample standard deviations over seeds 42–46. The [five-seed archive](../results/README.md) contains the trajectory and checkpoint audit.*

We requested 300,000 episodes per learned policy and seed with Adam at 0.0001. Parallel completion yielded 6,000,364 episodes. Relative to MAP, IBE-MAP gained 1.43 percentage points (pp), paired 95% t interval [0.29, 2.56], while traveling 2.98 m farther. The return difference was +0.00124 [−0.00372, +0.00619]. Sweep led on success and Memo-MAP on mean return.

### Implementation details supplied by the project

For the feed-forward baseline we used a 100,000-transition replay buffer, batches of 256 and 64 parallel environments. Training began after 2,048 transitions. The target network was copied every 500 gradient steps. Exploration fell linearly from 1 to 0.05 over the first 70% of episodes. We used smooth L1 loss and clipped the gradient norm at 10. These hyperparameters fill implementation gaps in the reference description.

## 05. Separating motion from the final decision

The policy comparison raised a measurement problem. A policy can encounter a useful image and leave it before stopping. Counting only the last frame confounds finding evidence with retaining it. We therefore recorded the path once and let several decision rules use exactly the same observations.

### Two changes to the research question

First, a [single-seed end-to-end check](../e2e_map_reference/README.md) evaluated whether policy features should remain frozen. With seed 42, matched BF16 MAP runs reached 90.02% with the frozen encoder and 91.99% after updating the encoder. The respective returns were 0.3253 and 0.3562. This comparison covered MAP alone. It provides little information on seed variation or interaction with SAM and the GRU.

Second, the [budgeted evidence study](../active_evidence/report.md) introduced a controller that estimates the value of a move and a gate that can retain a previous observation. The total distance caps were 0, 10, 20, 40 and 60 m. The 40 m condition allows up to five moves subject to a cumulative budget, distinct from the earlier limit on each individual action.

| Readout on the same historical hard paths | Accuracy (%) |
| --- | ---: |
| Final frame | 90.70 |
| Latest distinct visible frame | 90.73 |
| Combine on agreement, use confidence on disagreement | 88.93 |
| Learned keep or replace | 91.80 |
| Learned keep, replace or average | 91.84 |

*Table 2. Five seeds at the 40 m cap. Mean travel was 14.51 m for every row. The [controlled ablations](../active_evidence_ablations/FINDINGS.md) used the same training examples and initializations.*

The binary gate gained 1.075 pp [0.724, 1.426] over the latest visible view. Adding an averaging action yielded another 0.037 pp [−0.016, 0.090]. The modest extra gain motivated a simpler question. What decisions did the binary gate actually learn, and could it have learned them from incidental regularities in the data?

The movement model predicts the value of an additional observation using training labels. At inference the controller can evaluate permitted actions using its current inputs. It cannot inspect the true outcome of the next observation. For comparable readouts we reuse the recorded moves and stops. This removes route differences from the readout comparison, at the cost of excluding feedback from a different decision rule to future motion.

## 06. Auditing the dataset and the evaluation

A seven-variable diagnostic identified the target category with **92.06%** accuracy on the 14,972 visible hard views. Its inputs were the three camera coordinates and four box coordinates. It used no RGB pixels. This warranted checking several ways the experiment could become easier than intended.

### Repeated backgrounds

We aligned 605 positions for each of the 11,175 unordered context pairs. A coarse screen used the median RGB root mean squared error (RMSE) over 28 peripheral blocks of an 8 × 8 grid. We then compared actual pixels outside the union of the two target boxes expanded by eight pixels.

Six training–simple pairs stood out. All 3,630 matched frames had outside-box RMSE below 5 on the 8-bit scale. The vehicle classes differed across each pair. For example, training scene 33 contains a Pickup and simple scene 84 a Sportscar. The smallest training–hard screening median was 19.26. Displaced or relit copies could escape this screen.

### Repeated geometry

Of 14,972 visible hard views, 8,596 had a seven-value geometry vector also observed in training. The geometry classifier correctly labeled 8,547 of these. Accuracy on unseen combinations was still 82.12%. Counting the 153 empty boxes as errors yields 91.13% over all 15,125 starts. This pattern is consistent with repeated object shape, orientation and camera geometry.

| Risk | What the checks established | Action |
| --- | --- | --- |
| Exact copies or direct label input | No direct route identified in the checked inputs | Preserve ID and input audits |
| Similar scene context | Six strong training–simple matches | Isolate whole background groups |
| Repeated camera geometry | Very high accuracy without pixels | Hold out contiguous spatial bands |
| Target identity | One asset represents each class | Limit the generalization claim |
| Repeated test inspection | Both panels have informed choices | Label follow-ups exploratory |

In the older simple experiment the gate gained 0.088 pp on the six overlapping scenes and 0.992 pp on the other 19. Scene composition changed too. This sensitivity check cannot identify a causal leakage effect. The [audit record](../leakage_audit/README.zh-CN.md) gives thresholds, examples and denominators.

## 07. Rebuilding the split around the risks

We formed a graph of scene similarity. An edge joined scenes when the peripheral median was below 10 or a prior comparison found an aligned full frame or target crop with RMSE at most 5. The screens produced 17 and 21 pairs with some overlap. We removed every training scene in a component touching an evaluation scene. This procedure used held image similarity to define the split. It did not optimize a threshold against held accuracy.

Of 100 initial training contexts, 18 entered quarantine. The remaining 82 comprised 15 Hatchbacks, 19 Pickups, 14 Sedans, 18 Sportscars and 16 SUVs in 73 background groups. Both 25-context evaluation panels remained intact. Each contains 24 background groups. Quarantine is a conservative exclusion rule. It does not constitute proof of 18 leaks.

![Three X folds with train, buffer and test columns](figures/split.png)

*Figure 2. Each column contains 11 Y positions at five heights. A blank training band next to each test region keeps the nearest permitted X coordinate at least 20 m away.*

Training uses 1,650, 1,375 and 1,925 isolated crops across the three folds. The corresponding visible context counts are 25,845, 21,439 and 29,933. Isolated classifier inputs, downstream fitting, training moves and test paths all obey the fold definition. Each evaluation viewpoint serves as a start in exactly one held stripe.

| Hard single-frame control | Geometry (%) | Context crop RGB (%) |
| --- | ---: | ---: |
| Matched random positions, seed 42 | 89.32 | 94.51 |
| Buffered X, seed 42 | 27.12 | 87.45 |
| Buffered X, seeds 42–44 | 27.43 | 87.98 |

*Table 3. Scene and training counts match in the first two rows. This [supervised crop control](../strict_views/README.zh-CN.md) learns from context images. The active system’s upstream classifier trains on isolated images.*

As a box sensitivity check, perturbing the corners by up to four pixels reduced the strict supervised crop result from 87.98% to 87.48%. Training with mixed box perturbations yielded 87.67% at that noise level. This intervention leaves the target identity and visibility protocol intact. A detector can also miss a target entirely.

## 08. Why the Pickup agreement fell

The Pickup rule keeps a stored non-Pickup prediction whenever a new observation proposes Pickup. Otherwise it takes the latest distinct visible observation. We call a trajectory conflicting if at least two distinct visible visits have different top labels. Agreement asks whether the rule and binary gate end with the same label. Both can be wrong.

Across five historical seeds the two methods agreed on **13,118 of 13,399** hard conflicts (97.90%). Restricting the historical runs to seeds 42–44 gives 97.91%. With the buffered X protocol they agree on **7,525 of 10,424** (72.19%). Under this stricter protocol, initial accuracy was 67.11%, the latest visible prediction reached 76.99% and the gate reached 77.70%. The gate gain was +0.712 pp [−0.024, +1.477].

### Separating exposure from learned decisions

On 5,206 conflicts unique to the strict endpoint, rule agreement was only 60.28%. On 4,330 starts conflicting under all four classifier and path substitutions, agreement changed from 98.29% to 88.27%. The population being evaluated therefore explains part of the apparent shift. Restricting the population also changes the question.

Averaging marginal changes over component replacement orders allocated −13.65 pp to gate weights and preprocessing, −10.18 pp to inference scores and −1.90 pp to paths. The total was −25.72 pp before rounding. These hybrid replays serve as a diagnostic decomposition.

### Intervening on the training targets

| Training scores | Historical correctness labels | Strict correctness labels |
| --- | ---: | ---: |
| Historical classifier | 83.94% | 75.72% |
| Strict classifier | 78.36% | 72.19% |

*Table 4. Agreement on the same strict evaluation inputs. The [training intervention](../gate_shift/README.zh-CN.md) changed the scores and the classifier used to mark which observations were correct independently.*

Averaging the two replacement orders gives −7.19 pp [−10.52, −4.39] for correctness supervision and −4.56 pp [−6.64, −2.74] for training probabilities. This breaks down the last −11.75 pp of one retraining sequence. Adding these values again to the full decomposition would double count the effect.

A separate seed-42 control varied the upstream training procedure on the same isolated training list. Agreement changed from 84.27% with the historical model to 77.37% with the newer recipe and 71.93% after reordering that list. These checks caution against assigning the whole historical gap to the spatial split.

## 09. Matching conflicts and accounting for class effects

The next study kept the strict split fixed and replaced ResNet18 with ResNet50. With identical active18 paths, the two gates agreed with the Pickup rule on 72.19% and 82.51% of their own conflicts. Restricting to the 6,072 starts where both classifiers disagreed across views reduced the gap from **10.32 to 3.84 pp**. The respective rates became 79.33% and 83.17%.

Only 2,186 of those starts had the same first conflict step and the same ordered labels. In 2,144 cases the actual retained view also matched. The two gates still made 248 different choices on these matched inputs. Matching the class pair alone cannot control how earlier same-label updates changed memory.

### Transfer by suppressing class position

We sorted each five-way probability vector independently before presenting it to the gate. Sorting preserves the ordered strengths while removing the explicit position of each class in that vector. Visual features can still identify a vehicle. For a gate trained on ResNet18 and transferred to ResNet50, accuracy rose from 80.34% to 82.00% on active18 paths, +1.66 pp [0.42, 3.23].

| True class | Correctable errors | Corrected | Harmed | Net correct |
| --- | ---: | ---: | ---: | ---: |
| Hatchback | 2,772 | 2,115 | 112 | +2,003 |
| Pickup | 1,516 | 643 | 242 | +401 |
| Sedan | 160 | 14 | 253 | −239 |
| Sportscar | 197 | 59 | 160 | −101 |
| SUV | 992 | 607 | 412 | +195 |

*Table 5. The [class audit](../reliable_gate/README.zh-CN.md) counts 136,125 decisions over nine seed pairs. A correctable error had a correct alternative in the evidence.*

Hatchback supplied 49.2% of the correctable errors and 2,003 of 2,259 net corrections (88.7%). In 1,495 cases the original gate had mislabeled a Hatchback as Pickup and sorting repaired it. Excluding true Hatchback reduced the gain to +0.24 pp [−0.25, +0.77]. This motivated the four-class evaluation used below.

Across movement strategies, the agreement gap on shared hard conflicts was 3.84 pp on active18, 4.22 pp on active50 and 9.75 pp on fixed vertical paths. Holding the ResNet50 scores fixed and changing the supervision source increased the tendency to reject incoming Pickup predictions by 7.33 pp on active18. On vertical paths that effect was −0.28 pp. The [matched decisions](../conflict_pairs/README.zh-CN.md) document the distinct event populations.

## 10. What a second visual opinion contributed

We next asked whether a verifier could resolve a disagreement between two upstream labels. For the old and new observations, we scored both labels with a class-balanced linear head on frozen crop embeddings. The verifier compares the two labels using the mean of the two score vectors. We kept the source-trained gate and tested how strongly its decision should influence the answer.

### A strong control changed the interpretation

On the historical ResNet18-to-ResNet50 transfer, excluding true Hatchback, the sorted gate reached 81.35%. Adding the original ResNet50 V1 crop verifier raised accuracy to 82.65%, a gain of 1.30 pp [0.93, 1.69]. The verifier by itself already achieved 82.66% on the same two-label task. Removing Hatchback from downstream fitting as well gave 82.39% combined and 82.58% for the verifier. The incremental value of the gate was uncertain or negative with clean crops.

Under a change in detail from 128 to 16 pixels, the verifier alone lost 4.99 pp and the combination lost 1.03 pp. The difference in losses was **3.96 pp [2.15, 6.07]**. The [detail study](../rq4/README.zh-CN.md) therefore pointed to a conditional use for the gate.

| Earlier V1 study, five detail levels | Accuracy (%) |
| --- | ---: |
| Fixed multiplier chosen on training data | 81.849 |
| Adaptive weights from scores and disagreement | 81.824 |
| Scores, disagreement and image sharpness | 82.105 |
| Image sharpness alone | 82.137 |

*Table 6. The [weighting study](../adaptive_fusion/README.zh-CN.md) averaged 128, 64, 32, 16 and 8 equally. The sharpness control was especially competitive.*

Under center and corner masks, [spatial evidence features](../semantic_evidence/README.zh-CN.md) reached 82.051%, the preceding adaptive rule 82.121% and direct addition 82.289%. These findings led us to test the visual encoder itself, the quality of the proposed labels and the effect of changing the candidate set.

### Why a class prior was insufficient

On the permitted training views, precision for predicted Hatchback and Pickup was 59.14% and 69.08% with ResNet18. With ResNet50 the corresponding values were 60.71% and 61.26%. A prior based on the source model’s per-class precision improved the non-Hatchback target result by only 0.26 pp [−0.02, +0.53]. A strong class preference can outlive the reliability difference that motivated it.

## 11. The four-backbone study

The [analysis plan](PLAN.md) fixed the primary endpoint before scoring the new held-scene runs. Earlier experiments and an internal pilot had already used the dataset. The plan is a local record with file hashes. It has no independent registration timestamp.

### Why these checkpoints?

In the [training-only pilot](pilot/results.json), 47,184 visible views from 82 contexts yielded 601,568 directed pairs. For each head, the predicted background group and its X stripe were held out. We averaged equally over scenes. One view was clean and the next had a center mask. Mixed-view accuracy rose from 71.32% with the historical ResNet50 V1 to 88.28% with V2. ConvNeXt-Tiny reached 90.49% and Swin-T 89.57%. ConvNeXt’s advantage over V2 in the gain from adding the masked view was only 0.32 pp [−0.10, +0.73]. We retained V2 as the principal control.

| Frozen verifier | Checkpoint | Native input | Feature |
| --- | --- | ---: | --- |
| ResNet50 V2 | TorchVision IMAGENET1K_V2 | 128 | 2,048 pooled |
| ConvNeXt-Tiny | TorchVision IMAGENET1K_V1 | 128 | 768 pooled |
| Swin-T | TorchVision IMAGENET1K_V1 | 128 | 768 pooled |
| DINOv2 ViT-S/14 | Meta, without registers | 126 | 384 final CLS |

*Table 7. V2 refers to the [ResNet50 weight recipe](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet50.html). The architecture retains the same TorchVision definition. DINOv2 differs in pretraining data and objective. These are comparisons of complete pretrained models.*

We normalized the same 128 × 128 RGB crops. DINOv2 used a bicubic resize to 126, yielding a 9 × 9 patch grid without discarding the image border. A sensitivity run resampled all inputs to 224 from the same pixels. The non-register ViT uses the normalized class token and positional interpolation with a 0.1 offset. An independent attention implementation checked the adapter at both sizes.

### Two roles, separate training sources

The upstream classifier learns on isolated vehicles and proposes labels. The verifier learns a linear mapping from frozen embeddings of the permitted context crops. We first varied only the verifier, then crossed each upstream classifier with all four verifiers. The historical controller and gate were reused throughout.

There are 48 final clean-only context heads across four encoders, two input sizes, two training populations and three X folds. One population uses all 82 eligible scenes. The other removes the 15 Hatchback scenes for downstream training and calibration. Historical upstream models and controllers still know all five classes. The restricted two-label rules fall back to the gate when the verifier lacks support for a proposed class.

## 12. Fitting and comparison protocol

The principal evaluation uses **active18** paths, selected by the strict ResNet18-based movement controller, at a cumulative budget of 40 m. The source gate learned on ResNet18 and receives target probabilities from a historical ResNet50 initialized with V1 weights. It sorts the two probability vectors separately. The target classifier, source gate and frozen verifier have different jobs.

### What each model can see

We normalize each embedding to unit length. The verifier fits a centered ridge regression to one-hot classes with equal class mass, mean sample weight one and a unit penalty. Four background-disjoint folds supply logits for a single inverse temperature fitted by negative log likelihood. For subsequent fusion fits we repeat calibration inside each training portion so the held background contributes neither labels nor calibration information to its own features.

The models for weighting use paired training observations at 128, 32 and 8 pixels of detail. Average pooling reduces detail and bilinear interpolation restores the 128 grid. At test time we add 64 and 16. A center mask covers the middle 64 × 64 square. The other mask covers four 32 × 32 corners. Both set 25% of normalized pixels to zero. Only the verifier input changes in the primary test.

For distinct proposals a and b, let g be the gate’s accept score minus keep score. Let d be the difference between mean verifier logits for b and a over the two observations. Unit fusion accepts b if **g + d ≥ 0**. The verifier alone accepts if d ≥ 0. Other variants replace d with a positive multiple of d or use the training-selected constant. Same-label updates retain the gate logic. Each decoder tracks its own stored view.

### Units of analysis

The main subset has 20 scenes excluding true Hatchback, 605 starts per scene and three target seeds. The resulting **36,300 path records** form 12,100 physical starts. Crossing three source seeds and two masks gives 217,800 repeated decisions. We average within the paired design and resample 19 connected background groups jointly for 10,000 percentile bootstrap draws. The intervals condition on the trained seeds. Stops and empty paths remain in the denominator. The primary stability rule required a positive effect for every target seed and a lower interval bound above zero.

We count wins and losses as integers before averaging so an exact tie cannot become a win through rounding. We use the same background draws for all arms of a contrast. A draw retains every starting pose, intervention and seed attached to a selected group. A positive group-level mean and three positive seed averages measure different forms of stability. No multiple-comparison adjustment was applied. Secondary intervals are descriptive, especially when a configuration was selected after viewing results.

## 13. Primary result with the candidates held fixed

Replacing the verifier gave a much smaller change than the pilot suggested. The gate alone scored 81.351% on this population. The table averages the two masks equally. “Joint” uses a learned multiplier driven by image sharpness, score strengths and disagreement. The fixed and adaptive multipliers were estimated separately for each encoder.

| Native verifier | Verifier only | Unit fusion | Fixed | Joint | Unit vs V2 in pp [95% interval] |
| --- | ---: | ---: | ---: | ---: | ---: |
| ResNet50 V1 | 79.572 | 82.289 | 82.072 | 82.121 | Historical control |
| ResNet50 V2 | 82.784 | 82.656 | 82.478 | 82.958 | Reference |
| ConvNeXt-Tiny | 82.791 | 82.826 | 82.511 | 83.037 | +0.171 [−0.053, +0.452] |
| Swin-T | 82.544 | 82.788 | 82.680 | 82.942 | +0.132 [−0.024, +0.314] |
| DINOv2-S | 81.090 | 82.213 | 81.995 | 82.277 | −0.443 [−0.842, −0.065] |

*Table 8. Terminal accuracy in percent. The V1 replay recovered the historical decisions. Every two-label decision remains bounded by the set of labels actually proposed.*

ConvNeXt corrected 1,008 decisions and harmed 636. Its per-target gains were +0.047, +0.295 and +0.171 pp. Eight of nine seed pairs favored ConvNeXt. Across background groups, nine improved, nine worsened and one tied. Leaving one group out gave +0.073 to +0.211 pp. **The primary stability criterion was not met.**

![Paired estimates and intervals across eight conditions](figures/forest.png)

*Figure 3. ConvNeXt-Tiny minus V2 under the same two masks. Only the top row is primary. The 224-pixel check reduced the point estimate to +0.002 pp. Reverse transfer uses a ResNet50 source gate and ResNet18 target.*

## 14. A useful view can have a small terminal effect

The endpoint includes many starts on which no choice is possible. To isolate the quality of the two observations, we fixed the retained view, the arrival view and the ordered labels at the first conflict. Exactly one of the two proposals had to be correct. There were 5,663 such events among 7,044 conflicting paths. Before this first conflict, same-label updates can still change which image is in memory.

We applied the center mask to one observation at a time and swapped the assignment. The clean-only control knows which view was masked. For each encoder the two-view decision uses the mean of the two logits. Neither entry in this comparison uses a gate vote.

| Verifier | Clean view alone (%) | Both views (%) | Paired gain in pp [95% interval] |
| --- | ---: | ---: | ---: |
| ResNet50 V1 | 85.87 | 86.23 | +0.36 [−2.99, +3.37] |
| ResNet50 V2 | 89.90 | 94.70 | +4.80 [+3.70, +5.90] |
| ConvNeXt-Tiny | 88.00 | 94.98 | +6.98 [+5.16, +9.03] |
| Swin-T | 87.94 | 93.56 | +5.62 [+4.60, +6.71] |
| DINOv2-S | 79.88 | 84.06 | +4.18 [+1.77, +6.47] |

*Table 9. Conditional accuracy at the first informative conflict. This diagnostic requires the evaluation label to identify the subset. The decision itself never sees that label.*

ConvNeXt gained 2.18 pp more from adding the masked observation than V2 [0.62, 3.82]. Its clean-only starting point was lower. Their absolute two-view difference was just +0.27 pp [−1.51, +2.46]. Both quantities matter when comparing how a model uses a second observation.

For the terminal task, ConvNeXt with joint weighting exceeded unit fusion by 0.211 pp [0.054, 0.383] and the fitted fixed rule by 0.527 pp [0.282, 0.817]. This is a secondary comparison among several weighting rules. Its size is small relative to the effect of changing the upstream model.

### What positive weighting cannot fix

For ConvNeXt, 5,663 informative events evaluated with three source seeds gave 16,989 paired decisions per mask assignment. With both observations center-masked, the gate and the mean verifier were wrong together 253 times. In 141 of those decisions a single view could still select the correct proposal. Under corner masks the corresponding counts were 351 and 214. Two agreeing wrong votes cannot be corrected by changing a positive scalar multiplier. A different representation of the views can change the votes.

## 15. Changing the classifier that supplies proposals

For each family, we fitted a five-class head and fine-tuned all layers for eight epochs on permitted isolated views. The common recipe used AdamW with a 0.0003 starting rate, cosine decay, 0.0001 weight decay, 0.03 label smoothing, batches of up to 192 and BF16 autocasting. We matched the sampling and brightness/contrast augmentation generators across families. Three bands and seeds 42–44 give 36 fitted models.

Each target supplies fresh probabilities to the frozen ResNet18-trained gate. All models receive the same visited images. The candidate ceiling is the percentage of paths on which at least one visited top label equals the truth.

![Two matrices of terminal accuracy for four upstream models and four verifiers](figures/matrix.png)

*Figure 4. Terminal accuracy (%) with unit fusion. Rows vary the upstream classifier and columns vary the native verifier. The left matrix uses clean inputs. The right masks only the verifier. Colors saturate below 80% and above 92%.*

| Upstream, common recipe | Initial | Latest | Mean probability | Gate | Coverage |
| --- | ---: | ---: | ---: | ---: | ---: |
| ResNet50 V2 | 72.27 | 81.53 | 82.56 | 82.70 | 85.63 |
| ConvNeXt-Tiny | 77.17 | 85.66 | 86.82 | 87.32 | 89.72 |
| Swin-T | 80.21 | 87.92 | 89.26 | 89.57 | 91.95 |
| DINOv2-S | 26.37 | 27.41 | 27.04 | 27.75 | 30.18 |

*Table 10. All rates in percent. The action sequences are still those of active18. No controller was retrained for these four upstream families.*

On the clean diagonal, replacing V2 in both roles with Swin-T gained **6.77 pp [3.82, 9.78]**. Within the Swin-T row, changing the verifier moved accuracy by less than half a point. The DINOv2 row exposed a failure of the common training recipe.

## 16. A failed recipe and a mechanism check

DINOv2’s mean final training loss was 1.558. The other families ended between 0.147 and 0.149. Before viewing the new held-scene accuracies we recorded a [matched optimization follow-up](OPTIMIZATION.md). We kept all original runs, repeated all 36 with backbone and head learning rates of 0.00001 and 0.001, and fitted 12 deterministic frozen linear heads on the isolated crops. Their temperatures used three buffered inner Y stripes. Repeated linear-head columns represent path variation only.

| Target and matching verifier | Common (%) | Split rates (%) | Frozen linear (%) | Split loss |
| --- | ---: | ---: | ---: | ---: |
| ResNet50 V2 | 84.18 | 72.96 | 85.82 | 0.208 |
| ConvNeXt-Tiny | 88.79 | 81.30 | 83.34 | 0.168 |
| Swin-T | 90.95 | 84.41 | 84.05 | 0.179 |
| DINOv2-S | 29.27 | 78.81 | 75.16 | 0.155 |

*Table 11. Clean terminal accuracy using the same unit rule and frozen context verifier for each family. Two learning rates changed together. The design estimates a recipe effect.*

DINOv2 improved by 49.54 pp under the split rates. Each of the other three families declined. Equal optimization settings make the comparison reproducible but provide limited evidence about each family’s best attainable performance. We retained the failed recipe in every original table.

### Where the Swin-T advantage came from

Partitioning the clean Swin-T versus V2 diagonal difference by whether each model ever proposed the truth yields +9.03 pp on newly covered paths, −2.81 pp on paths that lost coverage and +0.55 pp on paths covered by both. Neither can score on paths missed by both. These contributions sum to +6.77 pp.

Of 4,679 starts with conflicts under both targets, only 1,477 had the same first conflict time and ordered labels. Requiring identical retained views and exactly one correct proposal left 4,252 source-seed decisions. Unit fusion changed 102 of these, with 34 net additional correct choices. The large end-to-end difference on fixed paths arose mainly from which correct answers became available.

The first-conflict analysis is conditional on the behavior of both models. The coverage accounting above instead uses every start. Its terms are exact signed counts divided by the same total. Gains from newly covered paths and losses from dropped coverage coexist even when two models have similar mean accuracy.

## 17. The ceiling imposed by the proposed labels

For path i, let Vᵢ be its distinct visible visits. At each visit t the upstream classifier proposes its highest-probability class. Let Cᵢ contain those proposed classes. Any rule that can only retain or replace a proposal has a simple upper bound. It can be right only when the true label yᵢ belongs to Cᵢ. We call the fraction of paths satisfying this condition **proposal coverage**.

The historical ResNet50 proposed the truth on 30,400 of 36,300 records, giving a ceiling of **83.75%**. There were 5,900 misses, including one record with no visible observation. The clean ConvNeXt two-proposal unit rule reached 82.99%. Even a perfect decision among observed top labels would add at most 0.76 pp to this result.

### An intervention that holds all scores fixed

For every class we first average its verifier logit over Vᵢ. One decoder takes the highest score among Cᵢ. The other takes the highest among all five classes. Empty paths count as incorrect under both decoders. Neither decoder uses class correctness to form its candidate set. The intervention is defined separately from the two-label gate.

| Historical target, clean | Restricted (%) | Five-way (%) | Corrected | Harmed | Change (pp) |
| --- | ---: | ---: | ---: | ---: | ---: |
| ResNet50 V2 | 83.10 | 91.20 | 4,526 | 1,585 | +8.10 |
| ConvNeXt-Tiny | 83.13 | 91.30 | 4,420 | 1,453 | +8.17 |
| Swin-T | 82.88 | 92.21 | 4,513 | 1,127 | +9.33 |
| DINOv2-S | 81.94 | 86.81 | 3,990 | 2,222 | +4.87 |

*Table 12. Rows identify the verifier. Each row uses the same 36,300 path records. The five-way decoder has no source-gate seed dimension.*

Since the ranking is fixed, expansion can rescue only an uncovered path. It can harm only a covered path. ConvNeXt rescued 4,420 misses and displaced 1,453 correct answers. The net gain was **2,967 / 36,300 = 8.17 pp** [5.99, 10.43]. All 19 groups improved. The class effects were +8.12 pp for Pickup, +14.42 for Sedan, +4.33 for Sportscar and +5.82 for SUV.

The same expansion yielded +8.18 pp [5.77, 10.71] on active50 and +9.97 pp [7.36, 12.33] on vertical paths. It yielded +7.37 pp [5.45, 9.35] on all hard classes. Restricting the mean to the proposed labels improved over the original two-label unit rule by just 0.14 pp [−0.14, 0.46]. This helps locate the largest change in this particular comparison.

## 18. Distinguishing more views from more classes

Two factors changed relative to the original gate. The pooled decoder retains all distinct visible observations, and it can score more labels. The following checks hold one of these factors fixed. They use the historical ResNet50 proposals and clean ConvNeXt logits.

| Views in a trajectory | Records | Last verifier (%) | Mean logits (%) | Pooling gain (pp) |
| --- | ---: | ---: | ---: | ---: |
| Exactly one | 20,674 | 94.85 | 94.85 | 0.00 |
| Exactly two | 10,749 | 83.89 | 86.31 | +2.42 |
| Three or more | 4,876 | 76.52 | 87.26 | +10.75 |
| All records, including one empty | 36,300 | 89.14 | 91.30 | +2.16 |

*Table 13. Both columns can predict all five classes. The aggregate pooling gain was +2.16 pp [1.02, 3.40]. Visit counts depend on the controller and scene difficulty.*

On the 15,625 multi-view records, pooling improved accuracy by 5.02 pp [2.48, 7.54]. On singleton paths, changing only label support still gained 5.07 pp [2.93, 7.17]. With the five-way mean held fixed, widening support helped even on paths without a conflict, +8.08 pp [5.73, 10.37].

![Coverage and observed accuracy as the proposal list widens](figures/width.png)

*Figure 5. At each visit retain the top k upstream labels and take the union. The verifier sees the same images and scores for every k. One trajectory remains empty even at k = 5.*

Going from one to two labels per view raised historical accuracy from 83.13% to 89.33%. For Swin-T proposals the same change raised it from 91.12% to 91.98%. Opening to five gave 91.30%. The top-two advantage over five was +0.68 pp [−1.30, +2.55]. Higher coverage alone does not guarantee higher accuracy.

## 19. Combining five-way evidence

The [follow-up](EXTENSION.md) asked whether the branches retain complementary information after removing the candidate constraint. We clipped upstream probabilities below 10⁻¹² and took their natural logarithms. The equal rule adds those log probabilities to calibrated verifier logits and averages over distinct visible visits. This is a decision score. Correlated views preclude interpreting the resulting softmax as a calibrated posterior without further checks.

### Fitting weights on a different source classifier

For each verifier and X fold we combined predictions from three ResNet18 source seeds on the permitted training views. The verifier predictions were cross-fitted by background. The fixed ratio maximized five-class training accuracy on a grid. For adaptive ratios we used single-view disagreements where exactly one branch’s top prediction was correct. A regularized logistic model estimated which branch would win. The offset was the log ratio of the two score margins between the opposing labels.

Let u and v denote upstream log probabilities and verifier logits. The decision uses (u + r v) / (1 + r) per view. The learned positive ratio r is one when the branch labels agree. We added margin and entropy features, Jensen–Shannon divergence, and a sharpness measure in successive steps. The training target is a binary preference. The final decision can select any of five labels.

| Swin-T upstream, ConvNeXt verifier | Clean (%) | Masks (%) | 8 pixels (%) |
| --- | ---: | ---: | ---: |
| Upstream mean probability | 89.26 | 89.26 | 89.26 |
| Verifier mean logits | 91.30 | 87.74 | 11.72 |
| Equal log-score combination | 95.17 | 94.17 | 60.53 |
| Training-selected fixed ratio | 94.16 | 93.57 | 83.15 |
| Strengths and divergence | 94.48 | 93.73 | 83.20 |
| Also use sharpness | 94.33 | 92.55 | 88.95 |

*Table 14. Only verifier inputs change. The trained quality rule gained 28.42 pp [22.00, 35.03] over equal weighting at 8 pixels, yet trailed the clean upstream mean by 0.31 pp. It lost 0.84 pp [−1.54, −0.16] to equal weighting on clean images.*

The clean equal combination exceeded the stronger single branch by 3.87 pp [2.47, 5.33]. It scored 94.97% on active50 and 90.75% on vertical paths. This pair was selected retrospectively. The [complete table](tables/five.csv) includes every combination.

## 20. Assigning the same damage to either branch

A clean upstream model can conceal a weak verifier under degradation. A real camera can also damage the inputs to both branches at once. We therefore reapplied each pixel intervention to the upstream classifier and checked the clean probabilities against the original archive. The maximum absolute difference was zero. The original trajectory and box annotations remained fixed.

![Accuracy across five detail levels for each corruption assignment](figures/stress.png)

*Figure 6. Hard non-Hatchback accuracy (%) against effective pixels per side. The camera moves are fixed. Each line uses the same Swin-T and ConvNeXt-Tiny pair. The dashed relative-sharpness curve coincides with equal weighting when both inputs are identical.*

### A simple image-quality control

Sharpness is the log ratio of the mean absolute second spatial difference to the first, averaged across axes and color channels. A relative rule gives the sharper branch more weight. The scale is half the median sharpness drop from 128 to 32 on training images. When sharpness matches, the rule gives both branches the same weight.

| Eight-pixel detail | Equal (%) | Learned (%) | Relative (%) | Entropy (%) |
| --- | ---: | ---: | ---: | ---: |
| Verifier only | 60.53 | 88.95 | 88.81 | 64.51 |
| Upstream only | 90.31 | 91.48 | 91.30 | 91.15 |
| Both inputs | 20.68 | 42.44 | 20.68 | 18.12 |

*Table 15. The entropy control weights each branch by one minus normalized entropy. The [stress protocol](STRESS.md) was written after inspecting the verifier-only failure.*

When detail fell to 32 pixels or lower on the verifier alone, the relative rule selected the upstream branch on all 12,056 visible hard non-Hatchback crops. Its robustness in that setting amounts to fallback. At equal image quality that mechanism has no leverage. The shared-input failure motivated a change to verifier training.

## 21. Repairing the verifier under shared detail loss

For each frozen encoder and X fold, we fitted a second head using clean, 32-pixel and 8-pixel versions of each training view. Each version contributes one third of the original mass. Scaling the fit matrix by 1 / √3 keeps the effective ridge penalty fixed. All versions of a background remain together during calibration. We froze all 12 heads before scoring them. The [repair protocol](RESOLUTION.md) records the design and its exploratory status.

### Testing two unseen detail levels

| Both branches, same input | Clean-fit head (%) | Mixed-detail head (%) | Paired change in pp [95% interval] |
| --- | ---: | ---: | ---: |
| Original 128 | 95.17 | 94.98 | −0.20 [−0.66, +0.22] |
| 64, unseen | 90.56 | 92.69 | +2.12 [+0.80, +3.58] |
| 32, trained | 80.43 | 91.72 | +11.29 [+7.35, +15.76] |
| 16, unseen | 51.06 | 78.99 | +27.94 [+23.37, +32.17] |
| 8, trained | 20.68 | 65.33 | +44.65 [+35.24, +54.17] |
| Center mask | 90.70 | 90.95 | +0.25 [−0.86, +1.68] |
| Corner masks | 93.35 | 93.60 | +0.26 [−0.53, +1.05] |

*Table 16. Equal log-score combination on active18 paths with the common Swin-T upstream and ConvNeXt-Tiny verifier. “Unseen” refers to the training transformation. The scenes have been used before.*

At 16 pixels the mixed-detail fit corrected 10,518 decisions and harmed 376. Gains by target seed were 24.50, 27.86 and 31.46 pp. All 19 background groups improved. Changing only the temperature raised accuracy to 51.64%. Changing the coefficients while retaining the old temperature reached 79.11%. The main change therefore came from the fitted verifier.

All 16 upstream–verifier combinations improved at 16 pixels. Only two improved on clean crops. The verifier alone reached 75.34% at 16 pixels. The additional 3.66 pp from fusion had an interval of [−0.22, +7.75]. The result supports training for the expected detail range. It offers weaker evidence for a special fusion mechanism.

![Clean and augmented verifier heads on shared degradation](figures/resolution.png)

*Figure 7. Every point uses the same paired paths. The two open circles on the mixed-detail curve mark detail levels absent from training. All three trained sizes use the same head.*

## 22. Interpretation and a decisive next experiment

The results support a paper about **which evidence is available to a decision rule, and how to compare rules when the available evidence changes**. A convincing analysis needs three denominators. All starts measure system performance. Shared conflicts measure behavior on a partially matched population. Matched ordered labels, time and retained view measure a narrower decision. Each answer serves a different purpose.

### Answers to the research questions

**How do classifiers change conflicts?** On identical paths, only 36% of the common ResNet18 and ResNet50 conflicts shared both the first conflict time and the ordered class pair. With newer classifiers, the dominant source of the difference between Swin-T and V2 was whether the correct class had ever been proposed.

**How does supervision change selection?** Changing the classifier used to generate training correctness labels explained 7.19 pp of a controlled 11.75 pp drop in rule agreement. An evaluation that swaps inference inputs alone misses that pathway.

**Does class preference transfer?** Much of the apparent improvement from hiding class position depended on Hatchback. The direction of individual changes also depended on the movement policy. Excluding Hatchback was useful as a sensitivity check. It cannot stand in for generalization to an unseen vehicle instance.

**When should the gate trust each source?** The answer depends on the quality of the observations and on the permitted answers. The learned rule reduced damage when one branch lost detail. Training the visual head at multiple resolutions produced a larger recovery under shared degradation. Clean performance still favored a simple sum in the highlighted pairing.

### What would change our confidence?

Commission new simulated vehicle instances per category and independently varied environments. Assign instances and backgrounds to disjoint sets before fitting any preprocessing. Freeze the primary contrasts and a minimum useful effect, then evaluate an untouched panel once. Include detector-generated boxes, physically plausible blur and occlusion that affect both the controller and the recognizer. Repeat the fixed-path analysis alongside a closed-loop controller allowed to change its route. Report recognition, motion cost, latency and failure cases together.

> The current findings justify this validation experiment. They do not establish performance on real aircraft, unseen vehicle models or an independently sampled target population.

## 23. Computation, verification and release

The four encoder profiles below use an NVIDIA GeForce RTX 5090 D, 25 warm-up calls and 100 synchronized CUDA measurements at batch size one. They cover input resizing, feature extraction and normalization from an already normalized tensor. Image decoding, crop construction, the linear readout, controller and motion are excluded.

| Encoder | Parameters (M) | Median (ms) | 95th pct (ms) | Weights (MiB) | Extra peak (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| ResNet50 V2 | 23.51 | 4.77 | 5.15 | 89.68 | 3.25 |
| ConvNeXt-Tiny | 27.82 | 2.52 | 2.91 | 106.13 | 4.75 |
| Swin-T | 27.52 | 6.41 | 6.65 | 104.98 | 5.85 |
| DINOv2-S | 21.56 | 2.95 | 3.20 | 82.25 | 2.26 |

*Table 17. Native budget. Extra peak is the increase in allocated tensor memory during the profile. The [hardware table](tables/hardware.csv) includes the 224 runs. These timings cannot predict embedded latency.*

### What can be checked without the dataset?

The [release instructions](README.md) separate an archive recount from image-level reconstruction. The default [PowerShell runner](../../run_backbone_study.ps1) reads numerical packets and recomputes each result. The archive includes calibrated heads, predictions, source-gate responses, training records, intervention definitions and file digests. It omits dataset pixels, original paper files and full network checkpoints.

An independent replay used absolute view identifiers to reproduce 864 endpoint counts, 192 crossed terminal counts, and 48 clean proposal-set comparisons. It independently reconstructed the primary bootstrap intervals, 19 stress conditions and seven resolution effects. The online memory API matched all 181,500 decisions across five outputs on the main path population.

### What required the original pixels?

The [crop audit](crop_audit.json) checked 2,016 verifier and 672 upstream decisions. All top labels matched. The largest verifier logit difference was below 0.000035. The DINOv2 reference evaluation differed by less than 0.000002 in any normalized CLS component. These checks detect implementation drift. They do not turn reused scenes into a fresh validation set.

The extraction environment used PyTorch 2.8.0 with CUDA 12.9, TorchVision 0.23.0 and timm 1.0.19. The original project fitting environment used PyTorch 2.14.0 with CUDA 13.0. The independent recount needs only Python and NumPy. The archived predictions provide an exact target for that recount across installations.

## 24. Sources and relation to prior work

The question of how evidence changes under an intervention has close precedents. The contribution proposed here is the joint use of matched conflict populations, classifier-generated supervision swaps, and a comparison that alters only the candidate set on the same recorded path.

### Active recognition and viewpoint generalization

[Jiang et al., UEVAVD](https://arxiv.org/abs/2411.04348v1), 2024 preprint, and [IEEE Robotics and Automation Letters 10, 6272–6279](https://doi.org/10.1109/LRA.2025.3566604), 2025. The preprint supplies the dataset, problem formulation and IBE-MAP reference. Consult the [dataset release](https://github.com/Leo000ooo/UEVAVD_dataset) for acquisition.

[Du et al., Multi-View Active Fine-Grained Visual Recognition](https://openaccess.thecvf.com/content/ICCV2023/papers/Du_Multi-View_Active_Fine-Grained_Visual_Recognition_ICCV_2023_paper.pdf#page=8), ICCV 2023, §5.2. Their bound considers possible trajectories. Here the path is fixed and the upper bound follows from labels that can be returned on it.

[Fan et al., Evidential Active Recognition](https://openaccess.thecvf.com/content/CVPR2024/papers/Fan_Evidential_Active_Recognition_Intelligent_and_Prudent_Open-World_Embodied_Perception_CVPR_2024_paper.pdf#page=1), CVPR 2024, studies sequential evidence and uncertainty. [Han et al.](https://arxiv.org/abs/2204.11423) develop dynamic evidential fusion across views. [Madan et al.](https://arxiv.org/abs/2007.08032) examine generalization across category and viewpoint combinations. These studies motivate the controls for reliability and spatial coverage.

### Components and training

[He et al., Deep Residual Learning](https://arxiv.org/abs/1512.03385), [Liu et al., A ConvNet for the 2020s](https://arxiv.org/abs/2201.03545), [Liu et al., Swin Transformer](https://arxiv.org/abs/2103.14030) and [Oquab et al., DINOv2](https://arxiv.org/abs/2304.07193) describe the model families. The [TorchVision ResNet50 documentation](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet50.html) distinguishes initialization recipes. The [Meta ViT code](https://github.com/facebookresearch/dinov2/blob/main/dinov2/models/vision_transformer.py) and [checkpoint registry](../../strict_views/backbones/common.py) identify the implementation details.

[Kirillov et al., Segment Anything](https://arxiv.org/abs/2304.02643), [van Hasselt et al., Double Q-learning](https://arxiv.org/abs/1509.06461), [Wang et al., Dueling Network Architectures](https://proceedings.mlr.press/v48/wangf16.html) and [Guo et al., On Calibration of Modern Neural Networks](https://proceedings.mlr.press/v70/guo17a.html) document the segmentation, reinforcement-learning and calibration components.

### Project records

The [policy results](../results/README.md), [leakage audit](../leakage_audit/README.zh-CN.md), [split definition](../strict_views/split.json), [classifier transfer](../gate_transfer/README.zh-CN.md), [matched conflicts](../conflict_pairs/README.zh-CN.md) and [four-backbone archive](README.md) provide the code and numerical evidence for this report. All percentages and intervals in the results sections refer to this project’s runs.
