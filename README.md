# When the Conflicts Change

**Paired Evaluation of Evidence Selection in Active Vision** · UAV recognition on UEVAVD

**English** · [简体中文](README.zh-CN.md)

[English report · PDF](docs/backbone_study/UEVAVD_Report.pdf) · [Read online](docs/backbone_study/REPORT.md) · [Tables](docs/backbone_study/tables/) · [Offline explorer](docs/backbone_study/explorer.html) · [Reproduction guide](docs/backbone_study/README.md)

A UAV sees a partly hidden vehicle. It can spend its remaining flight budget on another view, but the new image may suggest a different class. **Where should it move, which observations should it keep, and what if no view ranked the correct class first?**

We reconstructed the active viewing task from [Jiang et al., UEVAVD](https://arxiv.org/abs/2411.04348v1), compared seven movement policies, and replayed their observations to isolate how visual evidence affects the final decision. On the same paths, a classifier can rank the correct class second in every view while its competitors change from view to view. Pooling scores across all five classes lets that consistent evidence count.

![From a sequence of views to a vehicle label](docs/backbone_study/figures/pipeline.png)

## Three experiments that explain the result

On the hard scenes excluding true Hatchback, we held the flight paths fixed and changed one part of the decision process at a time. Differences are percentage points with paired 95% intervals.

| Intervention | Before | After | Difference [95% interval] |
|---|---:|---:|---:|
| Fixed proposals under masks, ResNet50 V2 → ConvNeXt-Tiny verifier | 82.656% | 82.826% | +0.171 [−0.053, +0.452] |
| Same clean ConvNeXt scores, historical top-1 labels → all five classes | 83.13% | 91.30% | +8.17 [+5.99, +10.43] |
| Both branches at 16 pixels, clean → mixed-resolution verifier training | 51.06% | 78.99% | +27.94 [+23.37, +32.17] |

**The biggest constraint changed with the input.** On clean images, the upstream classifier determined which answers were available. When both branches lost detail, the training resolution of the verifier mattered most. The first row is the planned backbone comparison. The other two follow-ups investigate those mechanisms.

## Reproduce the results

From a full checkout, run the following in the repository root with Python 3.11+ and NumPy. Verification checks the archived predictions, counts, intervals and streaming decisions on CPU. Recount rebuilds the results from those predictions. Neither step needs images or pretrained weights.

```powershell
./run_backbone_study.ps1 -Stage verify -Python python
./run_backbone_study.ps1 -Stage recount -Python python
```

The [study guide](docs/backbone_study/README.md) includes Python commands for other platforms, an example of the streaming API and the full GPU workflow. Download [explorer.html](docs/backbone_study/explorer.html) and open it locally to browse 448 paired comparisons. Each selection shows the population, model roles and paired effects.

## 1. Reconstructing active recognition on UEVAVD

The [original dataset](https://github.com/Leo000ooo/UEVAVD_dataset) contains 150 simulated scenes × 605 viewpoints = **90,750 annotated views**, plus 3,025 isolated vehicle images in `train_605`. Each of the five classes uses one vehicle asset. Given the annotated box, the system observes a crop, moves 10–40 m along one of six directions or stops. Five moves allow up to six observations. This setup measures recognition across viewpoints and backgrounds of the same vehicles.

We implemented MAP with a branching Q-network and added two controls independently. SAM separates the scene into regions for the movement policy. A GRU carries observations across steps. The original RGB crop supplies the recognition score throughout the policy comparison.

| Policy | Policy input | GRU | Action selection |
|---|---|---|---|
| Stationary | — | — | Stop immediately |
| Sweep | Current original-view classifier output | — | Ascend, then scan laterally; stop by confidence |
| Random | Current original-view classifier output | — | Random valid moves, preferring unvisited positions; stop by confidence |
| MAP | Original RGB and bbox | No | Learn direction, step length, and stopping |
| Memo-MAP | Original RGB and bbox | Yes | Learn direction, step length, and stopping |
| SAM-MAP | SAM-decomposed RGB and bbox | No | Learn direction, step length, and stopping |
| IBE-MAP | SAM-decomposed RGB and bbox | Yes | Learn direction, step length, and stopping |

### Policies on the original split

Each seed covers 15,125 starts in 25 hard scenes. Values are means ± sample standard deviations across five seeds. Stationary and Sweep are deterministic.

| Policy | Accuracy (%) ↑ | Mean discounted return ↑ | Mean travel distance (m) ↓ |
|---|---:|---:|---:|
| Stationary | 76.89 ± 0.00 | 0.2689 ± 0.0000 | 0.00 ± 0.00 |
| Sweep | **92.33 ± 0.00** | 0.2584 ± 0.0000 | 30.21 ± 0.00 |
| Random | 87.93 ± 0.14 | 0.2278 ± 0.0008 | 24.80 ± 0.14 |
| MAP | 89.11 ± 1.41 | 0.3247 ± 0.0049 | 11.03 ± 1.66 |
| Memo-MAP | 88.96 ± 0.81 | **0.3290 ± 0.0034** | 9.97 ± 1.06 |
| SAM-MAP | 90.14 ± 0.81 | 0.3182 ± 0.0018 | 14.96 ± 0.95 |
| IBE-MAP | **90.54 ± 0.93** | 0.3259 ± 0.0042 | 14.01 ± 1.42 |

### Movement, memory and the final decision

Across seeds 42–46, IBE-MAP gained **1.43 points** over MAP [0.29, 2.56] and traveled 2.98 m farther on average. Sweep reached 92.33% at 30.21 m. Memo-MAP earned the highest discounted return. The trade-off motivated a supervised estimate of whether one more move would pay off.

With a 40 m cap, the [gain-based policy](docs/active_evidence/report.md) traveled 14.51 m and scored 90.70% using its final view. A gate that could keep, replace or combine observations reached **91.84% on exactly the same paths**. Jointly choosing motion and evidence reached 91.66% at 12.35 m. The [binary gate ablation](docs/active_evidence_ablations/FINDINGS.md) put the extra benefit of a fusion action at +0.037 points [−0.016, +0.090].

<details>
<summary>Policy training curves, end-to-end controls and experiment records</summary>

![Hard accuracy](docs/results/curve_hard_accuracy.png)
![Discounted return](docs/results/curve_hard_return_mean.png)

The [five-seed archive](docs/results/README.md) covers 20 training runs and 3,630,000 evaluation trajectories. The [seed-42 end-to-end MAP comparison](docs/e2e_map_reference/README.md) raised hard accuracy from 90.02% to 91.99% at 300k episodes. The [5k-episode SAM+GRU pilot](docs/gru_quick_reference/README.md) reached 87.54% versus 85.42% on hard and 84.46% versus 86.45% on simple.

[MAP](map_baseline/PROTOCOL.md) · [SAM / GRU](ibe_map/PROTOCOL.md) · [Multi-seed](ibe_map/MULTISEED.md) · [Budgeted observation](active_evidence/README.md) · [Ablations](docs/active_evidence_ablations/report.md)

</details>

## 2. Auditing backgrounds and camera positions

The scene ranges in Table I of the preprint overlap. We assigned each block of 30 scenes to 20 train, five simple and five hard scenes. The [audit](docs/leakage_audit/README.zh-CN.md) then found two ways a model could exploit the evaluation design.

- **Repeated backgrounds.** Six train–simple scene pairs showed nearly identical backgrounds. All 3,630 aligned image pairs had an outside-box RMSE below 5 on an 8-bit scale. The vehicles belonged to different classes. We kept all 50 test scenes and set aside 18 related training scenes, leaving 82 for training.
- **Location shortcuts.** On matched training sizes at seed 42, camera coordinates and box geometry alone scored 89.32% on visible hard frames with random positions. With a buffered X split, accuracy fell to 27.12%. RGB crop accuracy changed from 94.51% to 87.45%.

The [three spatial folds](docs/strict_views/README.zh-CN.md) keep training and test X coordinates at least 20 m apart. The classifier, movement policy and evidence selector follow the same spatial partition. The evidence selection experiments below use these folds.

![Buffered spatial folds](docs/backbone_study/figures/split.png)

## 3. Why agreement with the Pickup rule changed

The Pickup rule keeps the stored label when a new, conflicting prediction is Pickup. Agreement with the learned gate fell from **97.90% to 72.19%** after rebuilding the split. Agreement counts matching actions, including shared mistakes. On strict hard paths the gate reached 77.70% accuracy and the latest visible view reached 76.99%.

1. **The conflicts changed.** On identical paths, ResNet18 and ResNet50 gates agreed with the rule on 72.19% and 82.51% of their respective conflicts. Matching 6,072 starts with conflicts under both classifiers reduced the gap from 10.32 to 3.84 points. Only 2,186 shared the same ordered labels at the same step. [Paired events](docs/conflict_pairs/README.zh-CN.md)
2. **The supervision changed.** On fixed evaluation inputs with strict training scores, switching the classifier that supplied correctness labels moved agreement from 78.36% to 72.19%. [Training ablations](docs/gate_shift/README.zh-CN.md)
3. **The transfer gain concentrated in one class.** Sorting probabilities improved ResNet18 → ResNet50 gate transfer by 1.66 points. Hatchback accounted for 2,003 of 2,259 net corrections (88.7%). Excluding it left +0.24 points [−0.25, +0.77]. [Controller transfer](docs/gate_transfer/README.zh-CN.md) · [Class analysis](docs/reliable_gate/README.zh-CN.md)

### Can disagreement tell us how much to trust a view?

Reducing [verifier detail](docs/rq4/README.zh-CN.md) from 128 to 16 pixels cost the verifier 4.99 points and fusion 1.03. Across five equally weighted resolutions, [score-based routing](docs/adaptive_fusion/README.zh-CN.md) reached 81.824%, a fitted constant 81.849% and sharpness alone 82.137%. Under [equal-area masks](docs/semantic_evidence/README.zh-CN.md), direct addition reached 82.289% and the extended spatial model 82.051%. We therefore used direct addition as the common reference for the backbone study.

## 4. Four visual backbones on identical paths

We replayed the ResNet18 controller (`active18`, 40 m) on 20 hard scenes excluding true Hatchback. Each of 12,100 starts contributes three target seeds (42–44), giving **36,300 path records**. The gate study crosses three source seeds with three target seeds. We resampled 19 background groups together across methods 10,000 times. All five output classes stay available during five-way scoring.

### Fixed proposals

The [primary experiment](docs/backbone_study/PLAN.md) keeps the historical ResNet50 V1 proposals fixed. A frozen encoder maps each crop to a unit vector. A class-balanced ridge head scores all labels, with temperature calibrated on held-out backgrounds. When two labels conflict, the gate supplies an accept-minus-keep score and the verifier supplies the mean logit difference across both views. Their sum decides which label to keep. The table averages terminal accuracy over center and corner masks covering 25% of the verifier input.

| Verifier | Verifier alone | Direct sum | Joint weighting | Direct sum vs V2 (pp) |
|---|---:|---:|---:|---:|
| ResNet50 V2 | 82.784% | 82.656% | 82.958% | — |
| ConvNeXt-Tiny | 82.791% | **82.826%** | **83.037%** | +0.171 [−0.053, +0.452] |
| Swin-T | 82.544% | 82.788% | 82.942% | +0.132 [−0.024, +0.314] |
| DINOv2 ViT-S/14 | 81.090% | 82.213% | 82.277% | −0.443 [−0.842, −0.065] |

V2 denotes TorchVision ImageNet-1K V2 weights. DINOv2 uses the model without registers and a 126-pixel resize of the same 128-pixel crop. ConvNeXt led V2 in eight of nine seed pairs. The background interval includes zero. At 5,663 first conflicts with exactly one correct candidate, retaining a center-masked second source of evidence alongside the clear view improved ConvNeXt selection by 6.98 points.

### Changing the upstream classifier

![Rows are upstream classifiers and columns are verifiers](docs/backbone_study/figures/matrix.png)

Rows choose the classifier that proposes labels. Columns choose the verifier. With clean inputs and the common training recipe, changing both roles from V2 to Swin-T raised accuracy from **84.18% to 90.95%**. Newly covered paths contributed +9.03 points, lost coverage cost 2.81 and paths covered by both contributed +0.55. The [DINOv2 training control](docs/backbone_study/OPTIMIZATION.md) raised its diagonal result from 29.27% to 78.81% by assigning separate learning rates to the encoder and head.

## 5. Recovering a class that no view ranked first

For each path, we averaged ConvNeXt logits over distinct visible viewpoints. We then took the highest score either among labels proposed at least once or among all five labels. The same scores determine both predictions. Coverage measures how often the correct class appeared among the proposals.

| Proposer | Coverage | Restricted | All five | Change (pp) |
|---|---:|---:|---:|---:|
| ResNet50 V1 | 83.75% | 83.13% | 91.30% | +8.17 [+5.99, +10.43] |
| Swin-T | 91.95% | 91.12% | 91.30% | +0.185 [−2.082, +2.441] |

With historical proposals, expansion corrected 4,420 errors and introduced 1,453, a net **2,967 additional correct decisions**. All 19 background groups improved. Gains were +8.12 points for Pickup, +14.42 for Sedan, +4.33 for Sportscar and +5.82 for SUV. On 15,625 paths with multiple visible viewpoints, a separate comparison found a 5.02-point gain from pooling over the last view.

## 6. Training for detail loss in both branches

After examining the model grid, we combined Swin-T mean log probabilities with ConvNeXt-Tiny mean logits over all five classes. Clean accuracy reached **95.17%** on the four-class evaluation population and **94.93%** across all hard scenes. When both branches received degraded images, we refit only the verifier head with equal weight on clean, 32-pixel and 8-pixel inputs.

| Detail on both branches | Clean training | Mixed training | Change (pp) |
|---|---:|---:|---:|
| 128 px | 95.17% | 94.98% | −0.20 [−0.66, +0.22] |
| 64 px | 90.56% | 92.69% | +2.12 [+0.80, +3.58] |
| 32 px | 80.43% | 91.72% | +11.29 [+7.35, +15.76] |
| **16 px** | **51.06%** | **78.99%** | **+27.94 [+23.37, +32.17]** |
| 8 px | 20.68% | 65.33% | +44.65 [+35.24, +54.17] |

The head never saw 16-pixel inputs during fitting. At this resolution all 16 backbone pairings improved. Swin-T with ConvNeXt gained 24.50, 27.86 and 31.46 points across the three seeds. Recalibrating temperature alone reached 51.64%. Updating the coefficients alone reached 79.11%. The [resolution controls](docs/backbone_study/RESOLUTION.md) trace most of the improvement to what the verifier learned from degraded crops.

![Resolution response](docs/backbone_study/figures/resolution.png)

The replay holds routes fixed so every method sees the same evidence. Both evaluation panels informed development. A new test of transfer would reserve unseen vehicle instances and backgrounds, generate boxes with a detector, and let each controller choose its own route alongside fixed-path replay.

## 7. Code and reproduction paths

- [Movement environment](map_baseline/) · [SAM and memory](ibe_map/) · [End-to-end controls](e2e_map/) · [Observation value](active_evidence/)
- [Spatial split and gates](strict_views/) · [Backbones and streaming inference](strict_views/backbones/) · [Checksums](docs/backbone_study/checksums.json)

<details>
<summary>From raw images to the original five-seed policy comparison</summary>

### Installation

Python 3.12 and an NVIDIA CUDA environment compatible with your PyTorch installation are recommended. Use a GPU for full SAM preprocessing and the five-seed experiments. Dependency files specify minimum versions rather than a cross-platform lockfile; the original experiments used Python 3.12 and PyTorch `2.14.0+cu130`. Fixed seeds do not guarantee identical results across hardware.

```bash
git clone https://github.com/DeepBluesL/UAV-Active-Visual-Recognition-with-Scene-Decomposition-and-Memory.git
cd UAV-Active-Visual-Recognition-with-Scene-Decomposition-and-Memory
python -m venv .venv
```

Activate the environment with `.\.venv\Scripts\Activate.ps1` in Windows PowerShell or `source .venv/bin/activate` on Linux/macOS. Then install the dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements-ibe.txt
```

If you need a specific CUDA build, install a compatible PyTorch build first, then the remaining dependencies. The original policy workflow implements ResNet18/ResNet50 locally and includes a subset of SAM model source files. The torchvision, transformers, and segment-anything pip packages are not required.

### Dataset preparation

Download the multiview images and `train_605` using the links in the [official UEVAVD dataset repository](https://github.com/Leo000ooo/UEVAVD_dataset). Extract and arrange them as follows:

```text
dataset/
├── multiview_imgs/
│   ├── 00/
│   ├── 01/
│   │   ├── bboxes.json
│   │   └── x_..._y_..._z_..._tar_...png
│   ├── ...
│   └── 150/
└── train_605/
    ├── SM_Hatchback_17/
    ├── SM_Pickup_5/
    ├── SM_Sedan_01a_14/
    ├── SM_SportsCar_2/
    └── SM_SUV_01a_17/
```

UEVAVD contains synthetic images of five vehicle classes: Hatchback, Pickup, Sedan, Sportscar, and SUV. This implementation uses scenes 1–150 and reads the 605 annotated viewpoints in each scene's `bboxes.json`. Scene 00 and extra unannotated images are excluded from policy experiments. The classifier dataset, `train_605`, contains 3,025 cropped images.

Each block of 30 scenes for a vehicle class is split into 20/5/5 scenes, giving **100 train / 25 simple / 25 hard** scenes. Exact scene lists are defined in `map_baseline.environment`. Coordinates follow AirSim NED: `z < 0`, altitude is `-z`, and ascending decreases z. An empty bbox indicates an invisible target, whose classifier output is Unknown.

Raw images, the dataset paper PDF, and full backbone weights are not distributed with this repository. Dataset and upstream weight usage remains subject to the terms of their respective sources.

### Reproduce the experiments

Run these commands from the repository root in the activated Python environment. The first run needs internet access to download official ImageNet and SAM pretrained weights. Prepare the dataset before starting.

#### 1. Train the classifier and prepare original-view caches

```bash
python demo/classifier.py --epochs 8
python -m map_baseline.features
```

The classifier uses an 80%/20% training/validation split within each class of `train_605`. This internal validation set contains neighboring unoccluded views and does not measure generalization to independent scenes. The trained classifier is then frozen and shared by all policies.

#### 2. Prepare SAM, scene decomposition, and policy features

```bash
python ibe_map/bootstrap_sam.py
python -m ibe_map.features --batch-size 1
```

SAM uses the official pretrained ViT-B checkpoint. The bootstrap script verifies the pinned model source against `third_party/segment_anything/SOURCE.json`, downloads weights, and records their hash. A batch size of 1 reduces GPU memory usage; increase it if your device allows. Preprocessing covers 150 × 605 = 90,750 observations, reuses valid caches, and can resume scene decomposition from completed batches.

#### 3. Run the existing regression checks

```bash
python -m unittest map_baseline.test_environment ibe_map.test_recurrence ibe_map.test_sam ibe_map.test_sam_attention ibe_map.test_snapshots ibe_map.test_multiseed
```

Checks cover environment boundaries and rewards, causal GRU prefixes and episode resets, SAM randomization, attention equivalence, checkpoints, and statistics across seeds. This command does not run full training or trajectory evaluation.

#### 4. Train and evaluate across five seeds

```bash
python -m ibe_map.multiseed --stage all
python -m ibe_map.verify_multiseed
python -c "from ibe_map.multiseed_report import render_report; print(render_report('output/ibe_multiseed/summary.json', 'output/ibe_multiseed'))"
```

The `all` stage fixes the experiment identity, trains every model, evaluates learning curves, performs final evaluation and trajectory verification for each seed, and aggregates the statistics. Defaults are four learned policies × five seeds, 300,000 episodes per run, and checkpoints every 30,000 episodes. All training finishes before hard-test curves are evaluated. Final metrics use the checkpoint at the final episode budget; the best point on a test curve is never selected.

On Windows, after preparing the data and caches above, you can also use the PowerShell runner:

```powershell
.\run_multiseed.ps1 -Python (Get-Command python).Source

## For separate stages, run train / curves / final / summarize in order
.\run_multiseed.ps1 -Stage train -Python (Get-Command python).Source

## Rebuild plots from an existing summary.json
.\run_multiseed.ps1 -Stage report -Python (Get-Command python).Source
```

The scripts' default Python path comes from the original experiment machine. Pass `-Python` explicitly on other machines. Use a new `--out` / `-Out` directory when changing seeds, budgets, source code, or caches to avoid mixing experiment identities. Interrupted training jobs restart from initialization; exact continuation from optimizer state is not implemented.

#### 5. Run the lightweight heuristic demo

After training the classifier, you can first run a smaller demonstration:

```bash
python demo/run_demo.py
```

The default report is `output/demo/report.html`. This demo compares Stationary, Random, and Sweep without SAM, GRU, or learned policies. Its starting viewpoints and decision conventions differ from the main experiment. Historical notes are preserved in [README-DEMO.md](README-DEMO.md), in Chinese; those results are not directly comparable with the five-seed table above.

### Experimental protocol and outputs

The action set contains 24 movement actions and one STOP action. Invalid boundary-crossing actions are masked before selection. An episode allows at most five decisions; the fifth decision may still move before termination, so up to six observation positions can be visited. The discount factor is 0.9. Terminal success earns +0.5 and failure earns −0.5; nonterminal steps incur −0.1, with an additional −0.02 per 10 m traveled. Success requires a visible target, a correct top-1 prediction, and a true-class score strictly above 0.2.

Training uses Adam at `1e-4`, batch size 256, 64 parallel environments, a replay capacity of 100,000 transitions, a 2,048-transition warmup, and target synchronization every 500 updates. GRU samples retain complete episode prefixes; terminal transitions do not bootstrap and padding contributes no loss. The additional fixed-three-move diagnostic controls movement count, rather than equal distance traveled.

| Generated local path | Contents |
|---|---|
| `output/demo/classifier.pt` | Shared vehicle classifier |
| `output/map/cache/` | Original-view features, classifier outputs, and data identity |
| `output/ibe_map/cache/` | SAM image features and associated identity |
| `output/ibe_map/decomposed/` | Decomposed images and preprocessing progress |
| `output/ibe_map/sam_preview/` | Actual masks, prompt points, and previews |
| `output/ibe_multiseed/run_manifest.json` | Seeds, budgets, protocol, source hashes, and cache hashes |
| `output/ibe_multiseed/seed_<seed>/<policy>/train/` | Initial, intermediate, and final models; training logs |
| `output/ibe_multiseed/seed_<seed>/evaluation/` | Per-seed metrics, CSV, compressed trajectories, and verification |
| `output/ibe_multiseed/summary.json` | Full statistics across seeds and paired comparisons |
| `output/ibe_multiseed/summary_verification.json` | Independent verification across seeds |
| `output/ibe_multiseed/report.html` | Offline report |

Caches and checkpoints validate the classifier, encoder, SAM, data location, preprocessing, and file hashes. Rebuild caches and experiment outputs after relocating data or changing preprocessing. Example trajectories are selected after evaluation for interpretation; the main table uses all shared starting viewpoints.

</details>

Full backbone training builds on these caches, strict pixels, gate transfer features and fusion records. Follow [Rebuild from images](docs/backbone_study/README.md#rebuild-from-images) to prepare the vision and fitting environments before running the `images` or `all` stage of the [PowerShell runner](run_backbone_study.ps1).

## References and attribution

[Journal article](https://doi.org/10.1109/LRA.2025.3566604) · [Methods and bibliography](docs/backbone_study/REPORT.md#24-sources-and-relation-to-prior-work)

This project builds on UEVAVD by Jiang et al.: [arXiv v1 paper](https://arxiv.org/abs/2411.04348v1) and [official dataset repository](https://github.com/Leo000ooo/UEVAVD_dataset). Please cite the original paper when using UEVAVD.

```bibtex
@article{jiang2024uevavd,
  title={UEVAVD: A Dataset for Developing UAV's Eye View Active Object Detection},
  author={Jiang, Xinhua and Liu, Tianpeng and Liu, Li and Liu, Zhen and Liu, Yongxiang},
  journal={arXiv preprint arXiv:2411.04348},
  year={2024},
  doi={10.48550/arXiv.2411.04348}
}
```

SAM comes from [Meta Segment Anything](https://github.com/facebookresearch/segment-anything), pinned to commit `dca509fe793f601edb92606367a655c15ac00fdf`. Upstream model source and the Apache-2.0 license are preserved in [third_party/segment_anything](third_party/segment_anything). ImageNet initialization weights come from official PyTorch download endpoints. Data, third-party code, and weights retain their respective rights; no additional open-source license has yet been assigned to this project's own code.
