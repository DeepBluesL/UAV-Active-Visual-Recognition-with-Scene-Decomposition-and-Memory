# UAV Active Visual Recognition with Scene Decomposition and Memory

**English | [简体中文](README.zh-CN.md)**

Where should a UAV move, how far should it travel, and when should it stop observing an occluded target? This project builds a discrete active viewing environment from UEVAVD multiview images and combines **SAM scene decomposition, GRU memory, and deep reinforcement learning** to balance vehicle recognition against movement cost.

This independent research implementation follows the [UEVAVD paper, arXiv v1](https://arxiv.org/abs/2411.04348v1). It includes four learned policies, three reference policies, and a complete workflow for training, evaluation, and trajectory verification across five random seeds. **This is not the authors' official code and does not claim to reproduce the paper's results exactly.**

## Four backbones and a change in the decision rule

**[English research report (PDF)](docs/backbone_study/UEVAVD_Report.pdf) · [Read online](docs/backbone_study/REPORT.md) · [Results and reproduction](docs/backbone_study/README.md) · [Offline comparison tool](docs/backbone_study/explorer.html)**

We crossed ResNet50 V2, ConvNeXt-Tiny, Swin-T and DINOv2 ViT-S/14 on the same buffered-X trajectories. The primary test kept the historical labels and source gate fixed. Under two verifier masks, ConvNeXt-Tiny gained **0.17 percentage points** over ResNet50 V2, with a paired 95% interval of **[−0.05, +0.45]**. This falls short of the planned stability criterion.

On clean crops the historical classifier proposed the truth on just 83.75% of paths. Allowing all five labels while keeping the same ConvNeXt scores raised accuracy from 83.13% to 91.30%. A Swin-T upstream and a ConvNeXt verifier reached 95.17% by combining five-way scores. At 16-pixel detail on both inputs, training the verifier head across resolutions improved that combination from 51.06% to 78.99%. These are exploratory results on 20 hard scenes excluding true Hatchback, with fixed paths and three seeds. The report includes the failed DINOv2 recipe, optimization controls, the original reproduction and the data audit.

Run `./run_backbone_study.ps1` with Python 3.11+ and NumPy to recount the published results without images or GPU weights.

## Can a simple rule explain the gate?

When two views disagree, the learned gate decides whether to keep the previous prediction or accept the new one. The Pickup rule rejects a new Pickup prediction whenever the stored prediction is a different class.

We replayed identical trajectories from the ResNet18 controller on the hard split using three seeds (42–44) and a 40 m budget. **Changing the classifier changes which trajectories contain conflicting predictions.** Requiring both classifiers to encounter a conflict at the same start reduced the agreement gap from **10.32 to 3.84 percentage points**.

| Hard split, buffered X | ResNet18 | ResNet50 |
|---|---:|---:|
| Gate–rule agreement on each classifier's own conflicts | 72.19% | 82.51% |
| Gate–rule agreement on 6,072 shared conflicts | 79.33% | 83.17% |
| Pickup rule accuracy across all 45,375 runs | 76.17% | 81.14% |
| Gate accuracy across all 45,375 runs | 77.70% | 82.48% |

Agreement measures whether the two decisions match, even when both are wrong. Accuracy measures whether the final prediction is correct. Both test splits had been examined previously, so these results are exploratory.

### When the Conflicts Change

The [paired evidence study](docs/conflict_pairs/README.zh-CN.md) follows the first conflicting prediction on each shared path. Of 6,072 hard runs where both classifiers encountered a conflict, only 2,186 (36.00%) had the same ordered labels at the same step. On those events, the matched gates chose different actions 11.71% of the time.

When transferring a gate trained with ResNet18 to ResNet50 on ResNet18 trajectories, sorting each probability vector improved accuracy by 1.66 percentage points across nine seed pairs. Excluding Hatchback reduced the gain to 0.24 points, with a background-group interval spanning zero. Run `./run_conflict_pairs.ps1` to recount the study from the included records.

The [Hatchback exclusion study](docs/reliable_gate/README.zh-CN.md) traces 2,003 of the 2,259 net gains to Hatchback. On the other four classes, adding a crop verifier to the sorted gate raised hard accuracy from 81.35% to 82.65% across all nine seed pairs. The verifier alone reached 82.66%. Reusing existing raw and SAM features instead raised accuracy to 81.71%, but the gain was uncertain when we also excluded Hatchback from downstream training. Run `./run_reliable_gate.ps1` to recount both comparisons.

The [RQ4 experiment](docs/rq4/README.zh-CN.md) changes only the detail available to the crop verifier. Reducing the crop from 128 to 16 pixels cost the verifier 4.99 percentage points on the same four classes. Fusion lost 1.03 points. At 32 pixels, fusion beat the verifier by 1.42 points and the sorted gate by 0.73 points. At 8 pixels, it matched the gate within 0.01 points. Run `./run_rq4.ps1` to verify the paired results and equal-area occlusion controls.

The [adaptive fusion study](docs/adaptive_fusion/README.zh-CN.md) tests whether disagreement can guide verifier weights. Across five equally weighted resolutions, score-based routing reached 81.824% versus 81.849% for a constant fitted on training data. Adding crop sharpness raised accuracy to 82.105%. Sharpness alone as the weight predictor reached 82.137%, and the joint model showed no clear advantage over the constant on occlusions. Run `./run_adaptive_fusion.ps1` for a paired recount.

The [paired occlusion study](docs/semantic_evidence/README.zh-CN.md) tests spatial support, agreement between views and cross-checks of the proposed classes. Under center and corner masks, the extended model reached 82.051% versus 82.121% for the previous model and 82.289% for a direct sum. A one-sided mask experiment shows why discarding the occluded view can hurt. Run `./run_semantic_evidence.ps1` to reproduce the comparisons.

### Research reports

- [Classifier transfer](docs/gate_transfer/README.zh-CN.md) compares training targets, two controllers and trajectories truncated to equal move counts.
- [Gate ablations](docs/gate_shift/README.zh-CN.md) investigate why agreement fell from 97.90% in the historical experiment to 72.19% under the stricter split.
- The [leakage audit](docs/leakage_audit/README.zh-CN.md) motivated a [buffered spatial split](docs/strict_views/README.zh-CN.md) with 82 training scenes, 50 historical test scenes and at least 20 m of separation along X.

### Recompute the transfer results

Run these commands from the repository root with Python 3.11 or later and NumPy. The archived predictions and trajectories are included. No GPU, dataset download or model weights are needed.

```bash
python -m strict_views.transfer_report
python -m strict_views.path_report
python -m strict_views.verify_transfer
```

On PowerShell, `./run_gate_transfer.ps1` runs all three checks.

## Features

- **Active viewing environment:** 605 discrete viewpoints per scene, six movement directions, 10–40 m step lengths, and a STOP action.
- **Scene decomposition:** actual SAM inference with bounding box and point prompts preserves target RGB while replacing surrounding segmented regions with reproducible random grayscale values.
- **Observation memory:** a GRU encodes the causal observation sequence within each episode; online and target hidden states are reconstructed from complete episode prefixes during training.
- **Policy learning:** Double DQN with value, direction advantage, and step length advantage branches, valid action masking, and explicit movement and decision costs.
- **Ablation studies:** controlled comparisons with and without SAM or GRU under the same classifier, starting viewpoints, rewards, and action budget.
- **Auditable experiments:** five random seeds, fixed final checkpoints, training/test curves, paired statistics, full trajectory exports, and independent verification.
- **Visualization:** offline HTML reports, viewing trajectories, success/failure examples, SAM previews, and generalization gap plots.

Viewpoint changes are simulated using an offline multiview dataset. Unreal Engine and AirSim are not required to run the project.

## Method

```mermaid
flowchart LR
    A[Current RGB view and target bbox] --> B[SAM scene decomposition]
    B --> C[Frozen ResNet50 encoder]
    A --> D[Original target crop and ResNet18 classifier]
    C --> E[Image and bbox feature fusion]
    E --> F[GRU observation memory]
    F --> G[Value / direction / step length Q branches]
    G --> H[Valid action selection]
    H --> I[Move or STOP]
    I --> A
    D --> J[Recognition metrics and environment rewards]
```

SAM images are used only by the **policy encoder**. Recognition results and rewards for every policy come from the same frozen classifier applied to **target crops from the original images**. Policies do not access ground truth classes, scene IDs, or classifier scores from unvisited viewpoints. Ground truth classes are used for training rewards and evaluation; ground truth bounding boxes provide the known target location.

| Policy | Policy input | GRU | Action selection |
|---|---|---|---|
| Stationary | — | — | Stop immediately |
| Sweep | Current original-view classifier output | — | Ascend, then scan laterally; stop by confidence |
| Random | Current original-view classifier output | — | Random valid moves, preferring unvisited positions; stop by confidence |
| MAP | Original RGB and bbox | No | Learn direction, step length, and stopping |
| Memo-MAP | Original RGB and bbox | Yes | Learn direction, step length, and stopping |
| SAM-MAP | SAM-decomposed RGB and bbox | No | Learn direction, step length, and stopping |
| IBE-MAP | SAM-decomposed RGB and bbox | Yes | Learn direction, step length, and stopping |

The 2048-dimensional image features are projected to 512 dimensions and concatenated with a 32-dimensional bbox embedding. Memory policies process the resulting 544-dimensional features with a single-layer GRU of hidden size 544, followed by a projection to a 512-dimensional state. See the [environment protocol](map_baseline/PROTOCOL.md) and [SAM/GRU protocol](ibe_map/PROTOCOL.md) for implementation details; these supporting documents are currently in Chinese.

## Results across five random seeds

These are results from the completed local experiments, reported as **mean ± sample standard deviation** across five seeds. Each policy is evaluated on the same 25 hard scenes × 605 starting viewpoints, giving 15,125 episodes per seed.

| Policy | Accuracy (%) ↑ | Mean discounted return ↑ | Mean travel distance (m) ↓ |
|---|---:|---:|---:|
| Stationary | 76.89 ± 0.00 | 0.2689 ± 0.0000 | 0.00 ± 0.00 |
| Sweep | **92.33 ± 0.00** | 0.2584 ± 0.0000 | 30.21 ± 0.00 |
| Random | 87.93 ± 0.14 | 0.2278 ± 0.0008 | 24.80 ± 0.14 |
| MAP | 89.11 ± 1.41 | 0.3247 ± 0.0049 | 11.03 ± 1.66 |
| Memo-MAP | 88.96 ± 0.81 | **0.3290 ± 0.0034** | 9.97 ± 1.06 |
| SAM-MAP | 90.14 ± 0.81 | 0.3182 ± 0.0018 | 14.96 ± 0.95 |
| IBE-MAP | **90.54 ± 0.93** | 0.3259 ± 0.0042 | 14.01 ± 1.42 |

Stationary and Sweep are deterministic references, rather than five independent training runs. Random varies across evaluation seeds; the four learned policies vary across training seeds. Travel distance measures movement cost and should be interpreted together with accuracy and return.

IBE-MAP has the highest mean accuracy among the four learned policies, while Sweep has the highest accuracy overall. The paired IBE-MAP−MAP accuracy difference is **+1.43 percentage points**, with a **95% t interval of [+0.29, +2.56]**. The paired return difference is +0.00124, with an interval of [−0.00372, +0.00619], which includes zero. Memo-MAP has the highest mean return. These results do not establish that SAM+GRU consistently outperforms the baselines on every metric.

Seeds are `42, 43, 44, 45, 46`. The 20 formal training runs each request 300,000 episodes and completed 6,000,364 episodes in total. Original independent verification records cover 440 curve points, 135 final metric groups, and 3,630,000 final evaluation trajectories. There are only five seeds, and paired comparisons are not corrected for multiple testing. Intervals describe training randomness under the fixed scenes and upstream models.

![Hard split recognition accuracy curves](docs/results/curve_hard_accuracy.png)

![Hard split discounted return curves](docs/results/curve_hard_return_mean.png)

The repository includes a [machine-readable statistical summary](docs/results/metrics.json), [raw curve data](docs/results/curves.json), and [result file notes](docs/results/README.md). The full statistical procedure is documented in [MULTISEED.md](ibe_map/MULTISEED.md). The notes and detailed protocol are currently in Chinese. Large trajectory files, models, and observation caches are excluded from Git and can be regenerated using the workflow below.

## Budgeted observation value and evidence gating

A new supervised stage learns **when another observation is worth its movement cost** and whether to **retain, replace, or fuse** visual evidence. Development uses 90 training scenes and a separate 10-scene internal validation set; frozen choices are followed by full 100-scene retraining across five seeds. All comparisons enforce the same 0/10/20/40/60 m distance caps and also report actual distance.

On the hard benchmark with a **40 m cap**, gain-based movement with final-view recognition achieves **90.70%** at **14.51 m** average travel. A learned evidence gate on the **exact same paths** achieves **91.84%**. The joint gain-and-gate controller achieves **91.66%** at **12.35 m**. At a 60 m cap, the corresponding gated readouts reach **93.72%** and **93.58%**, with mean travel **17.77 m** and **14.93 m**. These are fixed-scene five-seed means, not equal-realized-distance claims.

The experiment independently verifies **4,537,500 episodes** across 300 rollout artifacts, including budget constraints and all per-step gate choices. See the [method and runnable workflow](active_evidence/README.md), [predeclared protocol](active_evidence/PROTOCOL.md), [results and paired statistics](docs/active_evidence/report.md), and [earlier evidence-fusion diagnostic](diagnostics/README.md). Run `python -m active_evidence.experiment` followed by `python -m active_evidence.verify` and `python -m active_evidence.report`, or use `run_active_evidence.ps1`.

The method predicts one-step benefit, uses frozen upstream models and GT boxes, and changes the learning objective relative to the historical RL reference. The simple/hard benchmarks were previously inspected during exploratory diagnosis; these results do not establish untouched-scene generalization or state-of-the-art performance.

Follow-up ablations reuse the 90/10/100 scene protocol and seeds 42–46; full-feature controls exactly reproduce the original checkpoints. On matched hard-40 m trajectories, the three-way gate improves over the binary gate by 0.037 pp (95% CI [−0.016, +0.090]), which does not establish that fusion is necessary. See the [ablation findings](docs/active_evidence_ablations/FINDINGS.md) and [report](docs/active_evidence_ablations/report.md); run `run_active_evidence_ablations.ps1`. The no-embedding condition retains frozen classifier probabilities, bbox and position.

## End-to-end ResNet50 comparison

The completed 300,000-episode reference is **seed-42 MAP**, with a matched BF16 frozen MAP control. At the user's request, all other nine full end-to-end jobs, including SAM+GRU, were cancelled; completed frozen runs are retained. See the [MAP completion record](e2e_map/CURRENT.md) and [verified MAP reference](docs/e2e_map_reference/README.md). This single-seed MAP result cannot establish stable improvement or determine the effect on SAM+GRU. The [original full protocol](e2e_map/README.md) is preserved separately.

The completed E2E run reached 300,005 episodes with no AMP-skipped updates. Compared with its matched frozen control, simple accuracy was 95.00% versus 91.06%, and hard accuracy was 91.99% versus 90.02%. Hard discounted return rose from 0.3253 to 0.3562, while distance rose slightly from 11.96 m to 12.16 m. All 211,750 evaluation trajectories passed independent verification. [Execution optimizations and short GPU tests](e2e_map/PERFORMANCE.md) are recorded separately from these policy results.

A [small SAM+GRU continuation](e2e_map/GRU_QUICK.md) completed on 2026-10-24 uses seed 42 and 5,000 episodes per arm. E2E versus matched frozen hard accuracy is **87.54% versus 85.42%**, return **0.2849 versus 0.2691**, and distance **12.58 versus 13.55 m**. Simple accuracy is lower (**84.46% versus 86.45%**), so improvement is mixed. GRU parameter-update checks and **90,750 trajectories** passed verification. The compressed exploration schedule and short budget prevent a fair comparison with the 300k MAP above; see the [short-run report](docs/gru_quick_reference/README.md).

## Installation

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

If you need a specific CUDA build, install a compatible PyTorch build first, then the remaining dependencies. The project implements ResNet18/ResNet50 locally and includes a subset of SAM model source files. The torchvision, transformers, and segment-anything pip packages are not required.

## Dataset preparation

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

Raw images, the dataset paper PDF, and model weights are not distributed with this repository. Dataset and upstream weight usage remains subject to the terms of their respective sources.

## Reproduce the experiments

Run these commands from the repository root in the activated Python environment. The first run needs internet access to download official ImageNet and SAM pretrained weights. Prepare the dataset before starting.

### 1. Train the classifier and prepare original-view caches

```bash
python demo/classifier.py --epochs 8
python -m map_baseline.features
```

The classifier uses an 80%/20% training/validation split within each class of `train_605`. This internal validation set contains neighboring unoccluded views and does not measure generalization to independent scenes. The trained classifier is then frozen and shared by all policies.

### 2. Prepare SAM, scene decomposition, and policy features

```bash
python ibe_map/bootstrap_sam.py
python -m ibe_map.features --batch-size 1
```

SAM uses the official pretrained ViT-B checkpoint. The bootstrap script verifies the pinned model source against `third_party/segment_anything/SOURCE.json`, downloads weights, and records their hash. A batch size of 1 reduces GPU memory usage; increase it if your device allows. Preprocessing covers 150 × 605 = 90,750 observations, reuses valid caches, and can resume scene decomposition from completed batches.

### 3. Run the existing regression checks

```bash
python -m unittest map_baseline.test_environment ibe_map.test_recurrence ibe_map.test_sam ibe_map.test_sam_attention ibe_map.test_snapshots ibe_map.test_multiseed
```

Checks cover environment boundaries and rewards, causal GRU prefixes and episode resets, SAM randomization, attention equivalence, checkpoints, and statistics across seeds. This command does not run full training or trajectory evaluation.

### 4. Train and evaluate across five seeds

```bash
python -m ibe_map.multiseed --stage all
python -m ibe_map.verify_multiseed
python -c "from ibe_map.multiseed_report import render_report; print(render_report('output/ibe_multiseed/summary.json', 'output/ibe_multiseed'))"
```

The `all` stage fixes the experiment identity, trains every model, evaluates learning curves, performs final evaluation and trajectory verification for each seed, and aggregates the statistics. Defaults are four learned policies × five seeds, 300,000 episodes per run, and checkpoints every 30,000 episodes. All training finishes before hard-test curves are evaluated. Final metrics use the checkpoint at the final episode budget; the best point on a test curve is never selected.

On Windows, after preparing the data and caches above, you can also use the PowerShell runner:

```powershell
.\run_multiseed.ps1 -Python (Get-Command python).Source

# For separate stages, run train / curves / final / summarize in order
.\run_multiseed.ps1 -Stage train -Python (Get-Command python).Source

# Rebuild plots from an existing summary.json
.\run_multiseed.ps1 -Stage report -Python (Get-Command python).Source
```

The scripts' default Python path comes from the original experiment machine. Pass `-Python` explicitly on other machines. Use a new `--out` / `-Out` directory when changing seeds, budgets, source code, or caches to avoid mixing experiment identities. Interrupted training jobs restart from initialization; exact continuation from optimizer state is not implemented.

### 5. Run the lightweight heuristic demo

After training the classifier, you can first run a smaller demonstration:

```bash
python demo/run_demo.py
```

The default report is `output/demo/report.html`. This demo compares Stationary, Random, and Sweep without SAM, GRU, or learned policies. Its starting viewpoints and decision conventions differ from the main experiment. Historical notes are preserved in [README-DEMO.md](README-DEMO.md), in Chinese; those results are not directly comparable with the five-seed table above.

## Experimental protocol and outputs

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

## Repository structure

```text
demo/                         Classifier and historical heuristic demo
map_baseline/                 Discrete environment, MAP, feature caches, and tests
ibe_map/                      SAM, GRU, ablations, multiseed experiments, and verification
e2e_map/                      Trainable ResNet50, matched BF16 controls, and audited comparison
third_party/segment_anything/ Pinned SAM model source, provenance, and license
docs/results/                 Published statistics and curves
docs/e2e_map_reference/       Verified single-seed MAP reference and short performance tests
requirements-*.txt            Dependencies for each experiment stage
run_*.ps1                     Windows experiment runners
README.md                     English documentation (default)
README.zh-CN.md               Simplified Chinese documentation
README-DEMO.md                Historical demo notes
```

## Reproduction scope and limitations

- **SAM is not fine-tuned:** the available dataset copy lacks pixel-level target segmentation annotations, and the authors' fine-tuned weights were not available. The project uses official pretrained ViT-B and does not report segmentation accuracy against ground truth masks.
- **Backbone training is reported separately:** the historical results above use frozen ResNet50 features. The end-to-end comparison trains ResNet50 while keeping pretrained BatchNorm running statistics fixed. Both experiments share the same frozen ResNet18 recognition outputs.
- **Target boxes are given:** dataset ground truth bounding boxes replace online detection and tracking.
- **Motion is offline and discrete:** the environment does not simulate flight dynamics, collisions, energy consumption, or localization errors. Path length is the Euclidean distance of grid movements.
- **Some details are implementation choices:** Q-branch composition, SAM surrounding-point sampling, and cached randomization are explicitly documented local choices and are not claimed to match the authors' unpublished implementation exactly.
- **Statistical scope is limited:** five-seed intervals do not estimate uncertainty from new scenes, classifier retraining, or SAM fine-tuning, and do not replace real flight validation.

The [MAP protocol](map_baseline/PROTOCOL.md), [SAM/GRU protocol](ibe_map/PROTOCOL.md), and [five-seed notes](ibe_map/MULTISEED.md) preserve the experimental rationale in Chinese. Single-seed descriptions in the first two protocols refer to historical stages. The current main results are those in this README and the five-seed notes.

## References and attribution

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
