# When the Conflicts Change

**[English faculty report (PDF)](UEVAVD_Report.pdf) · [Read on GitHub](REPORT.md) · [Offline comparison tool](explorer.html) · [Result tables](tables/)**

This study changes the visual verifier, the classifier proposing labels and the final decision rule separately. All four model families see the same fixed UEVAVD paths. Download the HTML file and open it locally to select an ordered model pair and population. All 448 paired contrasts are embedded. The file needs no network connection.

## What the controls show

The main population is the hard panel excluding true Hatchback. The controller is the historical ResNet18-based active18 policy with a 40 m cap. All 12,100 starts from 20 scenes are evaluated with three target seeds. Intervals use 10,000 paired draws of 19 background groups. The following rows have different estimands.

| Contrast | Control | Alternative | Difference in percentage points [95% interval] |
| --- | ---: | ---: | ---: |
| Primary masked two-proposal test, ConvNeXt-Tiny vs ResNet50 V2 | 82.656% | 82.826% | +0.171 [−0.053, +0.452] |
| Clean unit fusion, change both V2 roles to Swin-T | 84.18% | 90.95% | +6.77 [+3.82, +9.78] |
| Same ConvNeXt logits, historical proposals vs all five classes | 83.13% | 91.30% | +8.17 [+5.99, +10.43] |
| Same expansion with common-recipe Swin-T proposals | 91.12% | 91.30% | +0.185 [−2.082, +2.441] |
| Swin-T and ConvNeXt, both inputs at 16 pixels, change verifier training | 51.06% | 78.99% | +27.94 [+23.37, +32.17] |

The primary interval includes zero. The historical proposal pool contains the truth on 83.75% of paths. With Swin-T proposals the same ceiling is 91.95%. Directly combining log probabilities and verifier logits gave 95.17% on clean crops for Swin-T with ConvNeXt-Tiny. The mixed-detail head reached 94.98% on clean crops. This pair and subsequent repair were analyzed after observing the original grid.

![Accuracy for the 16 upstream and verifier pairings](figures/matrix.png)

DINOv2’s original fine-tuning recipe failed. Its diagonal clean unit accuracy rose from 29.27% to 78.81% with separate learning rates. The original and supplementary recipes remain in the archive. V2 in this study means the TorchVision ResNet50 ImageNet-1K V2 initialization. DINOv2 is Meta ViT-S/14 without register tokens.

The original paper, dataset, implementation choices and leakage investigation are documented in [sections 2–10 of the report](REPORT.md). The five classes correspond to five simulated vehicle assets. The controller uses given boxes. Both evaluation panels were previously inspected. These experiments measure changes on fixed paths. They cannot establish generalization to new vehicles or the result of retraining a policy.

## Recount a clean checkout

Run from the repository root with Python 3.11 or newer and NumPy. The checked-in packets include predictions and numerical fit records. A recount does not load images, download weights, import PyTorch or train a model. Extract the full repository so the historical reference files remain in their original locations.

```powershell
./run_backbone_study.ps1 -Stage verify -Python python
./run_backbone_study.ps1 -Stage recount -Python python
python -m unittest strict_views.backbones.test_backbones
```

The short verification checks [file digests](checksums.json), independently accumulates the primary counts, verifies seed grids and intervals, and compares the streaming API with batch predictions. The sensitivity tables count positive and tied seed pairs using integer totals before any averaging. Recomputed numeric estimates allow at most 1e−10 absolute error from floating-point reductions. Digests, record structure, counts and flags must match exactly. The full recount runs those checks after rebuilding all tables from recorded predictions. It additionally scores the [training-only pilot](pilot/README.zh-CN.md). On platforms without PowerShell, execute the following modules in order.

```bash
python -m strict_views.backbones.endpoints
python -m strict_views.backbones.events
python -m strict_views.backbones.crossed
python -m strict_views.backbones.diagnostics
python -m strict_views.backbones.expand
python -m strict_views.backbones.stress
python -m strict_views.backbones.resolution
python -m strict_views.backbones.verify
python -m strict_views.backbones.tables
python -m strict_views.backbones.explorer
python -m docs.backbone_study.pilot.score
```

The [primary plan](PLAN.md) and [optimization follow-up](OPTIMIZATION.md) predate the new held-scene scores. The [diagnostic note](DIAGNOSTICS.md) sets out controls for pooling and recipe effects. [Candidate width and weighting](EXTENSION.md), [assignment of degradation](STRESS.md) and [multiresolution fitting](RESOLUTION.md) document the order of later exploratory tests. These local documents have no external registration timestamp.

## Reading the results

| Table | Rows describe | Useful fields |
| --- | --- | --- |
| [Verifier replacement](tables/verifiers.csv) | Fixed historical proposals, two scales and both transfer directions | unit, fixed, adaptive, joint and unit change from V2 |
| [Classifier replacement](tables/classes.csv) | Common fine-tuning, split learning rates, frozen isolated heads and historical models | Coverage ceiling, first, latest, probability mean, gate and clean or masked unit |
| [Candidate width](tables/width.csv) | Top k at every distinct visible visit, then union | Mean candidate count, coverage and change from k = 1 |
| [Five-class fusion](tables/five.csv) | Decisions across all labels, only verifier degraded | Equal, fixed and learned score ratios |
| [Branch stress](tables/stress.csv) | Degrade upstream, verifier or both | Relative sharpness, entropy confidence and learned rules |
| [Resolution training](tables/resolution.csv) | Same path and upstream logits, crossed head and temperature | original, augmented, head_only and temperature_only |
| [Hardware](tables/hardware.csv) | Normalized crop through encoder on one RTX 5090 D | Batch-one CUDA latency, parameter storage and extra peak allocation |

Rates are percentages. Effects and interval bounds are percentage points. A blank comparison is unavailable. Each source gate keeps its own memory. The rules that omit the gate have no source-seed variation. Linear upstream probes are deterministic per X band. Their repeated columns pair to the three path seeds. Active50 uses the historical ResNet50 controller. Vertical uses the fixed elevation policy. “Hard no hatch” excludes the true class only at evaluation. “Omit hatch train” also removes that class during downstream fitting.

The files ending in `.json.gz` are gzip-compressed JSON. They contain full precision, correction counts and seed effects. Read them directly or use the small helper below.

```python
from strict_views.backbones.common import PAPER
from strict_views.backbones.verify import dataset

e = dataset(PAPER, "endpoints")
main = e["all_train"]["native"]["active18"]["18to50"]["hard_no_hatch"]
print(main["masks"]["convnext"]["delta"]["vs_v2"])
c = dataset(PAPER, "crossed")
print(c["historical"]["r50"]["active18"]["hard_no_hatch"]["convnext"]["pool"])
```

### Numerical packet layout

- [Main manifest](manifest.json) records encoder signatures, source hashes and the clean gate replay error. Each encoder NPZ holds float32 scores indexed by input scale, training regime, intervention, start and label. The order is native then 224, all then omitted, and 128, 64, 32, 16, 8, center, corners. There are 30,250 evaluation views, 29,039 visible. Zero rows mark invisible inputs.
- [Fit record](fits.json) and `heads.npz` supply calibrated context heads and 288 sets of source-specific fusion fits. [Classifier records](classifiers.json), `proposals.npz` and `gates.npz` supply target probabilities and ordered-pair decisions for seeds 42, 43 and 44. Family order is V2, ConvNeXt, Swin and DINOv2.
- The [optimization manifest](optimization/manifest.json) links the two supplementary training arms. The [five-way fits](five_fits.json) use only the ResNet18 source for learned weights. The [stress inputs](stress_inputs.json) retain the six additional upstream interventions. The [augmented heads](resolution_fits.json) use the original held-background folds. No test labels are needed by the inference interfaces.
- The absolute view ID is 605 times the zero-based scene index plus the local grid index. The archived row order is the sorted union of simple and hard scenes. The [protocol](../../strict_views/protocol.py) gives the grid and the class order Hatchback, Pickup, Sedan, Sportscar, SUV.

## Use the streaming decision rule

This NumPy example accepts five calibrated logits and optional upstream probabilities per observed crop. Use a fresh memory for each trajectory. Unknown outputs use −1. The local view index runs from 0 to 604. The online API ignores exact revisits and invisible observations.

```python
from strict_views.backbones.readout import ViewReadout

memory = ViewReadout()
memory.observe(0)
memory.observe(1, [0, 1, 5, 0, 0], [0.1, 0.7, 0.1, 0.05, 0.05])
memory.observe(2, [0, 2, 0, 0, 0], [0.1, 0.7, 0.1, 0.05, 0.05])
assert memory.decide()["restricted"] == 1
assert memory.decide()["open"] == 2
```

With original checkpoints and the vision environment, use [CropVerifier and CommonProposer](../../strict_views/backbones/inference.py). The released linear heads only need the matching frozen pretrained model. The full upstream model requires a local training run. The following function consumes already visible, cropped RGB arrays of shape [N, 128, 128, 3] and type uint8 from a single X test band.

```python
from strict_views.backbones.inference import CommonProposer, CropVerifier
from strict_views.backbones.readout import ViewReadout

def predict_episode(crops, views, mixed_detail=False):
    memory = ViewReadout()
    if len(views) == 0:
        return memory.decide()
    classifier = CommonProposer("swin", 42, views[0])
    verifier = CropVerifier("convnext", views[0], augmented=mixed_detail)
    p = classifier.predict(crops, views)
    z = verifier.score(crops, views)
    for view, logits, prob in zip(views, z, p):
        memory.observe(view, logits, prob)
    return memory.decide()
```

The `combined` output maximizes the sum of mean verifier logits and mean upstream log probabilities. The `open` output uses the verifier alone. The `restricted` output uses the same scores with the visited top-1 labels as support. The [image audit](crop_audit.json) records raw-crop checks.

## Rebuild from images

The original [UEVAVD dataset](https://github.com/Leo000ooo/UEVAVD_dataset), pretrained networks, per-scene features and intermediate checkpoints stay local. The training workflow was executed with two CUDA environments. The vision environment used Python 3.10, PyTorch 2.8.0+cu129, TorchVision 0.23.0+cu129, timm 1.0.19, scikit-learn 1.7.2 and NumPy 2.1.2. The fitting environment used Python 3.12, PyTorch 2.14.0+cu130, NumPy 2.5.2, scikit-learn 1.9.1 and threadpoolctl. Recorded versions identify the tested systems. For an exact audit on a different system, use the archived recount.

1. Follow [dataset preparation and feature generation](../../README.md). The strict runs use the verified pixel cache in `output/strict_views/pixels` and the original and SAM scene caches in `output/map` and `output/ibe_map`.
2. The image-only check uses the strict pixel cache and the published heads. Full training also needs the earlier strict runs, gate transfer features, reliable gate checkpoints and out-of-background fusion rows. Their entry points are [strict views](../../run_strict_views.ps1), [gate transfer](../../run_gate_transfer.ps1), [reliable gates](../../run_reliable_gate.ps1), [detail tests](../../run_rq4.ps1) and [adaptive fusion](../../run_adaptive_fusion.ps1). Consult their linked protocols for prerequisite data. Original cache digests are enforced. A rebuilt parent producing different bytes requires its own experimental lineage.
3. The following commands download only missing official model files and check [SHA-256 digests](../../strict_views/backbones/common.py). Supply the appropriate interpreters. The all stage starts from the parent caches described above and writes outputs under `output/backbone_study`. It leaves the published evidence intact.

```powershell
./run_backbone_study.ps1 -Stage images -VisionPython 'vision-env/python.exe'
./run_backbone_study.ps1 -Stage all -Python 'fit-env/python.exe' -VisionPython 'vision-env/python.exe'
```

The individual module sequence is in [run_backbone_study.ps1](../../run_backbone_study.ps1). The report figures can be rebuilt with `python -m strict_views.backbones.figures` using Matplotlib. The command `python -m strict_views.backbones.report_pdf` uses ReportLab to render the English Markdown source to `output/pdf`. The published PDF uses Arial and Georgia. A bundled font fallback is available when those fonts are absent.
