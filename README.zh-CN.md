# When the Conflicts Change

**主动视觉中的证据选择与配对评估** · 基于 UEVAVD 的无人机车辆识别

[English](README.md) · **简体中文**

[英文报告 · PDF](docs/backbone_study/UEVAVD_Report.pdf) · [在线阅读](docs/backbone_study/REPORT.md) · [实验表格](docs/backbone_study/tables/) · [离线交互对照](docs/backbone_study/explorer.html) · [复现指南](docs/backbone_study/README.md)

无人机从遮挡中看到一辆车，再移动一次可能看得更清楚，也可能得到完全不同的分类结果。**有限的航程该用在哪个方向？前后两次观察冲突时该相信哪一次？如果所有视角的第一预测都错了，还能认对吗？**

我们从 [Jiang 等人的 UEVAVD 论文](https://arxiv.org/abs/2411.04348v1) 出发，重建主动观察环境，比较七种移动策略，再沿同一条轨迹回放，单独研究视觉证据如何影响最终判断。正确类别可能在每次观察中都排第二，而排第一的类别不断变化。保留五类分数并跨视角汇总，就有机会找回这条持续出现的线索。

![From a sequence of views to a vehicle label](docs/backbone_study/figures/pipeline.png)

## 三组对照如何解释识别收益

我们在 hard 场景中排除真实类别为 Hatchback 的样本，固定飞行轨迹，分别改变验证网络、候选范围和验证器训练数据。差值以百分点表示，方括号内为配对 95% 区间。

| 实验干预 | 对照 | 改动后 | 差值 [95% 区间] |
|---|---:|---:|---:|
| 遮挡下固定候选，验证器从 ResNet50 V2 换成 ConvNeXt-Tiny | 82.656% | 82.826% | +0.171 [−0.053, +0.452] |
| 固定清晰图像的 ConvNeXt 分数，从历史分类器提名的类别扩展到五类 | 83.13% | 91.30% | +8.17 [+5.99, +10.43] |
| 两路均降至 16 像素，验证头从清晰图训练改为混合分辨率训练 | 51.06% | 78.99% | +27.94 [+23.37, +32.17] |

**不同输入条件下，限制识别效果的因素也不同。** 图像清晰时，上游分类器决定哪些答案有机会被选中。两路同时丢失细节时，验证头在训练中见过哪些分辨率更加关键。第一行是预先设定的骨干主对照，后两行是围绕机制开展的后续实验。

## 快速复算

完整克隆仓库后，在根目录使用 Python 3.11 及以上版本和 NumPy 运行以下命令。第一步在 CPU 上核验归档预测、计数、区间和逐帧决策，第二步从预测重新计算结果。两步均无需原图、GPU 或预训练权重。

```powershell
./run_backbone_study.ps1 -Stage verify -Python python
./run_backbone_study.ps1 -Stage recount -Python python
```

[实验指南](docs/backbone_study/README.md) 提供跨平台 Python 命令、流式推理示例和完整 GPU 训练流程。下载 [explorer.html](docs/backbone_study/explorer.html) 后在本地打开，即可按评估子集和模型组合查看 448 组配对结果。

## 1. 从 UEVAVD 重建主动识别任务

[原始数据集](https://github.com/Leo000ooo/UEVAVD_dataset) 包含 150 个仿真场景，每个场景有 605 个视点，共 **90,750 个标注视图**。另有 3,025 张 `train_605` 独立车辆图像。五个类别各对应一个车辆模型。系统根据标注框观察目标，可沿六个方向移动 10–40 米或停止，最多移动五次、观察六次。这个设置衡量同一批车辆跨视角、跨背景的识别能力。

我们用分支 Q 网络实现 MAP，并分别引入两项改动。SAM 为移动策略分解场景，GRU 在不同时间步之间传递历史信息。移动策略对照始终使用原始 RGB 目标裁剪计算识别分数。

| 策略 | 策略输入 | GRU | 行动方式 |
|---|---|---|---|
| Stationary | — | — | 原地停止 |
| Sweep | 当前原图分类输出 | — | 先升高再横向扫描，按置信度停止 |
| Random | 当前原图分类输出 | — | 随机合法移动、优先未访问位置，按置信度停止 |
| MAP | 原始 RGB 与 bbox | 否 | 学习方向、步长与停止 |
| Memo-MAP | 原始 RGB 与 bbox | 是 | 学习方向、步长与停止 |
| SAM-MAP | SAM 分解 RGB 与 bbox | 否 | 学习方向、步长与停止 |
| IBE-MAP | SAM 分解 RGB 与 bbox | 是 | 学习方向、步长与停止 |

### 原始划分下的移动策略对照

每个种子在 25 个 hard 场景的 15,125 个起点上评估。下表为五种子的均值 ± 样本标准差。Stationary 与 Sweep 为确定性策略。

| 策略 | 准确率（%）↑ | 平均折扣回报 ↑ | 平均移动距离（m）↓ |
|---|---:|---:|---:|
| Stationary | 76.89 ± 0.00 | 0.2689 ± 0.0000 | 0.00 ± 0.00 |
| Sweep | **92.33 ± 0.00** | 0.2584 ± 0.0000 | 30.21 ± 0.00 |
| Random | 87.93 ± 0.14 | 0.2278 ± 0.0008 | 24.80 ± 0.14 |
| MAP | 89.11 ± 1.41 | 0.3247 ± 0.0049 | 11.03 ± 1.66 |
| Memo-MAP | 88.96 ± 0.81 | **0.3290 ± 0.0034** | 9.97 ± 1.06 |
| SAM-MAP | 90.14 ± 0.81 | 0.3182 ± 0.0018 | 14.96 ± 0.95 |
| IBE-MAP | **90.54 ± 0.93** | 0.3259 ± 0.0042 | 14.01 ± 1.42 |

### 移动、记忆与最终判决

在种子 42–46 上，IBE-MAP 比 MAP 平均高 **1.43 个百分点** [0.29, 2.56]，平均多走 2.98 米。Sweep 以 30.21 米取得 92.33% 的准确率，Memo-MAP 的折扣回报最高。为了衡量再走一步是否值得，我们进一步学习每次移动的预期收益。

在 40 米预算下，[收益驱动策略](docs/active_evidence/report.md) 平均移动 14.51 米，按末帧判断的准确率为 90.70%。门控可以保留、替换或融合证据，**沿完全相同的轨迹达到 91.84%**。联合决策以 12.35 米达到 91.66%。[二路门控消融](docs/active_evidence_ablations/FINDINGS.md) 显示，增加融合动作的额外收益为 +0.037 个百分点 [−0.016, +0.090]。

<details>
<summary>策略训练曲线、端到端对照与实验记录</summary>

![Hard accuracy](docs/results/curve_hard_accuracy.png)
![Discounted return](docs/results/curve_hard_return_mean.png)

[五种子归档](docs/results/README.md) 覆盖 20 次训练和 3,630,000 条评估轨迹。[种子 42 的 MAP 端到端对照](docs/e2e_map_reference/README.md) 在 30 万回合下将 hard 准确率从 90.02% 提至 91.99%。[5,000 回合的 SAM+GRU 预实验](docs/gru_quick_reference/README.md) 在 hard 上为 87.54% 对 85.42%，在 simple 上为 84.46% 对 86.45%。

[MAP](map_baseline/PROTOCOL.md) · [SAM / GRU](ibe_map/PROTOCOL.md) · [Multi-seed](ibe_map/MULTISEED.md) · [Budgeted observation](active_evidence/README.md) · [Ablations](docs/active_evidence_ablations/report.md)

</details>

## 2. 核查背景重合与视点泄露风险

预印本表 I 中的场景编号范围存在交叠。我们将每类 30 个场景按训练、简单测试、困难测试分为互斥的 20、5、5 个场景。[数据审计](docs/leakage_audit/README.zh-CN.md) 随后发现两种可能影响评估的线索。

- **背景重复。** 训练集与简单测试集之间有六对场景背景高度相似。3,630 对同视点图像在目标框外的像素均方根误差全部低于 5（8 位像素），每对场景中的车辆类别均不同。我们保留所有 50 个测试场景，隔离 18 个关联训练场景，剩余 82 个用于训练。
- **位置捷径。** 在训练规模相同、种子为 42 时，随机划分视点后，仅凭相机坐标和目标框几何信息就能在 hard 可见帧上达到 89.32%。沿 X 轴设置缓冲带后，该值降至 27.12%，同期 RGB 裁剪识别从 94.51% 变为 87.45%。

[三折空间划分](docs/strict_views/README.zh-CN.md) 使训练与测试视点的 X 坐标至少相隔 20 米。分类器、移动策略与证据选择器共用同一空间分区。下文的证据选择实验采用这一严格协议。

![Buffered spatial folds](docs/backbone_study/figures/split.png)

## 3. 门控与 Pickup 规则的一致率为何变化

当新预测为 Pickup 且与记忆中的类别冲突时，Pickup 规则保留旧预测。重建划分后，门控与规则的一致率从 **97.90% 降至 72.19%**。一致率统计两者采取相同动作的比例，也包含一起选错的情况。严格划分下，门控在 hard 上的准确率为 77.70%，最近可见帧为 76.99%。

1. **遇到的冲突变了。** 沿相同轨迹，ResNet18 和 ResNet50 对应的门控在各自冲突上的一致率为 72.19% 和 82.51%。限定到两者都出现冲突的 6,072 次运行，差距从 10.32 缩小到 3.84 个百分点。其中只有 2,186 次在同一步出现顺序相同的候选类别。[配对事件](docs/conflict_pairs/README.zh-CN.md)
2. **训练监督变了。** 固定评估输入，训练分数沿用严格分类器，仅切换生成正确性标签的分类器，一致率就从 78.36% 变为 72.19%。[训练消融](docs/gate_shift/README.zh-CN.md)
3. **迁移收益集中于一个类别。** 将概率排序后，门控从 ResNet18 迁移到 ResNet50 的准确率提高 1.66 个百分点。2,259 次净纠正中有 2,003 次来自 Hatchback（88.7%）。排除该类后剩余 +0.24 个百分点 [−0.25, +0.77]。[跨策略迁移](docs/gate_transfer/README.zh-CN.md) · [类别分析](docs/reliable_gate/README.zh-CN.md)

### 分支分歧能否决定融合权重？

将[验证器输入细节](docs/rq4/README.zh-CN.md)从 128 降到 16 像素，验证器单独使用时损失 4.99 个百分点，融合后损失 1.03 个百分点。五档分辨率等权平均时，[基于分支分数的自适应加权](docs/adaptive_fusion/README.zh-CN.md)达到 81.824%，训练集拟合的固定权重为 81.849%，仅用清晰度预测权重为 82.137%。在[等面积遮挡](docs/semantic_evidence/README.zh-CN.md)下，直接相加达到 82.289%，扩展空间模型为 82.051%。因此，四骨干对照统一采用直接相加作为基准。

## 4. 相同轨迹上的四组视觉骨干对照

我们回放 ResNet18 控制器（`active18`，40 米）在 20 个非 Hatchback 的 hard 场景上的轨迹。12,100 个起点各有三个目标种子（42–44），共 **36,300 条轨迹记录**。门控实验将三个源种子与三个目标种子交叉配对。各方法共用 19 个背景组，进行 10,000 次配对重采样。五类打分时仍保留 Hatchback 输出。

### 固定候选类别

[主实验](docs/backbone_study/PLAN.md) 固定历史 ResNet50 V1 给出的候选。冻结的编码器将裁剪图映射到单位向量，类别平衡的岭回归头为每一类打分，并在留出的背景上校准温度。两个类别冲突时，门控给出接受新预测与保留旧预测的分数差，验证器给出两个视角上的平均类别分数差，两者之和决定保留哪个类别。下表对中心和四角两种遮挡的最终准确率取平均，遮挡均覆盖验证器输入的 25%。

| 验证器 | 单用验证器 | 直接相加 | 联合加权 | 直接相加相对 V2（百分点） |
|---|---:|---:|---:|---:|
| ResNet50 V2 | 82.784% | 82.656% | 82.958% | — |
| ConvNeXt-Tiny | 82.791% | **82.826%** | **83.037%** | +0.171 [−0.053, +0.452] |
| Swin-T | 82.544% | 82.788% | 82.942% | +0.132 [−0.024, +0.314] |
| DINOv2 ViT-S/14 | 81.090% | 82.213% | 82.277% | −0.443 [−0.842, −0.065] |

V2 指 TorchVision 的 ImageNet-1K V2 初始化。DINOv2 采用无寄存器版本，将同一张 128 像素裁剪图缩放到 126 像素。ConvNeXt 在九组种子配对中的八组领先 V2，背景组区间跨零。在首次冲突且恰有一个候选正确的 5,663 个事件中，除清晰视图外再保留中心被遮挡的视图，使 ConvNeXt 的选择准确率提高 6.98 个百分点。

### 更换上游分类器

![Rows are upstream classifiers and columns are verifiers](docs/backbone_study/figures/matrix.png)

矩阵的行表示提出候选类别的分类器，列表示验证器。清晰输入和统一训练方案下，将两个角色一起从 V2 换成 Swin-T，准确率从 **84.18% 升至 90.95%**。新增覆盖的路径贡献 +9.03 个百分点，失去覆盖的路径损失 2.81 个百分点，两者都覆盖的路径贡献 +0.55 个百分点。[DINOv2 优化对照](docs/backbone_study/OPTIMIZATION.md) 为编码器与分类头设置不同学习率，将其对角线结果从 29.27% 提高到 78.81%。

## 5. 找回从未排第一的正确类别

对每条轨迹，我们在去重后的可见视点上平均 ConvNeXt 的类别分数。随后分别在曾经排第一的候选中、全部五类中选取得分最高者。两次判决共用同一组分数。覆盖率表示正确类别至少被提名一次的轨迹比例。

| 提名分类器 | 覆盖率 | 限定候选 | 全部五类 | 变化（百分点） |
|---|---:|---:|---:|---:|
| ResNet50 V1 | 83.75% | 83.13% | 91.30% | +8.17 [+5.99, +10.43] |
| Swin-T | 91.95% | 91.12% | 91.30% | +0.185 [−2.082, +2.441] |

历史分类器下，放开候选纠正 4,420 次错误，引入 1,453 次错误，**净增加 2,967 次正确判决**。19 个背景组全部改善。Pickup、Sedan、Sportscar 和 SUV 分别提高 8.12、14.42、4.33 和 5.82 个百分点。另一项对照限定在 15,625 条具有多个可见视点的路径上，跨视角汇总比只用最近一次观察提高 5.02 个百分点。

## 6. 两路同时丢失细节时如何训练

查看组合矩阵后，我们选择 Swin-T 的平均对数概率与 ConvNeXt-Tiny 的平均类别分数相加，在五类中判决。清晰输入下，排除真实 Hatchback 后准确率为 **95.17%**，全部 hard 场景为 **94.93%**。针对两路图像同步退化，我们只重新拟合验证头，让清晰、32 像素和 8 像素输入各占三分之一权重。

| 两路输入细节 | 清晰训练 | 混合训练 | 变化（百分点） |
|---|---:|---:|---:|
| 128 px | 95.17% | 94.98% | −0.20 [−0.66, +0.22] |
| 64 px | 90.56% | 92.69% | +2.12 [+0.80, +3.58] |
| 32 px | 80.43% | 91.72% | +11.29 [+7.35, +15.76] |
| **16 px** | **51.06%** | **78.99%** | **+27.94 [+23.37, +32.17]** |
| 8 px | 20.68% | 65.33% | +44.65 [+35.24, +54.17] |

拟合时没有使用 16 像素输入。在这一档，16 种骨干组合全部改善。Swin-T 与 ConvNeXt 在三个种子上分别提高 24.50、27.86、31.46 个百分点。只调整温度达到 51.64%，只更换回归系数达到 79.11%。[分辨率消融](docs/backbone_study/RESOLUTION.md) 将主要收益定位到验证头从退化图像中学到的分类信息。

![Resolution response](docs/backbone_study/figures/resolution.png)

轨迹回放让各方法看到完全相同的证据。两组测试场景均参与过开发分析。下一步可以预留全新的车辆实例和背景，由检测器生成目标框，并将固定轨迹回放与允许控制器自主选路的闭环实验并列评估。

## 7. 代码与复现路径

- [移动环境](map_baseline/) · [场景分解与记忆](ibe_map/) · [端到端对照](e2e_map/) · [观察收益](active_evidence/)
- [空间划分与门控](strict_views/) · [骨干与流式推理](strict_views/backbones/) · [校验清单](docs/backbone_study/checksums.json)

<details>
<summary>从原始图像复现最初的五种子移动策略对照</summary>

### 安装

建议使用 Python 3.12 和支持当前 PyTorch 版本的 NVIDIA CUDA 环境。完整 SAM 预处理和五种子实验建议在 GPU 上运行。依赖文件声明最低版本，不是跨平台锁定环境；原实验使用 Python 3.12、PyTorch `2.14.0+cu130`。固定种子不保证跨硬件逐位相同。

```bash
git clone https://github.com/DeepBluesL/UAV-Active-Visual-Recognition-with-Scene-Decomposition-and-Memory.git
cd UAV-Active-Visual-Recognition-with-Scene-Decomposition-and-Memory
python -m venv .venv
```

激活环境：Windows PowerShell 使用 `.\.venv\Scripts\Activate.ps1`；Linux/macOS 使用 `source .venv/bin/activate`。随后安装依赖：

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements-ibe.txt
```

如需特定 CUDA 构建，先根据硬件安装匹配的 PyTorch，再安装其余依赖。原始策略实验自行实现 ResNet18/ResNet50，并使用仓库内的 SAM 模型源码子集，无需安装 torchvision、transformers 或 segment-anything pip 包。

### 数据准备

从 [UEVAVD 作者仓库](https://github.com/Leo000ooo/UEVAVD_dataset) 提供的入口下载多视角图像和 `train_605`，解压并整理为：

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

数据集图像由仿真生成，覆盖 Hatchback、Pickup、Sedan、Sportscar、SUV 五类车辆。本实现使用场景 1–150，每场景读取 `bboxes.json` 中的 605 个视点；场景 00 和未配标注的额外图像不进入策略实验。`train_605` 共 3,025 张分类裁剪图。

每类连续 30 个场景按 20/5/5 划分，合计 **100 train / 25 simple / 25 hard**。准确场景清单由 `map_baseline.environment` 定义。坐标遵循 AirSim NED：`z < 0`，高度为 `-z`，上升使 z 减小。空 bbox 表示目标不可见，分类输出为 Unknown。

原始图像、数据集论文 PDF 和完整骨干权重不随仓库上传；数据与上游权重的使用遵循各自来源条款。

### 从零复现实验

以下命令均在仓库根目录、已激活的 Python 环境中执行。首次运行需要联网下载官方 ImageNet 和 SAM 预训练权重；数据必须先按上述结构准备好。

#### 1. 训练分类器并准备原图观察缓存

```bash
python demo/classifier.py --epochs 8
python -m map_baseline.features
```

分类器在 `train_605` 内按类别做 80%/20% 训练/验证划分。内部验证来自相邻无遮挡视角，不能作为独立场景泛化性能。之后固定分类器供全部策略共享。

#### 2. 准备 SAM、场景分解与策略特征

```bash
python ibe_map/bootstrap_sam.py
python -m ibe_map.features --batch-size 1
```

SAM 使用官方预训练 ViT-B，bootstrap 脚本根据 `third_party/segment_anything/SOURCE.json` 校验固定版本模型源码，下载权重并记录哈希。`--batch-size 1` 用于降低显存占用，可按设备增大。预处理覆盖 150 × 605 = 90,750 个观察，支持复用有效缓存和按已完成批次恢复分解进度。

#### 3. 运行已有回归检查

```bash
python -m unittest map_baseline.test_environment ibe_map.test_recurrence ibe_map.test_sam ibe_map.test_sam_attention ibe_map.test_snapshots ibe_map.test_multiseed
```

检查环境边界和奖励、GRU 因果前缀与回合重置、SAM 随机化、注意力等价性、检查点及跨种子统计。此命令不执行完整训练与轨迹评估。

#### 4. 五随机种子训练与评估

```bash
python -m ibe_map.multiseed --stage all
python -m ibe_map.verify_multiseed
python -c "from ibe_map.multiseed_report import render_report; print(render_report('output/ibe_multiseed/summary.json', 'output/ibe_multiseed'))"
```

`all` 依次固定实验身份、训练全部模型、评估训练曲线、执行最终评估与逐种子轨迹核验，再汇总统计。默认四种学习策略 × 五个种子，每次 300,000 回合，每 30,000 回合保存检查点。所有训练完成后才评估 hard 曲线；最终指标固定使用最后预算的模型，不按测试曲线选最佳模型。

Windows 也可用一键脚本，在上述数据和缓存准备完成后执行：

```powershell
.\run_multiseed.ps1 -Python (Get-Command python).Source

## 分阶段执行时，依次使用 train / curves / final / summarize
.\run_multiseed.ps1 -Stage train -Python (Get-Command python).Source

## 从已有 summary.json 重建图表
.\run_multiseed.ps1 -Stage report -Python (Get-Command python).Source
```

现有 PowerShell 脚本的默认 Python 路径来自原实验机器；在其他机器请显式传入 `-Python`。修改种子、预算、源码或缓存时，通过 `--out` / `-Out` 指定新目录，避免混用实验身份。中断训练的任务会重新初始化重训，不提供优化器状态的精确续训。

#### 5. 轻量规则演示

完成分类器训练后，可以先运行较小规模演示：

```bash
python demo/run_demo.py
```

默认生成 `output/demo/report.html`。该演示比较原地、随机与规则扫描，不使用 SAM、GRU 或学习策略，且起点与决策口径不同。历史说明保留于 [README-DEMO.md](README-DEMO.md)，其结果不与当前五种子主表直接混比。

### 实验协议与输出

动作集合为 24 个移动动作加一个 STOP，越界动作在选择前屏蔽。每回合最多 5 次决策，第五次仍可移动后结束，因此最多访问 6 个观察位置。折扣因子为 0.9；终止成功奖励 +0.5、失败 −0.5；非终止惩罚 −0.1；每移动 10 m 再扣 0.02。成功要求目标可见、top-1 正确且真实类别分数严格大于 0.2。

训练使用 Adam `1e-4`、batch 256、64 个并行环境、100,000 transition replay、2,048 transition warmup 和每 500 次更新同步 target。GRU 样本携带完整回合前缀；终止不 bootstrap，padding 不产生 loss。固定三次移动的诊断控制移动次数，不等于相同米数预算。

| 本地生成路径 | 内容 |
|---|---|
| `output/demo/classifier.pt` | 共享车辆分类器 |
| `output/map/cache/` | 原图特征、分类输出及数据身份 |
| `output/ibe_map/cache/` | SAM 分解图特征与对应身份 |
| `output/ibe_map/decomposed/` | 分解图与预处理进度 |
| `output/ibe_map/sam_preview/` | 实际 mask、提示点与预览 |
| `output/ibe_multiseed/run_manifest.json` | 种子、预算、协议、源码与缓存哈希 |
| `output/ibe_multiseed/seed_<seed>/<policy>/train/` | 初始化、中间/最终模型及训练日志 |
| `output/ibe_multiseed/seed_<seed>/evaluation/` | 每种子指标、CSV、压缩轨迹及核验 |
| `output/ibe_multiseed/summary.json` | 完整跨种子统计和配对比较 |
| `output/ibe_multiseed/summary_verification.json` | 跨种子独立核验记录 |
| `output/ibe_multiseed/report.html` | 本地离线报告 |

缓存与 checkpoint 校验分类器、编码器、SAM、数据位置、预处理及文件哈希；数据迁移或预处理变更后应重新准备缓存和实验。示例轨迹为评估后的解释样例，主表统计使用全部共同起点。

</details>

完整四骨干训练从上述缓存出发，依次生成严格划分的像素、门控迁移特征和融合记录。按[从图像重建的步骤](docs/backbone_study/README.md#rebuild-from-images)配置视觉和拟合环境，再运行 [PowerShell 入口](run_backbone_study.ps1) 的 `images` 或 `all` 阶段。

## 参考与署名

[期刊论文](https://doi.org/10.1109/LRA.2025.3566604) · [方法与参考文献](docs/backbone_study/REPORT.md#24-sources-and-relation-to-prior-work)

本项目参考 Jiang 等人的 UEVAVD 工作：[论文 arXiv v1](https://arxiv.org/abs/2411.04348v1)、[作者数据仓库](https://github.com/Leo000ooo/UEVAVD_dataset)。使用数据时请引用原论文。

```bibtex
@article{jiang2024uevavd,
  title={UEVAVD: A Dataset for Developing UAV's Eye View Active Object Detection},
  author={Jiang, Xinhua and Liu, Tianpeng and Liu, Li and Liu, Zhen and Liu, Yongxiang},
  journal={arXiv preprint arXiv:2411.04348},
  year={2024},
  doi={10.48550/arXiv.2411.04348}
}
```

SAM 来自 [Meta Segment Anything](https://github.com/facebookresearch/segment-anything)，固定 commit 为 `dca509fe793f601edb92606367a655c15ac00fdf`，上游模型源码及 Apache-2.0 许可证保留在 [third_party/segment_anything](third_party/segment_anything)。ImageNet 初始化权重由 PyTorch 官方下载源提供。数据、第三方代码和权重保留各自权利；本仓库暂未为自有代码指定额外开源许可证。
