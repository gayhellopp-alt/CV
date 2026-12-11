# 真实自动提示误差下的伪装目标分割：SAM 解码器微调与一致性回退

> **Camouflaged Object Segmentation Under Real Automatic Prompt Errors: Joint Soft-Mask Prompted SAM Fine-Tuning and Adaptive Consistency Fallback**

> **🔥 V2 全面升级完成（P0 + P1 + P2，2026-12-11）**：已完成 **逐框面积自适应与空框放行门控回退（P0）**、**`Box + SINet Soft Mask` 联合提示微调 + 混合提示分布 + 膨胀门控回退（P1）**，以及 **COD 四大公认基准（`NC4K-test 1,021`、`COD10K-Clean 2,024`、`CAMO 250`、`CHAMELEON 76`）全量 5 组 × 3 随机种子一次性锁参盲测与显著性检验（P2）**：
> - **`NC4K-meta-test (1,021)`**：`Mixed-SM + ImgExpGate` 达 **`Dice 0.8181 ± 0.0007 (+2.23%)`、`BIoU 0.5566 (+5.90%)`、`mE 0.9048`、`MAE 0.0420`、`Sev 1.14%`**（相对旧 Row 4 Dice `+1.90%, p=2.56e-41`、BIoU `+4.15%, p=7.08e-45`）；严苛安全挡 `P0_AncImgArea` 将 `Sev` 压至 **`0.29% (3/1,021)`**，`P0_AncBoxArea_QE` 实现 **`ΔFP = -389.0`**。
> - **`COD10K-Clean (2,024)` 零样本跨域**：`Mixed-SM + ImgExpGate` 达 **`Dice 0.7702 ± 0.0006 (+3.62%)`、`BIoU 0.5597 (+8.39%)`、`wF 0.7333 (+5.36%)`、`MAE 0.0313 (-15%)`、`netTP +310.7`、`ΔFP -735.3`**（`NoFB` 达 **`0.7713 (+3.73%, p=3.83e-149)` / `BIoU 0.5614 (+8.55%, p=1.33e-227)`**），小目标 `<2%` 暴涨 **`+5.07%` Dice / `+7.54%` BIoU**，5 大生物超类 100% 单调正增益。
> - **`CAMO (250)` & `CHAMELEON (76)` 零样本跨域**：`Mixed-SM + ImgExpGate` 分别达 **`0.7983 (+1.16%) / BIoU 0.4611 (+4.10%)`** 与 **`0.8665 (+1.15%) / BIoU 0.5891 (+3.97%)`**，在 `CHAMELEON` 上更是全场唯一在 `NoFB` 下就超越 `SINet-V2` 的模型。
> - **Case 3（树枝变色龙 `ID=4212`）根因治愈**：从 Box-Only `NoFB` 吞树枝崩盘（`0.6005 / BIoU 0.3576`）跃升为 SoftMask `NoFB` 直接精修至 **`0.9697 / BIoU 0.8503`（比 SINet 再涨 `+5.91%` BIoU）**。
> - **P3 本地交互式演示 & 延迟实测**：V2 相对 V1 同场真实 `batch=1` 端到端仅增 **`+6.28 ms (+1.7%)`**、峰值显存零增加（`2,884.8 MB`）；双击 `launch_demo.bat` 或运行 `python app_gradio_demo.py` 即可在 `http://127.0.0.1:7860` 现场体验。
> - **👉 小组队友做 Pre PPT 必读入口**：**[TEAMMATE_PPT_STORYLINE_GUIDE.md](TEAMMATE_PPT_STORYLINE_GUIDE.md)**（10 分钟读懂完整科研叙事主线、全部锁盲测数据、14 页逐页 PPT 大纲与现成配图路径、4 人分工及 8 题答辩 Q&A 弹药库）。
> - **完整 4 基准 3-seed 总表**：[FINAL_EXPERIMENT_SUMMARY.md](FINAL_EXPERIMENT_SUMMARY.md) ｜ **全阶段进度与更新日志**：[PROJECT_PROGRESS_AND_CHANGELOG.md](PROJECT_PROGRESS_AND_CHANGELOG.md) ｜ **5 张 300 DPI 答辩主图**：`results/pre_figures/`。

![Case Progression: Box-Only vs SoftMask](results/pre_figures/fig1_case_progression_6col.png)
![Pareto Frontier Across 4 COD Benchmarks](results/pre_figures/fig2a_pareto_dice_4bench.png)

---

### V1 基线背景说明

本项目围绕**伪装目标分割（Camouflaged Object Segmentation, COD/COS）**中的实际部署痛点展开：当上游专用定位网络（冻结 `SINet-V2`）自动输出多连通域边界框并级联通用分割大模型（`SAM ViT-B`, `multimask_output=True`）时，上游不可避免地产生大量**纯背景误检空框**（占全部预测框 `17%–23%`）与**框几何畸变**。直接级联冻结 SAM 会因“框内必有前景”先验而疯狂脑补假阳性块，导致整体 `Dice` 反而低于上游 `SINet-V2`。

我们在**单张 RTX 4060 Laptop (8GB)** 约束下，冻结上游 `SINet-V2` 与 `SAM ViT-B` 90M 图像编码器，仅微调轻量级 `MaskDecoder`（**4.06M 参数**，峰值训练显存 **`1.3–1.4 GB`**），配合无需训练的掩码一致性回退机制，在 `NC4K` 开发集（600）、`NC4K` 锁盲测集（1,021）与零样本跨数据集 `COD10K-test`（纯净 2,024 / 官方 2,026）上完成了严格同控消融与端到端实测。

![End-to-End Accepted Refinement Win (NC4K-meta-dev ID=4650)](results/ppt_visuals/case5_refinement_accepted_by_fb.png)
*图 1（端到端通过回退门槛的完整成功案例，`NC4K-meta-dev ID=4650`）：上游 `SINet-V2` 漏掉右翼空洞并在左翼上方树皮处输出红框误检（`Dice 0.880, BIoU 0.386`）；冻结 SAM 与常规抖动框微调（`Jitter-NoEmpty`）均在红框内残留 `1,177–1,430 px` 假阳性块；引入真实误差与空框负监督的 `Real-Pred` 将该空框精准压至 **`0 px`**，且因一致性 `IoU=0.796 ≥ 0.70` 顺利通过回退门槛，最终交付 **`Dice 0.967 / BIoU 0.715`**（边缘 IoU 提升 **+32.8%**）。*

---

## 1. 核心发现一览（严格对齐定量证据）

1. **背景空框负监督是最干净、跨数据集一致生效的核心消融**：
   * 在严格共享同一批 `2,166` 个抖动 GT 正样本框、同初始权重、同 `3,945` 优化步与同选模规则（单种子 `seed=42`，`train_cal` 选模分别取 Ep 4 / Ep 8）的协议下，仅额外加入 `692` 个零前景背景空框负监督（`jitter_gt_matched` vs `jitter_gt_no_empty`）：
     * **无回退（`NoFB`）未匹配假阳性连通块增量（`ΔFP`）**：在 `NC4K-dev`、`NC4K-test`、`COD10K-test` 上分别从 **`+135 → -7`**、**`+183 → -52`**、**`+119 → -561`**；
     * **共享回退（`τ=0.70`）下**：三套评测集上加空框组的误报计数同样全线更低（`+80 → +9`、`+135 → +18`、`+58 → -176`），且 `BIoU / BF1 / wF` 同步跃升。
2. **微调相对冻结 SAM 的增益在同阈值下统计显著，但微调变体间差距较小**：
   * 在相同回退阈值 `τ=0.70` 下，`real_pred` 相对强基线 `Frozen SAM + FB(0.70)` 的 `Dice` 增益在 `NC4K-meta-test` 上为 **`+0.00565`**（95% Paired Bootstrap CI `[+0.00366, +0.00766]`），零样本迁移至 `COD10K-test` 上为 **`+0.00209`**（CI `[+0.00068, +0.00350]`）。
   * 相比空框比例对齐的抖动框 `jitter_gt_matched`，`real_pred` 在 `NC4K-test` 略领先（`+0.00085` SharedFB / `+0.0018` NoFB，多目标子集 `N=71` 无回退提升至 `+0.0389` vs `+0.0235`），在 `COD10K-test` 略落后（`-0.00176` SharedFB / `-0.0015` NoFB，但小目标子集 `<2%` 无回退以 `+0.0540` 居首）。因现有结果未做多种子方差与两组间逐图直接配对检验，二者细微排序差异暂不作强结论。
3. **一致性回退（`τ=0.70`）强力压住严重翻车，但存在清晰可量化的保守代价**：
   * 将 `real_pred` 的严重退化图数（$\Delta\text{Dice} \le -0.10$）在 `NC4K-test` 从 **`82 → 4`（`0.39%`）**、在 `COD10K-test` 从 **`156 → 7`（`0.35%`）**；
   * 明确代价在于固定高阈值对小目标与大修正幅度偏保守：`COD10K` 小目标 `Dice` 从 `0.5470` 降至 `0.5028`（低于冻结 SAM 同回退的 `0.5064`），`NC4K-test` 的 `ΔFP` 从 `-85` 回到 `+21`。因此本仓库所有报告均同时呈现 `NoFB`（纯解码器能力）与 `SharedFB`（安全交付系统）。
4. **轻量高效、端到端实测显存 < 3 GB**：
   * 在 RTX 4060 Laptop 上，真实 `batch=1`（无特征缓存）全链路中位耗时 **`271.2 ms/图`（`3.69 FPS`）**，峰值显存 **`2.82 GB`**；其中微调解码器 + 回退本身仅占 **`7.75 ms`（2.9%）**，88.8% 耗时位于冻结的 `SAM ViT-B` 图像编码器。

---

## 2. 系统架构与核心设计

```text
Input Image (H×W)
   │
   ├──► [Frozen SINet-V2 (352×352)] ──► Binary Mask M_sinet ──► 8-CC Box Extraction (top-8 boxes)
   │                                           │                            │
   └──► [Frozen SAM ViT-B Encoder (1024)] ─────┼────────────────► [Fine-Tuned MaskDecoder (m=3, 4.06M)]
                                               │                            │
                                               │                     Per-box best IoU branch
                                               │                     Union Mask M_sam & Prob
                                               ▼                            ▼
                                       IoU(M_sam, M_sinet) < τ (0.70) ?
                                          ├── Yes ──► Fallback to M_sinet (blocks severe deg)
                                          └── No  ──► Deliver Refined M_sam
```

### 关键技术细节
* **统一 5 类框归属规则**（`src/metrics_and_matching.py:assign_box_training_target`）：
  * `empty`：框内严格零语义 GT 前景像素 → 监督 3 路分支输出全零掩码（BCE）并回归 `IoU=0`；
  * `single_instance`：主导 GT 实例占框内前景 $\ge 80\%$、框覆盖该实例面积 $\ge 20\%$、且无次要实例暴露 $\ge 20\%$ → 按 SAM 官方 `m=3` 最小损失分支规则监督完整主导实例掩码（`BCE + SoftDice`）并回归 3 路真实二值 IoU；
  * `fg_unassigned` / `low_cov_fragment` / `ambiguous_multi`：均**跳过掩码与 IoU 损失**（不把极小 `<16px` 未保留实例误标为空框，也不强迫 `<20%` 局部碎片框脑补全图大物体）。
* **无填充 256×256 有效区监督**（`src/sam_utils.py:get_valid_256_shape`）：仅在 SAM 保持长宽比缩放后的有效左上角 `(h256, w256)` 区域计算损失，避免零填充区稀释梯度。
* **严格控制变量的 5 组训练模式**（`scripts/train_sam_decoder_m3.py`，纯 FP32、`AdamW lr=5e-5`、`batch_size=8`、`15 epochs / 3,945 steps`、`seed=42`）：
  1. `jitter_gt_no_empty`：仅 2,166 个抖动 GT 正样本框（无空框负样本）；
  2. `jitter_gt_matched`：同批 2,166 抖动正框 + 692 个按真实空框比例（24.2%）与尺寸池采样的零前景空框；
  3. `jitter_gt_paired`：与真实预测框逐一配对的同实例抖动 GT 框 + 完全相同的 662 个真实空框；
  4. `real_pred`：上游 `SINet-V2` 真实预测框（2,071 正框 + 662 真实空框）；
  5. `real_pred_boundary`：同 `real_pred`，在 BCE 项施加 3× 边缘带权重（独立消融）。

---

## 3. 主要实验结果

### 3.1 核心消融：背景空框负监督（`jitter_gt_no_empty` vs `jitter_gt_matched`）

> 两组共享同一批 `2,166` 个抖动正框，`matched` 组额外加入 `692` 个零前景空框；单种子 `seed=42`，`train_cal` 选模分别为 Ep 4 与 Ep 8。

| 评测集 | 模式 | NoFB Dice | NoFB BIoU | NoFB `ΔFP`↓ | SharedFB(0.70) Dice | SharedFB(0.70) `ΔFP`↓ | SharedFB(0.70) Sev↓ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`NC4K-meta-dev`** (N=600) | `jitter_gt_no_empty` | 0.8101 | 0.5353 | `+135` | 0.8096 | `+80` | 6 |
| **`NC4K-meta-dev`** (N=600) | **`jitter_gt_matched`** | **0.8133** | **0.5477** | **`-7`** | **0.8121** | **`+9`** | **4** |
| **`NC4K-meta-test`** (N=1,021) | `jitter_gt_no_empty` | 0.8009 | 0.5214 | `+183` | 0.8030 | `+135` | **6** |
| **`NC4K-meta-test`** (N=1,021) | **`jitter_gt_matched`** | **0.8038** | **0.5349** | **`-52`** | **0.8041** | **`+18`** | 10 |
| **`COD10K-test`** (Clean N=2,024) | `jitter_gt_no_empty` | 0.7515 | 0.5332 | `+119` | 0.7481 | `+58` | 6 |
| **`COD10K-test`** (Clean N=2,024) | **`jitter_gt_matched`** | **0.7587** | **0.5476** | **`-561`** | **0.7498** | **`-176`** | **4** |

---

### 3.2 主锁盲测：`NC4K-meta-test`（`N = 1,021`，`τ_fixed = 0.70`）

完整原始输出见 [`results/sam_m3_eval_test/eval_meta_test_report.txt`](results/sam_m3_eval_test/eval_meta_test_report.txt)。

| 方法 | Dice (`ΔSINet`) | `ΔRow4` [95% CI] | BIoU (2%) | BF1 (1%) | $S_\alpha$ | mean $E_\phi$ | $F_\beta^w$ | MAE↓ | Sev↓ | `net_tp` | **ΔFP↓** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1_SINet_V2`（上游基线） | 0.7958 (+0.0000) | -0.0035 | 0.4976 | 0.7150 | 0.8434 | 0.8984 | 0.7579 | 0.0468 | 0 | 0 | 0 |
| `2_GT_Box_Frozen_m3`（理想框参考） | 0.8304 (+0.0345) | +0.0311 | 0.5507 | 0.7514 | 0.8512 | 0.8691 | 0.7591 | 0.0770 | 151 | +50 | -80 |
| `3_PredBox_Frozen_m3_NoFB` | 0.7825 (-0.0133) | -0.0168 `[-0.0229, -0.0114]` | 0.4976 | 0.6808 | 0.8283 | 0.8582 | 0.7214 | 0.0676 | 107 | -43 | `+228` |
| `4_PredBox_Frozen_m3_FB(0.70)`（强基线） | 0.7993 (+0.0035) | +0.0000 | 0.5152 | 0.7086 | 0.8458 | 0.8862 | 0.7510 | 0.0518 | 10 | -6 | `+116` |
| `jitter_gt_no_empty__NoFB` | 0.8009 (+0.0051) | +0.0016 `[-0.0032, +0.0067]` | 0.5214 | 0.7109 | 0.8434 | 0.8903 | 0.7565 | 0.0517 | 81 | -16 | `+183` |
| `jitter_gt_matched__NoFB` | 0.8038 (+0.0080) | +0.0045 `[-0.0004, +0.0095]` | 0.5349 | 0.7266 | 0.8478 | 0.8960 | 0.7721 | 0.0478 | 70 | +1 | `-52` |
| `jitter_gt_paired__NoFB` | 0.8046 (+0.0088) | +0.0053 `[+0.0004, +0.0108]` | 0.5322 | 0.7229 | 0.8493 | 0.8935 | **0.7748** | 0.0465 | 61 | +1 | **`-102`** |
| `real_pred__NoFB` | 0.8056 (+0.0098) | +0.0063 `[+0.0009, +0.0120]` | 0.5365 | 0.7301 | 0.8482 | 0.8909 | 0.7692 | 0.0492 | 82 | -2 | `-85` |
| `real_pred_boundary__NoFB`（3×边缘加权） | **0.8063** (+0.0105) | +0.0070 `[+0.0018, +0.0125]` | **0.5371** | 0.7289 | **0.8507** | 0.8869 | 0.7618 | 0.0507 | 81 | +2 | `+59` |
| `jitter_gt_no_empty__SharedFB(0.70)` | 0.8030 (+0.0071) | +0.0037 `[+0.0018, +0.0055]` | 0.5244 | 0.7220 | 0.8482 | 0.8973 | 0.7620 | 0.0469 | 6 | -8 | `+135` |
| `jitter_gt_matched__SharedFB(0.70)` | 0.8041 (+0.0083) | +0.0048 `[+0.0029, +0.0066]` | 0.5305 | 0.7273 | 0.8494 | 0.8992 | 0.7693 | 0.0455 | 10 | -3 | `+18` |
| **`real_pred__SharedFB(0.70)`** | **0.8050** (+0.0091) | **+0.0056** `[+0.0037, +0.0077]` | 0.5316 | **0.7305** | 0.8503 | **0.8998** | 0.7690 | **0.0450** | **4 (0.39%)** | -1 | `+21` |
| `real_pred_boundary__SharedFB(0.70)` | 0.8034 (+0.0076) | +0.0041 `[+0.0023, +0.0059]` | 0.5277 | 0.7277 | 0.8499 | 0.8959 | 0.7630 | 0.0470 | 10 | 0 | `+15` |

* **`NC4K-meta-test` 多目标子集（`n_gt ≥ 2`, `N = 71`）**：`SINet-V2` `0.7254 / BIoU 0.4333` → `Frozen+FB` `0.7362 / 0.4708` → `jitter_gt_matched__NoFB` `0.7489 / 0.4940` → **`real_pred__NoFB` `0.7643 (+0.0389) / 0.5116 (+0.0783), ΔFP=-40`**（`real_pred__SharedFB`: `0.7432 / 0.4899, Sev=0`）。

---

### 3.3 零样本跨数据集：`COD10K-test`（纯净 `N = 2,024`，零训练/零校准）

> 严格剔除 `SINet-V2` 官方仓库注明的两张训练/测试重叠图（`COD10K-CAM-1-Aquatic-3-Crab-32.png`、`COD10K-CAM-2-Terrestrial-23-Cat-1506.png`）；完整 `N = 2,026` 对照下 `SINet-V2` 复现 $S_\alpha = 0.8152, \text{MAE} = 0.0368$，各方法指标变动均 $\le 0.0002$。完整输出见 [`results/sam_m3_eval_cod10k/eval_cod10k_report.txt`](results/sam_m3_eval_cod10k/eval_cod10k_report.txt)。

| 方法（纯 NC4K 训练与校准，直接迁移） | Dice (`ΔSINet`) | `ΔRow4` [95% CI] | BIoU (2%) | BF1 (1%) | $S_\alpha$ | mean $E_\phi$ | $F_\beta^w$ | MAE↓ | Sev↓ | **CC ΔFP↓** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1_SINet_V2` | 0.7341 (+0.0000) | -0.0119 | 0.4758 | 0.6914 | 0.8151 | 0.8871 | 0.6797 | 0.0368 | 0 | 0 |
| `2_GT_CCBox_Frozen_m3` | 0.8312 (+0.0971) | +0.0852 | 0.6250 | 0.8204 | 0.8665 | 0.8985 | 0.7753 | 0.0514 | 254 | -417 |
| `3_PredBox_Frozen_m3_NoFB` | 0.7412 (+0.0071) | -0.0048 `[-0.0092, -0.0002]` | 0.5209 | 0.6859 | 0.8166 | 0.8682 | 0.6867 | 0.0462 | 180 | `+255` |
| `4_PredBox_Frozen_m3_FB(0.70)` | 0.7460 (+0.0119) | +0.0000 | 0.5153 | 0.6998 | 0.8228 | 0.8818 | 0.6912 | 0.0382 | 11 | `+73` |
| `jitter_gt_no_empty__NoFB` | 0.7515 (+0.0175) | +0.0056 `[+0.0015, +0.0098]` | 0.5332 | 0.7112 | 0.8236 | 0.8855 | 0.7033 | 0.0382 | 132 | `+119` |
| **`jitter_gt_matched__NoFB`** | **0.7587** (+0.0247) | **+0.0127** `[+0.0087, +0.0169]` | **0.5476** | 0.7214 | 0.8310 | **0.8926** | **0.7265** | 0.0337 | 118 | **`-561`** |
| `real_pred__NoFB` | 0.7572 (+0.0231) | +0.0112 `[+0.0069, +0.0161]` | 0.5449 | 0.7209 | 0.8296 | 0.8843 | 0.7166 | 0.0369 | 156 | **`-524`** |
| `jitter_gt_no_empty__SharedFB(0.70)` | 0.7481 (+0.0140) | +0.0021 `[+0.0008, +0.0034]` | 0.5212 | 0.7117 | 0.8238 | 0.8891 | 0.6959 | 0.0351 | 6 | `+58` |
| **`jitter_gt_matched__SharedFB(0.70)`** | **0.7498** (+0.0158) | **+0.0039** `[+0.0026, +0.0051]` | **0.5263** | **0.7160** | **0.8262** | **0.8911** | **0.7043** | **0.0340** | **4 (0.20%)** | `-176` |
| `real_pred__SharedFB(0.70)` | 0.7481 (+0.0140) | +0.0021 `[+0.0007, +0.0035]` | 0.5217 | 0.7142 | 0.8245 | 0.8901 | 0.6998 | 0.0346 | 7 (0.35%) | **`-215`** |

---

### 3.4 固定阈值回退（`τ=0.70`）的收益与代价量化对照（以 `real_pred` 为例）

| 指标 | 无回退 (`NoFB`) | 共享回退 (`SharedFB 0.70`) | 直观解读 |
| :--- | :---: | :---: | :--- |
| `NC4K-meta-test` 严重退化图数 (`ΔDice ≤ -0.10`) | 82 | **4 (0.39%)** | 严重翻车下降 95% |
| `COD10K-test` 严重退化图数 (`ΔDice ≤ -0.10`) | 156 | **7 (0.35%)** | 跨数据集严重翻车同样下降 95% |
| `COD10K-test` 小目标 (`<2%`, N=390) Dice | **0.5470** | 0.5028 | 小目标精修易被 `τ=0.70` 误拦截（冻结+回退为 `0.5064`） |
| `NC4K-meta-test` 未匹配连通块增量 (`ΔFP`) | **-85** | +21 | 回退会把部分已清除的 SINet 误报带回 |

---

### 3.5 端到端推理耗时与显存实测（RTX 4060 Laptop 8GB，`batch=1` 无缓存）

10 张预热 + 100 张 `NC4K-meta-dev` 实测（`torch.cuda.synchronize()` 精确计时，平均 `1.37` 框/图，见 [`results/ppt_visuals/benchmark_and_visuals_summary.json`](results/ppt_visuals/benchmark_and_visuals_summary.json)）：

| 阶段 | Mean (ms) | Median (ms) | P95 (ms) | 占比 |
| :--- | :---: | :---: | :---: | :---: |
| 上游 `SINet-V2` + 连通域提框 | 22.75 | 22.29 | 27.55 | 8.2% |
| 冻结 `SAM ViT-B` 图像编码器 | 240.86 | 240.83 | 243.97 | 88.8% |
| 微调 `MaskDecoder (m=3)` + 一致性回退 | 8.06 | **7.75** | 10.52 | **2.9%** |
| **全链路端到端** | **271.67** | **271.20 (`3.69 FPS`)** | **278.65** | 100% |

* **端到端推理峰值显存**：`2,884.8 MB`（`2.82 GB`）；**单组微调峰值显存**：`1,316–1,427 MB`（`1.29–1.39 GB`）。

---

## 4. 代表性可视化案例（均取自 `NC4K-meta-dev`，不从盲测集挑图）

| 案例图 | 展示主题 | 关键数据与现象 |
| :--- | :--- | :--- |
| [Case 5 (`ID=4650`)](results/ppt_visuals/case5_refinement_accepted_by_fb.png) | **端到端通过回退门槛的完整成功** | 伪装树皮蛾 + 空框：`SINet 0.880/BIoU 0.386` → `Real-Pred+FB` 顺利通过门槛（`IoU=0.796 ≥ 0.70`）交付 **`0.967 / BIoU 0.715`**，空框误报从 `1,430 px` 清零至 **`0 px`**。 |
| [Case 3 (`ID=4212`)](results/ppt_visuals/case3_fallback_prevents_degradation.png) | **回退成功阻断严重退化** | 树枝变色龙：三版无回退 SAM 均吞入树枝（Dice 从 `0.954` 暴跌至 `0.58–0.63`），`SharedFB(0.70)` 检测到 `IoU=0.422` 安全回退保住 **`0.954`**。 |
| [Case 2 (`ID=3986`)](results/ppt_visuals/case2_empty_box_fp_eliminated.png) | **回退前空框清除 & 回退代价** | 伪装鸟 + 红框误检：回退前 `Jitter-NoEmpty` 残留 `2,880 px` 误报，`Real-Pred NoFB` 清零至 `0 px`（Dice `0.867`）；但因 `IoU=0.490 < 0.70` 触发回退，最终恢复了 `SINet` 原有 `3,100 px` 误报。 |
| [Case 1 (`ID=4560`)](results/ppt_visuals/case1_boundary_refinement_win.png) | **回退前大幅精修 & 回退代价** | 吉利服狙击手：`Real-Pred NoFB` 将 Dice 从 `0.711 → 0.945`（`BIoU 0.382 → 0.586`），但因改动幅度大导致 `IoU=0.594 < 0.70` 被保守回退。 |
| [Case 4 (`ID=4977`)](results/ppt_visuals/case4_upstream_localization_limit.png) | **上游定位失败的诚实边界** | 林间三只伪装鹿：上游 `SINet-V2` 完全漏定位（`Dice 0.138`），下游框精修无法凭空补回未出框目标。 |

![Case 2: Empty-Box FP Eliminated Pre-Fallback vs Fallback Cost](results/ppt_visuals/case2_empty_box_fp_eliminated.png)
![Case 3: Fallback Blocks Severe Degradation](results/ppt_visuals/case3_fallback_prevents_degradation.png)

---

## 5. 评测口径与诚实局限性声明

* **数据划分与尺寸先验透明度**：`NC4K` 四个子集（`train_fit 2,100` / `train_cal 400` / `meta_dev 600` / `meta_test 1,021`）图像 ID 严格互斥。梯度更新仅使用 `train_fit` 样本；但在构造 `jitter_gt_matched` 的合成空框归一化尺寸池时，`scripts/prepare_sinet_prompts_and_sam_cache.py:204` 收集了整个 `meta_train`（含 `train_cal` 125 个空框）的尺寸先验。`meta_dev`、`NC4K-meta-test` 与 `COD10K-test` 严格独立。
* **COD 连续指标归一化口径**：SAM 多框融合本身输出原始 `sigmoid(max_box logits)`，但 `eval_dev_suite.py` 与 `eval_cod10k.py` 调用 `py_sod_metrics` 计算 $S_\alpha, E_\phi, F_\beta^w, \text{MAE}$ 时沿用了该库默认的逐图归一化；`Dice`、`IoU`、`BIoU`、`BF1`、`Sev` 与 `Inst/CC` 均基于二值掩码计算，独立于这一步。
* **实例计数口径**：报告中 `+m0`（首轮覆盖率为 0）是 `+m01`（首轮覆盖率 `< 0.1`）的子集，总净增严格按 `net_tp = (m01 + oth) - lost` 计算；`COD10K` 无官方实例图，采用二值 GT 连通域（标注为 `CC`）。
* **实验局限**：5 组微调均为单随机种子（`seed=42`），微调变体间的细微排序与 3× 边缘加权背后的机理假设尚待多种子重复和逐图配对检验；`jitter_gt_no_empty` 为观察 `meta_dev` 结果后、触碰两套锁盲测集前补充的归因消融。

---

## 6. 快速复现指南

### 6.1 环境安装与第三方依赖
```bash
conda create -n cos_sam python=3.9 -y
conda activate cos_sam
pip install -r requirements.txt

# 克隆上游 SINet-V2 官方仓库并锁定同一 commit
mkdir -p third_party
git clone https://github.com/GewelsJI/SINet-V2.git third_party/SINet-V2
git -C third_party/SINet-V2 checkout 5b9844c94d10a03b815c7c7039c194166a9a8ba3
```

### 6.2 下载权重与数据集
```bash
# 1) 下载 SINet-V2 权重与 NC4K 数据集
python scripts/download_assets.py --only all

# 2) 下载 Meta 官方 SAM ViT-B 权重 -> checkpoints/SAM/sam_vit_b_01ec64.pth
# https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth

# 3) （可选跨数据集验证）从 SINet-V2 官方链接下载 TestDataset.zip 并解压 COD10K/{Imgs,GT} 至 data/COD10K/
```

### 6.3 完整流水线运行命令
```bash
# Step 1: 离线提取 SINet-V2 自动框并缓存 SAM ViT-B 特征（meta_train + meta_dev）
python -u scripts/prepare_sinet_prompts_and_sam_cache.py --splits meta_train,meta_dev

# Step 2: 运行 5 组同控 MaskDecoder (m=3) 微调（每组 ~18 min，峰值显存 ~1.4 GB）
for mode in jitter_gt_no_empty jitter_gt_matched jitter_gt_paired real_pred real_pred_boundary; do
  python -u scripts/train_sam_decoder_m3.py --mode $mode --epochs 15 --batch_size 8 --lr 5e-5 --seed 42
done

# Step 3: 在 train_cal 校准并在 NC4K-meta-dev 评测
python -u scripts/eval_dev_suite.py --eval_split meta_dev --out_dir results/sam_m3_eval_dev

# Step 4: 锁定配置后缓存并评测 NC4K-meta-test（1,021 张）
python -u scripts/prepare_sinet_prompts_and_sam_cache.py --splits meta_test
python -u scripts/eval_dev_suite.py --eval_split meta_test --out_dir results/sam_m3_eval_test

# Step 5: 零样本跨数据集评测 COD10K-test（纯净 2,024 / 官方 2,026）
python -u scripts/eval_cod10k.py --tau_fixed 0.70

# Step 6: 真实 batch=1 端到端测速与 5 组可视化案例生成
python -u scripts/benchmark_latency_and_visuals.py

# Step 7 (V2 P0+P1+P2): 解压缓存 CAMO/CHAMELEON、全量 5 组多种子训练、四大基准锁参盲测与答辩配图
python -u scripts/eval_adaptive_fallback.py
python -u scripts/train_sam_decoder_p1.py --mode real_pred_softmask --epochs 15 --batch_size 8 --lr 5e-5 --soft_mask_scale 10.0 --seed 42
python -u scripts/train_sam_decoder_p1.py --mode mixed_pred_jitter_softmask --epochs 15 --batch_size 8 --lr 5e-5 --soft_mask_scale 10.0 --seed 42
python -u scripts/eval_p1_meta_dev.py
python -u scripts/prepare_camo_chameleon_cache.py
python -u scripts/run_p2_multiseed_train.py
python -u scripts/eval_p2_locked_blind_all.py
python -u scripts/make_pre_figures.py
```

---

## 7. 仓库目录结构

```text
├── README.md                                    # 项目总说明（本文档）
├── FINAL_EXPERIMENT_SUMMARY.md                  # 答辩与报告速查总表
├── PROJECT_AUDIT_REPORT_FOR_REVIEW.md           # 面向同行审阅的详细技术核查文档
├── requirements.txt                             # Python 依赖清单
├── src/
│   ├── datasets.py                              # NC4K 确定性划分与 PIL 加载
│   ├── model_wrapper.py                         # 官方 SINet-V2 封装
│   ├── metrics_and_matching.py                  # 字典序 1-to-1 匹配、对称交付评测、5 类框归属
│   └── sam_utils.py                             # 无填充 256×256 切片、m=3 损失与 BIoU/BF1
├── scripts/
│   ├── download_assets.py                       # 权重与 NC4K 下载脚本
│   ├── prepare_sinet_prompts_and_sam_cache.py   # 上游框提取、抖动对照构造与 SAM 特征缓存
│   ├── train_sam_decoder_m3.py                  # 5 模式同控 FP32 解码器微调
│   ├── eval_dev_suite.py                        # train_cal 校准与 NC4K-dev/test 完整评测
│   ├── eval_cod10k.py                           # COD10K-test 零样本流式跨数据集评测
│   ├── benchmark_latency_and_visuals.py         # 真实 batch=1 测速与 5 组高清案例渲染
│   └── run_overnight_pipeline.py                # 可断点续跑的一键训练评测调度器
├── data/
│   └── nc4k_train_subsplit.json                 # train_fit (2,100) / train_cal (400) 确定性 ID 划分
└── results/
    ├── sam_m3_eval_dev/                         # NC4K-meta-dev 完整报告与 JSON
    ├── sam_m3_eval_test/                        # NC4K-meta-test 锁盲测报告与 JSON
    ├── sam_m3_eval_cod10k/                      # COD10K-test 零样本报告与 JSON
    ├── sam_m3_runs/*/train_log.json             # 5 组微调逐轮训练与校准曲线
    └── ppt_visuals/                             # 5 组高清案例对比图与端到端测速 JSON
```

---

## 8. 可供参考的进一步研究与工程方向（Roadmap）

基于本阶段实验直接暴露的瓶颈与未决问题，后续可按投入与目标分三层推进：

### 8.1 短期高性价比深化（✅ 已于 V2 P0+P1+P2 全部完成闭环）
1. **✅ 框级（Per-Box）与面积自适应回退阈值 $\tau(A)$ + 空框放行门控（P0）**：已于 `src/adaptive_fallback.py` 与 `scripts/eval_adaptive_fallback.py` 完成严格 `train_cal` 5-fold CV 校准与盲测验证，在 `COD10K` 上将 Box-Only 小目标拉升 `+3.18%`、`ΔFP` 压至 `-1,085.3`。
2. **✅ 补齐 COD 四大完整基准与全量 5 组 3-Seed 配对统计检验（P2）**：已完成 `CAMO (250)` + `CHAMELEON (76)` + `NC4K-test (1,021)` + `COD10K-test (2,024/2,026)` 全量 5 组 3-seed（`42/43/44`）锁参盲测与逐图 `.npz` 归档，并严格隔离 `train_fit`-only 干净抖动空框池（`jitter_gt_matched_clean`）。
3. **✅ 混合提示分布训练（`Mixed: real_pred + jitter_gt`）与 `Box + SINet Soft Mask` 联合提示精修（P1）**：已在 `scripts/train_sam_decoder_p1.py` 完成 2×2+ 因子验证，根治 Case 3 吞树枝并提出膨胀门控回退 `ImgExpGate`，在四大基准上全面刷新最优表现。

### 8.2 后续可选延伸方向（P3）
4. **轻量图像编码器替换（实时化部署）**：
   * *动机*：全链路 `88.8%` 耗时（`240.8 ms`）集中在冻结的 `SAM ViT-B` 编码器。
   * *方向*：替换为 `MobileSAM (TinyViT-5M)` 或 `EdgeSAM` 图像编码器并保持同套联合软掩码微调，预期可将全链路速度由 `3.69 FPS` 推升至 `20–30 FPS`。
5. **跨上游检测器通用性验证（Detector-Agnostic）**：
   * *方向*：将冻结上游替换为 `DGNet` / `HitNet` / `ZoomNet` 等不同架构 COD 检测器，验证联合软掩码微调解码器的跨上游即插即用能力。

### 8.3 交互演示与应用落地（✅ 已于 P3 完成）
6. **✅ 本地交互式 Demo（Gradio）**：已交付 `app_gradio_demo.py` 与一键启动器 `launch_demo.bat`（内含 5 解码器 × 5 回退策略热切换、6 个内置演示案例、逐框诊断表、前景抠图与毫秒级延迟遥测），并完成 V2 真实 `batch=1` 测速脚本 `scripts/benchmark_v2_softmask_latency.py`。

---

## 致谢与参考

* 上游定位模型：[SINet-V2 (TPAMI 2022)](https://github.com/GewelsJI/SINet-V2)
* 基础分割模型：[Segment Anything (ICCV 2023)](https://github.com/facebookresearch/segment-anything)
* 数据集与评测工具：[NC4K (CVPR 2021)](https://github.com/JingZhang617/COD-Rank-Localize-and-Segment)、[COD10K (CVPR 2020)](https://dengpingfan.github.io/pages/COD.html)、[PySODMetrics](https://github.com/lartpang/PySODMetrics)
