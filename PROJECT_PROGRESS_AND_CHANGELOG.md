# 项目全阶段进度总览与更新日志（Project Progress & Changelog）

> **项目主线**：`SINet-V2 → Joint Soft-Mask SAM (ViT-B, m=3) + Adaptive Consistency Fallback`（伪装目标分割联合提示精修与自适应一致性回退）  
> **硬件与运行环境**：单卡 NVIDIA GeForce RTX 4060 Laptop (8GB VRAM) ｜ `C:\Users\Lenovo\.conda\envs\pytorch\python.exe`（Python 3.9.23, PyTorch 2.8.0+cu126, Gradio 4.44.1）  
> **最近更新**：`2026-12-11`（V1 → P0 → P1 → P2 → P3 全链路闭环收官）

---

## 一、当前项目状态总览（Dashboard）

| 阶段 | 核心目标 | 状态 | 关键产出与验证结论 |
| :--- | :--- | :---: | :--- |
| **归档探路** | RefCOD / R2CNet 两阶段备选路线验证 | 🗄️ 已归档（只读） | 已完成科学证伪，完整封存于 `D:\CV2\refcod_carp`（主线阶段全程零改动）。 |
| **V1 基线与溯源审计** | Box-Only `m=3` 5 模式单种子微调 + `τ=0.70` 共享回退 + 可复现审计 | ✅ 已完成并复核 | GPU 现场复算与报告误差 `0.00000`；确立“背景空框负监督”核心发现与严格防泄漏划分。 |
| **P0 自适应回退** | 逐框局部一致性 + 面积自适应阈值 $\tau(A)$ + 空框放行门控 | ✅ 已完成并盲测验证 | 破解“空框误回退陷阱”；锁定 `P0_AncBoxArea_QE` 与 `P0_AncImgArea`；COD10K 小目标 `+3.18%`、`ΔFP -1,085`。 |
| **P1 联合提示升级** | `Box + SINet Soft Mask` 原生 `mask_input` 联合微调 + 混合提示 + 膨胀门控 | ✅ 已完成并盲测验证 | 根因治愈 Case 3 变色龙吞树枝（`0.6005 → 0.9697`, BIoU `+5.91%`）；提出 `ImgExpGate(0.35/0.70, r=1.50)` 构建双挡帕累托前沿。 |
| **P2 严谨度补齐** | 补齐 COD 四大基准 + 全量 5 组 3-Seed + 一次性锁参盲测 + 答辩配图 | ✅ 已完成 | 11 轮新增训练全部完成；3,371 张四大盲测集一次性锁测（`COD10K` 最高 `+3.73%` Dice / `+8.55%` BIoU, `p=1.3e-227`）；生成 5 张 300 DPI 配图。 |
| **P3 演示与端到端实测** | V2 真实 `batch=1` 端到端测速 + 本地 Gradio 交互式演示系统 | ✅ 已完成并探活通过 | V2 仅增加 `+6.28 ms (+1.7%)` 延迟与 `+0.0 MB` 显存；Gradio Demo 经自测与 HTTP 200 探活通过，配一键启动脚本 `launch_demo.bat`。 |
| **后续可选延伸** | MobileSAM/EdgeSAM 实时编码器替换、跨上游检测器（DGNet/HitNet）即插即用验证 | ⏳ 可选待定 | 面向后续论文深化或实时化工程部署（不阻塞当前汇报/答辩）。 |

---

## 二、核心定量演进总览（四大公认 COD 锁盲测基准，3-Seed Mean ± Std）

> 所有模型均严格仅在 `NC4K train_fit (2,100)` 训练、`train_cal (400)` 选模，所有回退阈值仅在 `train_cal` 锁定并在 `meta_dev (600)` 验证，以下四套盲测集（共 `3,371` 张图）均**一次性锁参评估、零盲测调参**。

| 演进阶段 / 代表方案 | `NC4K-test (1,021)`<br>Dice / BIoU / `Sev` | `COD10K-Clean (2,024)`<br>Dice / BIoU / `Sev` | `CAMO (250)`<br>Dice / BIoU / `Sev` | `CHAMELEON (76)`<br>Dice / BIoU / `Sev` |
| :--- | :---: | :---: | :---: | :---: |
| 上游基线 `SINet-V2` | `0.7958` / `0.4976` / `0.0%` | `0.7340` / `0.4758` / `0.0%` | `0.7867` / `0.4201` / `0.0%` | `0.8551` / `0.5494` / `0.0%` |
| 零训练强基线 `Frozen_BoxOnly + Img(0.70)` | `0.7991` / `0.5151` / `1.1%` | `0.7460` / `0.5152` / `0.5%` | `0.7883` / `0.4359` / `0.8%` | `0.8510` / `0.5428` / `0.0%` |
| **V1 主线** `real_pred (BoxOnly) + Img(0.70)` | `0.8036±.0010` / `0.5293` / `0.7%` | `0.7475±.0007` / `0.5203` / `0.3%` | `0.7910±.0005` / `0.4414` / `2.1%` | `0.8600±.0004` / `0.5706` / `0.4%` |
| **P0 升级** `real_pred (BoxOnly) + P0_Box` | `0.8059±.0012` / `0.5321` / `1.0%` | `0.7553±.0015` / `0.5305` / `1.3%` | `0.7912±.0004` / `0.4424` / `2.0%` | `0.8616±.0017` / `0.5738` / `0.9%` |
| **P1 零训练对照** `Frozen_SoftMask + P0_Box` | `0.8100` / `0.5361` / `0.6%` | `0.7611` / `0.5388` / `0.2%` | `0.7981` / `0.4542` / `1.2%` | `0.8616` / `0.5765` / `0.0%` |
| **V2 严苛安全挡** `Mixed-SM + P0_AncImgArea` | `0.8107±.0004` / `0.5458` / **`0.3%`** | `0.7581±.0011` / `0.5393` / **`0.5%`** | `0.7935±.0022` / `0.4542` / **`0.9%`** | `0.8644±.0015` / `0.5847` / **`0.9%`** |
| **V2 严苛+抑噪挡** `Mixed-SM + P0_AncBoxArea_QE` | `0.8107±.0013` / `0.5464` / `0.6%` | `0.7613±.0007` / `0.5433` / `0.9%` | `0.7944±.0019` / `0.4549` / `1.1%` | `0.8638±.0015` / `0.5842` / `0.9%` |
| **V2 高收益主线** `Mixed-SM + ImgExpGate` | **`0.8181±.0007`** / **`0.5566`** / `1.1%` | **`0.7702±.0006`** / **`0.5597`** / `1.8%` | **`0.7983±.0025`** / **`0.4611`** / `3.9%` | **`0.8665±.0031`** / **`0.5891`** / `1.8%` |
| **V2 纯解码器上限** `Mixed-SM + NoFB` | **`0.8189±.0002`** / **`0.5574`** / `2.5%` | **`0.7713±.0002`** / **`0.5614`** / `3.2%` | `0.7952±.0094` / `0.4560` / `7.3%` | `0.8598±.0066` / `0.5806` / `4.4%` |

---

## 三、分阶段详细更新日志（Chronological Changelog）

### [2026-12-11] Stage 5 — P3：V2 端到端实测与本地 Gradio 交互式演示系统
* **新增脚本与一键启动器**：
  * `D:\CV2\scripts\benchmark_v2_softmask_latency.py`：在 `NC4K-meta-dev`（10 预热 + 100 实测，**禁用任何特征/掩码缓存**）上同场对比 V1 Box-Only 与 V2 SoftMask 真实 `batch=1` 延迟与显存。
  * `D:\CV2\app_gradio_demo.py`：支持任意上传伪装图像（可选 GT 掩码实时算 Dice/BIoU），内置 5 个热切换解码器、5 档锁定回退策略、6 个精选演示案例（Case 3 变色龙、Case 1 狙击手、Case 2 伪装鸟+FP、Case 5 树皮蛾+空框，外加 COD10K 零样本小目标与 CAMO 零样本案例）、逐框可观测诊断表与前景抠图展示。
  * `D:\CV2\launch_demo.bat`：Windows 双击一键拉起本地 `http://127.0.0.1:7860` 并自动打开浏览器。
* **实测数据与工程验证**：
  * **同场 `batch=1` 延迟与显存对比**（[v2_end2end_latency_benchmark.json](results/pre_figures/v2_end2end_latency_benchmark.json)）：
    * `V1 BoxOnly + ImgFixed(0.70)`：中位 `373.04 ms`（`2.68 FPS`），解码+回退 `26.61 ms`，峰值显存 `2,884.8 MB`；
    * `V2 Mixed-SM + ImgExpGate`：中位 **`379.32 ms`**（`2.64 FPS`），解码+回退 `35.03 ms`，**仅增加 `+6.28 ms (+1.7%)` 延迟、`+0.0 MB` 显存（`2,884.8 MB`）**；
    * `V2 Mixed-SM + P0_AncBoxArea_QE`：中位 **`390.44 ms`**（`2.56 FPS`），峰值显存 **`2,884.8 MB`（`+0.0 MB`）**。
  * **演示引擎优化与兼容性修复**：
    * 预加载 `SINet-V2 + SAM ViT-B + 5 个解码器` 常驻显存仅 **`552.8 MB`**；内置图像级 LRU 缓存（容量 4），上传新图全链路实时推理，同图现场切换模型或回退策略仅 **`~30 ms`** 即时响应。
    * 排查并根治 `gradio 4.44.1 + pydantic 2.13` 遇到 `additionalProperties: True` 抛 `TypeError: argument of type 'bool' is not iterable` 的启动期崩溃，并自动追加 `NO_PROXY=127.0.0.1,localhost`。
    * 通过无头推理自测（`--self_test`，无缓存实算精确复现 Case 3 `0.6004 → 0.9680`）与真实本地 HTTP 探活（`GET /`, `/config`, `/info` 均返回 `HTTP 200`）。

---

### [2026-12-11] Stage 4 — P2：COD 四大公认基准 + 全量 5 组 3-Seed 一次性锁参盲测 + 答辩配图
* **新增脚本与缓存**：
  * `D:\CV2\scripts\prepare_camo_chameleon_cache.py`：从 `data/TestDataset.zip` 干净解压并缓存 `CAMO (250)` 与 `CHAMELEON (76)`（与 NC4K / COD10K 100% 同口径）。
  * `D:\CV2\scripts\run_p2_multiseed_train.py`：可断点续跑的 11 轮多种子调度器（耗时 `213.7 min`），补齐 5 组核心消融的 3 随机种子（`seed=42, 43, 44`），并构建严格 `train_fit`-only 空框尺寸池的 `jitter_gt_matched_clean`（彻底消除 V1 的微小尺寸池瑕疵）。
  * `D:\CV2\scripts\eval_p2_locked_blind_all.py`：一次性锁参评测 4 大盲测集 × 18 个模型 × 5 组回退策略，通过数学位级等价的 12 线程 CPU 并行 `py_sod_metrics` 将总耗时提速 6×+（`NC4K-test 13 min`、`COD10K 50 min`），全部落盘逐图 `.npz` 与配对显著性检验（Paired Bootstrap 95% CI + Wilcoxon）。
  * `D:\CV2\scripts\make_pre_figures.py`：生成并逐张目视质检 5 张 300 DPI 答辩高清配图（`results/pre_figures/`）。
* **核心盲测发现**：
  * `COD10K-Clean (2,024)` 零样本跨域：`Mixed-SM + NoFB` 达 `Dice 0.7713±0.0002 (+3.73%, p=3.83e-149)`、`BIoU 0.5614 (+8.55%, p=1.33e-227)`；`Mixed-SM + ImgExpGate` 达 `0.7702 (+3.62%) / BIoU 0.5597 (+8.39%) / wF 0.7333 (+5.36%) / MAE 0.0313 (-15%)`，小目标 `<2%` 暴涨 `+5.07%` Dice，5 大生物超类 100% 单调正增益。
  * `NC4K-meta-test (1,021)`：`Mixed-SM + ImgExpGate` 达 `0.8181±0.0007 (+2.23%) / BIoU 0.5566 (+5.90%) / mE 0.9048 / MAE 0.0420 / Sev 1.14%`，较旧 Row 4 提升 `+1.90%` Dice (`p=2.56e-41`)、较 Box-Only `real_pred` 提升 `+1.12%` (`p=1.77e-25`)；`P0_AncImgArea` 将 `Sev` 压至 `0.29% (3/1,021)`、`P0_AncBoxArea_QE` 清除 `ΔFP = -389.0`。
  * `CAMO (250)` & `CHAMELEON (76)`：验证了零训练 `Frozen_SoftMask` 会劣化连续指标（`CAMO` 的 `MAE 0.0806 / wF 0.7313` 差于 SINet），而微调后全线反转超越 SINet；`Mixed-SM` 是 `CHAMELEON` 上唯一在 `NoFB` 下即超越 SINet 的模型，显著优于纯真框 `real_pred_softmask` 与 Box-Only 基线。

---

### [2026-12-11] Stage 3 — P1：`Box + SINet Soft Mask` 联合提示微调 + 混合提示分布 + 膨胀门控回退
* **核心实现**：
  * 扩展 `D:\CV2\src\adaptive_fallback.py`（新增 `build_box_soft_mask_input`、`img_exp_gate`、`box_exp_gate`），编写 `D:\CV2\scripts\train_sam_decoder_p1.py` 与 `D:\CV2\scripts\eval_p1_meta_dev.py`。
  * 在 `train_cal` 上实测 SAM 原生 `low_res_masks` logit 分布（FG 中位 `+3.32`、BG/PAD `-10.15`），锁定 `logit_scale=10.0` 将上游 `SINet-V2` 软概率图按框隔离送入 SAM 原生 `(N, 1, 256, 256)` `mask_input`，联合解冻微调 `mask_decoder (4.058M) + prompt_encoder.mask_downscaling (4,684)`（共 `4,063,024` 参数，峰值显存 `<1.5 GB`，单轮 ~22 min）。
* **关键科学发现与诚实负结果**：
  * **Case 3 变色龙吞树枝根因攻克**：`ID=4212` 在 Box-Only `NoFB` 下崩盘至 `0.6005 / BIoU 0.3576`；接入 SoftMask 微调后即使 `NoFB` 也直接升至 **`0.9697 / BIoU 0.8503`（超越 SINet `+5.91%` BIoU）**。
  * **混合提示分布的正反对照（诚实报告）**：在 Box-Only 中掺入 50% 干净抖动框会稀释真实框偏移分布，导致 `meta_dev` 略降（`0.8116` vs `0.8144`，**弃用**）；但在 SoftMask 中（50% `real_pred` + 50% `jitter_pos + real_empty`）有效防止解码器将困难真目标误归零，将 `NoFB` 严重退化直接腰斩（`train_cal 14→6`, `meta_dev 17→9`），并成为后续四大盲测集综合冠军。
  * **膨胀门控回退（`ImgExpGate`）**：在 `train_cal` 诊断出 SoftMask 低 IoU 严重退化几乎全部源于面积过度膨胀（`ratio > 1.50`），而非膨胀精修（`ratio ≤ 1.25`）在 `mixed_SM` 上为 `37/37` 零严重退化；据此锁定 `ImgExpGate(b=0.35, e=0.70, r=1.50)`，在 `meta_dev` 上显著释放 `+0.41%` Dice (`p=3.40e-3`) 并同时挽救 Case 1 (`0.7107→0.8504`) 与 Case 2 (`0.6177→0.8413`, FP `3100→1 px`)。

---

### [2026-12-11] Stage 2 — P0：逐框面积自适应回退与空框放行门控
* **核心实现**：创建 `D:\CV2\src\adaptive_fallback.py` 与 `D:\CV2\scripts\eval_adaptive_fallback.py`，在 `train_cal (400)` 上执行严格 5-fold CV 校准并在 `meta_dev (600)` 验证。
* **关键机制突破**：
  * **发现“空框误回退陷阱”**：朴素逐框回退（`noQE`）会把微调成功清零的空框（`loc_IoU = 0 < τ`）强行回退回 SINet 假阳性，导致 `ΔFP` 反弹 `+230`。加入全可观测的空框放行门控（`ratio ≤ 0.15 & pred_iou ≤ 0.15 & c_af ≤ 0.03`）后，`meta_dev` 上 Dice (`p=2.09e-5`)、BIoU (`p=8.58e-6`) 与 `ΔFP (-150)` 同步显著改善。
  * **发现自由搜索 `tau_m` 的乐观偏差**：`train_cal` 自由下调中目标阈值至 `0.65` 会使 OOF `Sev` 翻倍；最终采用锚定中/大目标 `0.70`、仅放宽小目标 `<2%` 的低自由度锁定策略 `P0_AncBoxArea_QE = BoxAreaBin(0.30/0.70/0.70, qe=0.15)`（5-fold OOF `Sev = 1/400 = 0.25%`）与 `P0_AncImgArea = ImgAreaBin(0.35/0.70/0.70)`。

---

### [前期归档] Stage 1 — V1 基线确立与取证级溯源审计 & Stage 0 RefCOD 证伪
* **V1 基线**：冻结 `SINet-V2` + `SAM ViT-B`（90M），在 `NC4K train_fit (2,100)` 上完成 5 模式同控 `MaskDecoder (m=3)` 微调（`seed=42`, 15 ep, `lr=5e-5`），首次在 `NC4K-dev / NC4K-test / COD10K-test` 上定量证实背景空框负监督将假阳性由正转负，并以 `τ=0.70` 将严重退化压至 `<0.4%`。详见 `PROJECT_AUDIT_REPORT_FOR_REVIEW.md`。
* **取证级可复现审计**：对保存权重 GPU 现场重跑与报告指标差值 `0.00000`；验证 `NC4K` 四划分（`2100/400/600/1021`）严格互斥零重叠且盲测缓存生成时间戳严格晚于开发集锁定；锁定 `third_party/SINet-V2` commit `5b9844c94d10a03b815c7c7039c194166a9a8ba3`。
* **Stage 0 归档**：RefCOD / R2CNet 两阶段备选探路分支完整归档于 `D:\CV2\refcod_carp`，已完成科学证伪，不再改动。

---

## 四、项目核心资产索引（目录清单）

### 1. 核心代码与演示入口
* **推理与回退核心**：`D:\CV2\src\{datasets,model_wrapper,metrics_and_matching,sam_utils,adaptive_fallback}.py`
* **P0 / P1 / P2 训练与评测脚本**：
  * `D:\CV2\scripts\eval_adaptive_fallback.py`（P0 5-fold CV 校准与 `meta_dev` 评测）
  * `D:\CV2\scripts\train_sam_decoder_p1.py`（P1 联合软掩码 / 混合提示 / 干净抖动微调）
  * `D:\CV2\scripts\eval_p1_meta_dev.py`（P1 `meta_dev` 2×2+ 因子评测）
  * `D:\CV2\scripts\prepare_camo_chameleon_cache.py`（CAMO & CHAMELEON 缓存脚本）
  * `D:\CV2\scripts\run_p2_multiseed_train.py`（P2 全量 5 组 11 轮多种子调度）
  * `D:\CV2\scripts\eval_p2_locked_blind_all.py`（P2 四大基准 12 线程锁参盲测）
  * `D:\CV2\scripts\make_pre_figures.py`（5 张 300 DPI 答辩高清配图生成）
  * `D:\CV2\scripts\benchmark_v2_softmask_latency.py`（V1 vs V2 同场真实 `batch=1` 测速）
* **P3 交互式演示**：`D:\CV2\app_gradio_demo.py` 与一键启动 `D:\CV2\launch_demo.bat`

### 2. 训练权重与评测产物
* **V1 基线权重**：`D:\CV2\results\sam_m3_runs\`（5 组 `seed=42`，原封保留）
* **P1 SoftMask 权重**：`D:\CV2\results\sam_m3_runs_p1\`（`real_pred_softmask_s42`, `mixed_pred_jitter_s42`, `mixed_pred_jitter_softmask_s42`）
* **P2 多种子权重**：`D:\CV2\results\sam_m3_runs_p2\`（11 轮完整补齐 5 组 3-seed）
* **P2 四大盲测集终版报表与逐图 `.npz`**：`D:\CV2\results\sam_m3_p2_blind_all\{p2_master_summary,nc4k_test,cod10k,camo,chameleon}_*`
* **5 张 300 DPI 答辩高清配图 + V2 测速 JSON**：`D:\CV2\results\pre_figures\`
  1. `fig1_case_progression_6col.png`（Case 3 变色龙 + Case 1/2/5 六列演进对比）
  2. `fig2a_pareto_dice_4bench.png`（四大基准 Dice vs 严重退化率 帕累托前沿）
  3. `fig2b_pareto_biou_4bench.png`（四大基准 BIoU vs 严重退化率 帕累托前沿）
  4. `fig3_cross_benchmark_bars.png`（四大基准 3-Seed 分组柱状图）
  5. `fig4_cod10k_size_and_ablation.png`（COD10K 尺度分组涨幅 + NC4K 五组消融阶梯）
  6. `v2_end2end_latency_benchmark.json`（同场真实 `batch=1` 端到端测速数据）

---

## 五、答辩现场演示速查（1 分钟上手）

1. 双击运行 **`D:\CV2\launch_demo.bat`**（或在终端执行 `C:\Users\Lenovo\.conda\envs\pytorch\python.exe -u D:\CV2\app_gradio_demo.py`），浏览器自动打开 `http://127.0.0.1:7860`。
2. **推荐现场演示剧本（60 秒高光时刻）**：
   * 点击底部第 1 个内置案例 **Case 3 变色龙 (`ID=4212`)**；
   * 先把下拉框切到 `BoxOnly FT (real_pred, V1)` + `NoFB` → 观众立刻看到 SAM 吞掉整根树枝（红色 FP 铺满树枝，`Dice 0.6004`）；
   * 再把回退切到 `High-Gain: ImgExpGate` → 立刻触发橙色安全拦截回退至 SINet (`0.9540`)；
   * 最后把模型切回 **`Mixed-SM (Ours, Recommended)`** → 30 ms 内无缝切换，树枝 FP 瞬间消失，轮廓紧紧贴合变色龙（`Dice 0.9680 / BIoU 0.8411`，比 SINet 再涨 `+5.0%` BIoU）！
   * 随后可现场拖入任意一张伪装图片，实时展示 `Strict-Safety (P0-Box)` 与 `High-Gain (ImgExpGate)` 双挡切换与前景抠图。
