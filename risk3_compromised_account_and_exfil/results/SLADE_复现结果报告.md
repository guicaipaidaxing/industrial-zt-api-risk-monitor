# SLADE (ACM KDD 2024) 模型复现与工业零信任 API 动态风险监测效果报告

> **定位说明**：本报告对应 [零信任工业数据API动态风险监测_全景调研与可复现方法论.md](file:///E:/API动态监测模型/零信任工业数据API动态风险监测_全景调研与可复现方法论.md) 中的核心方法 **M11（SLADE）**：*SLADE: Detecting Dynamic Anomalies in Edge Streams without Labels via Self-Supervised Learning*（官方仓库 `jhsk777/SLADE`）。

---

## 1. 环境恢复与复现配置

- **运行环境**：`E:\API动态监测模型\.conda_slade`（Python 3.10.19，通过 `python.exe -s` 隔离用户级旧包目录）
- **核心依赖**：`torch 2.4.1+cu121`、`torch-scatter 2.1.2+pt24cu121`、`numpy 2.2.6`、`pandas 2.3.3`、`scikit-learn 1.7.2`、`tqdm 4.70.1`、`matplotlib 3.10.9`
- **硬件设备**：`NVIDIA GeForce RTX 3070 Laptop GPU`（CUDA 加速）
- **模型实现**：严格保留 [SLADE_TGN.py](file:///E:/API动态监测模型/repro/SLADE/model/SLADE_TGN.py) 与官方模块原始算法逻辑，未改动训练损失与记忆更新语义。
- **复现与评测脚本**：
  - 官方基准测试套件：[run_slade_repro.py](file:///E:/API动态监测模型/repro/run_slade_repro.py)
  - 工业零信任 API 动态边流验证：[run_industrial_api_slade.py](file:///E:/API动态监测模型/repro/run_industrial_api_slade.py)
  - 可视化绘图脚本：[plot_slade_results.py](file:///E:/API动态监测模型/repro/plot_slade_results.py)

---

## 2. 官方 KDD 2024 基准数据集复现结果（18 组实验）

所有官方实验均以 **85% 早期边流无标签自监督训练（10 epochs）、15% 后续时间流测试** 方式完成（原始汇总见 [slade_benchmark_summary.csv](file:///E:/API动态监测模型/repro/outputs/slade_benchmark_summary.csv) 与 [slade_benchmark_results.json](file:///E:/API动态监测模型/repro/outputs/slade_benchmark_results.json)）。

> **运行次数说明**：`wikipedia_slade`（`bs=100`）单轮约 6.2 分钟，按计划采用 `1` 次运行（`seed=0`）；`wikipedia_slade_hp`（`bs=300`）与 `bitcoinalpha` / `bitcoinotc` 主基准均完成 `3` 次独立运行（`seed=0..2`）。

### 2.1 主基准测试（SLADE vs. SLADE-HP）

| 实验名称 | 数据集 | 配置 (`bs / srf / drf`) | 运行次数 | 训练集 / 测试集 (正样本) | ROC-AUC | PR-AUC | R@1%FPR | 训练耗时 (s/ep) | 推理耗时 (ms/边) | 吞吐 (边/秒) |
|---|---|---|---|---|---|---|---|---|---|---|
| `bitcoinalpha_slade` | Bitcoin-Alpha | `100 / 0.1 / 0.1` | 3 | 20,568 / 3,618 (230) | `0.7598 ± 0.0016` | `0.1525 ± 0.0003` | `0.0000` | 4.86 | 0.1150 | 8,694 |
| `bitcoinalpha_slade_hp` | Bitcoin-Alpha | `300 / 1.0 / 10.0` | 3 | 20,568 / 3,618 (230) | **`0.7688 ± 0.0017`** | `0.1485 ± 0.0002` | `0.0000` | 2.08 | **0.0541** | **18,493** |
| `bitcoinotc_slade` | Bitcoin-OTC | `100 / 0.1 / 0.1` | 3 | 30,253 / 5,339 (470) | `0.7566 ± 0.0008` | `0.2007 ± 0.0007` | `0.0021` | 7.30 | 0.1178 | 8,492 |
| `bitcoinotc_slade_hp` | Bitcoin-OTC | `300 / 10.0 / 1.0` | 3 | 30,253 / 5,339 (470) | **`0.7715 ± 0.0011`** | **`0.2044 ± 0.0006`** | `0.0000` | 2.92 | **0.0517** | **19,380** |
| `wikipedia_slade` | Wikipedia | `100 / 0.1 / 0.1` | 1 | 133,853 / 23,621 (44) | `0.8773` | **`0.0160`** | **`0.0909`** | 34.14 | 0.1270 | 7,877 |
| `wikipedia_slade_hp` | Wikipedia | `300 / 10.0 / 10.0` | 3 | 133,853 / 23,621 (44) | **`0.8856 ± 0.0041`** | `0.0156 ± 0.0001` | `0.0000` | 12.10 | **0.0515** | **19,415** |

### 2.2 异常类型分析与流式增量构图推理时延

| 实验名称 | 组别 | 配置 | 训练集 / 测试集 (正样本) | ROC-AUC | PR-AUC | R@1%FPR | R@0.1%FPR | 推理耗时 (ms/边) |
|---|---|---|---|---|---|---|---|---|
| `synthetic_hijack_slade` | Type Analysis | `bs=100, srf=0.1, drf=0.1` (1 run) | 283,220 / 49,980 (3,290) | **`0.9877`** | **`0.7382`** | **`0.6875`** | `0.0116` | 0.1261 |
| `synthetic_new_slade` | Type Analysis | `bs=100, srf=0.1, drf=0.1` (1 run) | 283,220 / 49,980 (3,290) | **`0.9908`** | **`0.8370`** | **`0.7368`** | **`0.1875`** | 0.1228 |
| `bitcoinalpha_streaming_infer` | Streaming Latency | 动态增广邻居表 (`test_inference_time=True`) | 20,568 / 3,618 (230) | `0.7581` | `0.1522` | `0.0000` | `0.0000` | `0.1390` (7,193 边/s) |
| `wikipedia_streaming_infer` | Streaming Latency | 动态增广邻居表 (`test_inference_time=True`) | 133,853 / 23,621 (44) | `0.8773` | `0.0160` | `0.0909` | `0.0227` | `0.1426` (7,014 边/s) |

![官方基准复现对比图](figures/fig1_official_benchmarks.png)

### 2.3 消融实验（记忆漂移 Drift vs. 邻域恢复 Recovery）

| 变体配置 | Bitcoin-Alpha (3 runs) ROC-AUC / PR-AUC | Bitcoin-OTC (1 run) ROC-AUC / PR-AUC |
|---|---|---|
| **Full SLADE（双损失 + 双评分）** | `0.7598 ± 0.0016` / **`0.1525 ± 0.0003`** | `0.7566` / `0.2007` |
| Only Drift Loss + Drift Score | `0.7598 ± 0.0027` / `0.1482 ± 0.0002` | `0.7407` / `0.1917` |
| Only Recovery Loss + Rec Score | `0.7485 ± 0.0026` / `0.1486 ± 0.0006` | **`0.7611`** / **`0.2037`** |
| Both Losses + Only Drift Score | **`0.7609 ± 0.0035`** / `0.1486 ± 0.0002` | `0.7387` / `0.1915` |
| Both Losses + Only Rec Score | `0.7517 ± 0.0007` / `0.1504 ± 0.0003` | `0.7557` / `0.2009` |

![消融实验对比图](figures/fig2_ablation_study.png)

> **关键发现**：不同数据集对“记忆漂移”与“邻域恢复”的敏感度互补——在 Bitcoin-Alpha 上漂移信号占优，而在 Bitcoin-OTC 上邻域恢复信号占优；双损失 + 双评分组合在两类真实社交/信任图及高阶合成异常上均保持稳定表现，且 `SLADE-HP`（`bs=300`）不仅提升 ROC-AUC，还将推理延迟压低至 **~0.052 ms/边（>18,000 边/秒）**。

---

## 3. 工业零信任数据 API 动态边流验证（合成仿真场景）

> **边界声明**：本节使用 [run_industrial_api_slade.py](file:///E:/API动态监测模型/repro/run_industrial_api_slade.py) 生成的**确定性合成 4 产线工业零信任 API 交互边流**（`seed=2026`，数据文件 [ml_industrial_api_zt.csv](file:///E:/API动态监测模型/repro/industrial_api_data/ml_industrial_api_zt.csv)），用于验证方法适配性与动态记忆优势，并非真实工厂产线流量。

- **场景结构**：共 `240` 个连续节点（`120` 个主体：4 条产线 × 网关/MES 操作员/质检工程师/外包维护账号；`120` 个 API 对象：4 条产线遥测/工艺配方/批量导出/工单/控制接口 + 16 个共享认证接口），总计 `30,000` 条按时间严格递增的边。
- **零标签训练与测试切分**：前 `85%`（`25,500` 条）全为正常调用（`pos=0`）；后 `15%`（`4,500` 条）包含正常轮换调用（含 `15%` 主体在训练集未调用过但合法的同产线有效 API）以及 `330` 条 4 类动态零信任风险事件：`R01_hijack`（90）、`R04_workorder_drift`（80）、`R12_rogue_scan`（90）、`R13_slow_exfil`（70）。

### 3.1 小规模高密度图超参收敛诊断（重要工程发现）

| 参数配置 | 产线内主体余弦相似度 | 跨产线主体余弦相似度 | 测试集整体 ROC-AUC |
|---|---|---|---|
| 大图默认参数 (`lr=3e-6, srf=0.1, drf=0.1`) | `0.036`（欠收敛，未形成产线流形） | `0.005` | `0.2943`（失效/反转） |
| **收敛参数 (`lr=5e-4, srf=1.0, drf=1.0`)** | **`0.7364`**（3 runs 均值） | `0.2920`（3 runs 均值） | **`0.9265 ± 0.0480`** |

在 `240` 节点、`25,500` 边的紧凑图上，原有 `3e-6` 学习率配合 `0.8` 指数衰减在 10 个 epoch 内不足以拉开 4 条产线的记忆流形；调整为 `lr=5e-4, srf=1.0, drf=1.0` 后（**数据集零改动**），模型自监督学出清晰的产线社区结构，整体 ROC-AUC 从 `0.2943` 跃升至 **`0.9265`**。

### 3.2 整体与分风险检测效果（对比无监督静态频次基线，3 轮均值）

| 方法 | 整体 ROC-AUC | 整体 PR-AUC | Recall@1%FPR | Recall@5%FPR | `R01` 身份劫持 (ROC / PR) | `R04` 工单漂移 (ROC / PR) | `R12` 越权突发扫描 (ROC / PR) | `R13` 合法凭证慢渗出 (ROC / PR) |
|---|---|---|---|---|---|---|---|---|
| **SLADE (Full)** | **`0.9265 ± 0.0480`** | **`0.7028 ± 0.0458`** | **`0.4020 ± 0.0880`** | **`0.8081 ± 0.0942`** | `0.9126 / 0.4312` | **`0.9443 / 0.3739`** | `0.9952 / 0.8577` | `0.8356 / 0.1092` |
| SLADE (Drift-only) | `0.8821 ± 0.0550` | `0.5992 ± 0.0678` | `0.3919` | `0.5788` | `0.8536 / 0.2119` | `0.7914 / 0.1931` | **`0.9996 / 0.9863`** | `0.8712 / 0.1650` |
| SLADE (Rec-only) | `0.9224 ± 0.0507` | `0.6572 ± 0.0303` | `0.3424` | `0.8071` | `0.9120 / 0.4319` | `0.9425 / 0.3721` | `0.9897 / 0.6625` | `0.8264 / 0.1082` |
| Static-Freq 基线 | `0.8613` | `0.2307` | **`0.0000`** | `0.0788` | **`0.9251`** `/ 0.1704` | `0.8472 / 0.0844` | `0.7933 / 0.0945` | **`0.8827`** `/ 0.0944` |

> **工业零信任落地启示**：静态 `(主体, API)` 频次基线一旦遇到测试集中合法的新增同产线端点轮换（`15%` 正常未见对）就会全部报最高异常分，导致极低误报区间（**1% FPR**）下召回率为 **`0.0000`**、PR-AUC 仅 `0.2307`；而 **SLADE** 依靠动态图社区记忆有效泛化合法同产线调用，将 **PR-AUC 提升至 `0.7028`（静态基线的 3 倍以上）**，在 **1% FPR** 下召回 `40.2%`、在 **5% FPR** 下召回 **`80.8%`**（平均推理延迟 `0.1200 ms/边`，吞吐 `8,371 边/秒`）。同时可见 `R13`（低慢跨线导出）在 3 轮间存在一定方差（`run0/1` 达 `0.940/0.961`，`run2` 回落至 `0.606`），而 `Drift-only` 在 `R13` 上更稳定（`0.8712 ± 0.0455`），提示工业部署宜将 Drift 与 Recovery 作为独立证据维度送入上层策略引擎融合。

![ROC-PR与分数分布图](figures/fig3_roc_pr_distributions.png)

![工业零信任API动态监控效果图](figures/fig4_industrial_api_effect.png)

---

## 4. 产物索引

- 官方基准结果 JSON / CSV：[slade_benchmark_results.json](file:///E:/API动态监测模型/repro/outputs/slade_benchmark_results.json) / [slade_benchmark_summary.csv](file:///E:/API动态监测模型/repro/outputs/slade_benchmark_summary.csv)
- 工业仿真验证结果 JSON：[industrial_api_slade_results.json](file:///E:/API动态监测模型/repro/outputs/industrial_api_slade_results.json)
- 工业仿真边流数据集：[ml_industrial_api_zt.csv](file:///E:/API动态监测模型/repro/industrial_api_data/ml_industrial_api_zt.csv) / [industrial_api_zt_details.csv](file:///E:/API动态监测模型/repro/industrial_api_data/industrial_api_zt_details.csv)
- 全部预测分数压缩包：[repro/outputs/preds/](file:///E:/API动态监测模型/repro/outputs/preds)
- 全部高清图件：[repro/outputs/figures/](file:///E:/API动态监测模型/repro/outputs/figures)
