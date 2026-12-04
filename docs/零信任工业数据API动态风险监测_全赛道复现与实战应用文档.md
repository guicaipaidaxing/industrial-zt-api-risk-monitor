# 零信任工业数据 API 动态风险监测：全赛道权威方法复现、实证对比与实战应用文档

> **文档定位**：本文档对应**方案 A（低流量权威公开数据集全赛道复现）**完整工程交付产物。在复用同一本地 GPU Conda 环境（[`.conda_slade`](file:///E:/API动态监测模型/.conda_slade/python.exe)）的前提下，完成了 **赛道一（API 语义载荷与未知零日拒识）**、**赛道二（C++ 流式动态图草图）**、**赛道四（无解析器日志与 K8s REST API 审计序列）**、**赛道五（工控物理过程时序与去泄漏图预测）**、**赛道六（Subjective Logic 非对称衰减融合 + OPA Rego v1 零信任联动闭环）** 的公开数据集复现，并与既有 **赛道三（`SLADE` 记忆网络）** 成果深度整合，系统阐述每类方法应对的工业数据 API 动态风险（`R01–R20 / Q1–Q6`）、核心方法论、避坑与防泄漏机制、实证数据对比以及生产环境落地架构。

---

## 第 1 章 实验总览、公开资产流量审计与科学防泄漏红线

### 1.1 方案 A 复现资产与流量审计

全部公开数据集、官方开源代码仓库、离线预训练权重及策略引擎二进制文件均由 [download_plan_a_assets.py](file:///E:/API动态监测模型/repro/tracks/download_plan_a_assets.py) 自动拉取并记录校验和于 [download_manifest.json](file:///E:/API动态监测模型/repro/tracks/download_manifest.json)。实际总下载流量严格控制在预算内：

- **实际总下载量**：`1,025,675,461 Bytes`（**`978.16 MB` / `0.9552 GB`**），低于 `1.35 GB` 预算上限；其中仅 `HDFS_v1`（`~178.00 MB`）、`SecBERT` 权重与词表（`~321.19 MB`）、`Web-Application-Attack-Datasets`（`~158.98 MB`）、`TranAD` 归档（`~122.57 MB`）、`HAI 20.07` 四个分段（`~106.52 MB`）及 `opa.exe v1.22.4`（`~61.72 MB`）占主要体量。
- **硬件与共复用环境**：`NVIDIA GeForce RTX 3070 Laptop GPU`（8 GiB VRAM），Python 3.10.19（通过 `python.exe -s` 隔离用户级目录），核心依赖为 `torch 2.4.1+cu121`、`torch-scatter 2.1.2+pt24cu121`、`transformers 4.48.3`、`scikit-learn 1.7.2`、[`doxa`](file:///E:/API动态监测模型/repro/tracks/repos/doxa/src/doxa/opinion.py) 与 [`opa.exe`](file:///E:/API动态监测模型/repro/tracks/bin/opa.exe)（`Version: 1.22.4`, `Rego Version: v1`）。

| 赛道 | 复现方法 | 公开/基准数据集 | 核心执行脚本 | 结构化结果文件 |
|---|---|---|---|---|
| **赛道一** | `SecBERT` + `Transcendent` 共形拒识 + `TFIDF-RF` | `ATRDF Dataset1`（Closed & Open-Set）+ `ECML/PKDD 2007` | [run_track1_secbert_api.py](file:///E:/API动态监测模型/repro/tracks/run_track1_secbert_api.py) | [track1_secbert_results.json](file:///E:/API动态监测模型/repro/outputs/tracks/track1_secbert_results.json) |
| **赛道二** | `AnoEdge-G / L`、`AnoGraph / AnoGraph-K`（MinGW C++） | `DARPA`（455.4 万边）+ `ISCX`（109.7 万边） | [run_track2_anograph_darpa.py](file:///E:/API动态监测模型/repro/tracks/run_track2_anograph_darpa.py) | [track2_anograph_results.json](file:///E:/API动态监测模型/repro/outputs/tracks/track2_anograph_results.json) |
| **赛道三（既有）** | `SLADE`（KDD 2024 自监督动态图记忆网络） | `Bitcoin-Alpha/OTC`、`Wikipedia`、`Synthetic-Hijack/New` + 4 产线仿真流 | [run_industrial_api_slade.py](file:///E:/API动态监测模型/repro/run_industrial_api_slade.py) | [industrial_api_slade_results.json](file:///E:/API动态监测模型/repro/outputs/industrial_api_slade_results.json) |
| **赛道四** | `NeuralLog`（无解析器 `SecBERT` Transformer）vs `DeepLog`（LSTM） | `HDFS_v1`（575,061 会话 + 31% 模板演化）+ `PerfSPEC K8s API Audit`（16,564 事件） | [run_track4_neurallog_audit.py](file:///E:/API动态监测模型/repro/tracks/run_track4_neurallog_audit.py) | [track4_neurallog_results.json](file:///E:/API动态监测模型/repro/outputs/tracks/track4_neurallog_results.json) |
| **赛道五** | `TranAD`、`USAD`、去泄漏 `GDN` + 共形不确定带 | `HAI 20.07`（50 活跃传感器）+ `BATADAL`（36 活跃传感器） | [run_track5_ics_process.py](file:///E:/API动态监测模型/repro/tracks/run_track5_ics_process.py) | [track5_ics_results.json](file:///E:/API动态监测模型/repro/outputs/tracks/track5_ics_results.json) |
| **赛道六** | `Subjective Logic (doxa)` + 非对称时间衰减 + `OPA Rego v1` | 跨赛道 1..5 真实输出校准融合 + 6 类零信任工业 API 场景 | [run_track6_zt_fusion_opa.py](file:///E:/API动态监测模型/repro/tracks/run_track6_zt_fusion_opa.py) & [industrial_zt_tiered.rego](file:///E:/API动态监测模型/repro/tracks/industrial_zt_tiered.rego) | [track6_zt_opa_results.json](file:///E:/API动态监测模型/repro/outputs/tracks/track6_zt_opa_results.json) |

### 1.2 本实验强制执行的科学防泄漏与去失真红线

1. **严格时间序/会话切分与指纹去重**：`ATRDF` 按 `Date` 排序并对 URL UUID/数字脱敏后保留最早样本去重，杜绝近重复样本跨集泄漏；`HDFS_v1` 与 `K8s API Audit` 严格按原始会话/时间戳顺向划分 `60% / 15% / 25%`；`HAI 20.07` 与 `BATADAL` 均按时间切分训练（前 `80%`）与无攻击验证（后 `20%`）。
2. **仅请求侧特征（防响应/状态泄漏）**：`ATRDF` 仅保留 `method / path / query / body` 与请求头白名单；`K8s API Audit` 训练及输入文本仅保留 `"{verb} {resource} {stage}"`，**刻意剥离 HTTP 状态码**，从而公正验证无监督模型对真实 `403 Forbidden` 事件的识别能力。
3. **修复 `GDN` 官方仓库测试集泄漏与“先知阈值”**：官方 `GDN/evaluate.py` 第 52 行将标准化用的中位数/IQR 错算在 `test_predict` 上，且 `GDN/main.py` 默认使用测试集找最佳阈值（`report='best'`）。本次复现已全部修正为**训练集 `MinMaxScaler` + 仅验证集（`Val-Normal`）计算 `med/IQR` 与 `P99` 阈值**。
4. **修复 `HAI 20.07` 训练污染与零方差常数列漂移陷阱**：`HAI 20.07` 的 `train2.csv.gz` 混有 `776` 条攻击行（索引 `70,285..157,073`），本次严格剔除 `train2`；同时发现 `train1` 中 `P2_SD01` 等 9 个传感器方差为 `0`（例如 `P2_SD01` 在 9 月 `train1` 恒为 `20`，而在 10–11 月 `test1/test2` 恒为 `0`），直接导致跨期重构误差恒定暴涨。本次严格基于训练集前 `80%` 方差剔除常数列。
5. **摒弃 `PA-F1` 作为主评判标准**：在赛道五中以**逐点 `ROC-AUC`、`PR-AUC`、`Val-P99` 逐点 `F1`、`Recall@1%FPR / 5%FPR` 与连续攻击段事件级召回率（Interval Recall）**为主指标，`PA-F1` 仅作为对照揭露其虚高失真特性。

---

## 第 2 章 全赛道方法与工业数据 API 动态风险（`R01–R20 / Q1–Q6`）覆盖映射

依据本项目风险定义文档 [工业零信任API动态风险_背景与风险清单.md](file:///E:/API动态监测模型/工业零信任API动态风险_背景与风险清单.md) 中的 20 项动态风险（`R01–R20`）与 6 项核心研究问题（`Q1–Q6`），单一模型无法覆盖全链条风险；各复现赛道在防御矩阵中的精准分工与盲区边界如下表所示：

| 风险 / 问题编号 | 核心威胁语义 | 主负责赛道与复现方法 | 实证能力覆盖说明 | 仍存在的固有盲区（需协同/OPA补足） |
|---|---|---|---|---|
| **`R14`（输入注入）/ `R15`（服务端代理）** | HTTP/API 参数载荷携带 SQLi、RCE、Log4j JNDI、路径穿越或异常回调 | **赛道一**：`SecBERT` + `Transcendent` | 识别已知多类攻击载荷，并通过共形拒识拦截未知零日变体（`LOG4J`/`RCE`） | 仅能看见单条文本；无法判断主体跨产线越权（`R02`）或物理工况安全（`R08`） |
| **`R01`（凭据滥用）/ `R12`（越权枚举）/ `R13`（慢速渗出）** | 合法身份突变访问范围、异常边缘扩张、高频扫描或低慢批量读取 | **赛道二 & 三**：`AnoEdge / AnoGraph`（快速率突发）+ `SLADE`（个体流形记忆） | `AnoEdge` 识别跨实体高密度边/子图突发；`SLADE` 通过历史交互流形容忍合法接口轮换并抓出越权/漂移 | 缺乏载荷文本深度语义（`R14`）与精确角色权限矩阵约束（`R02/R03`） |
| **`R05`（流程跳步）/ `Q3`（序列与周期）/ `R17`（接口演化）** | 多步工作流异常序列、非预期控制面 API 调用顺序及版本/模板更新漂移 | **赛道四**：`NeuralLog`（无解析器）+ `NeuralLog-NextVec` | 摆脱正则解析器脆性，在 31% 模板演化与 K8s 接口同义替换下维持语义排序能力并识别非预期权限操作 | 对纯粹稳态周期心跳轮询中的对称重排（不改变边际分布）敏感度有限 |
| **`R08`（工况不当写）/ `R09`（累积偏移）/ `R10`（物理状态篡改）/ `Q4–Q5`** | 看似合法的写操作导致多传感器耦合关系偏离物理定律与工艺边界 | **赛道五**：`TranAD` + `USAD` + `去泄漏 GDN` + 共形不确定带 | 实时监测 API 写后物理传感器相关性与跨设备因果图残差（如阀门、液位、压力异常） | 跨多月大工况换型存在阈值漂移，必须配合零标签预热校准或不确定带人工复核 |
| **`R02 / R03 / R04`（授权/工单/TTLs）/ `R18 / R20`（执行链）/ `Q1–Q2`** | 对象/属性越权、工单过期延续写入、物理安全互锁未就绪下的强行写操作 | **赛道六**：`OPA Rego v1` 确定性硬门控 + `Subjective Logic (doxa)` 融合 | **零信任硬红线绝对否决权**（即使 ML 判为全绿也可强制拦截），且非对称衰减防止攻击后快速洗白，不信任与冲突高不确定度自动升级 `L3_STEP_UP_MFA` | 依赖上层 IAM、CMDB/产线归属矩阵、工单系统及南北向采集链完整性（`R18`） |

---

## 第 3 章 赛道一：API 语义载荷监测与未知零日拒识（`SecBERT` + `Transcendent`）

### 3.1 背景与方法论

- **解决什么动态风险**：直接应对工业数据网关 HTTP/REST、GraphQL 与运维控制接口暴露面上的 **`R14`（SQL/命令/JNDI 注入攻击）**，并解决传统静态 WAF 在遭遇工业新漏洞（如未训练过的 `LOG4J`、`RCE` 利用链）时由于闭集 softmax 过自信而放行漏报的**开集未知风险**问题。
- **方法论核心**：
  1. **SecBERT 领域预训练微调**：将标准化后的 `METHOD + PATH + QUERY + HEADER + BODY` 序列输入网络安全预训练语言模型 `SecBERT`，微调序列分类头输出已知各类别及总攻击概率。
  2. **Transcendent 共形非符合度度量（NCM）与双维检验**：不同于只看最大 softmax 概率，[`compute_p_values_cred_and_conf`](file:///E:/API动态监测模型/repro/tracks/repos/transcendent/transcend/scores.py) 基于留出校准集（Calibration Set）的类别距离构造非符合度得分，为每条测试请求计算**可信度 `cred`**（样本与所预测类别正常分布的一致程度）与**置信度 `conf`**（排除其他备选类别的把握度）。当未知零日样本落在特征空间空白区时，其相对于“良性”和“已知攻击”校准集的 `cred` 同时坍缩至左侧极低值，从而触发共形拒识（Reject for MFA/Review）。

### 3.2 实证复现结果与分析

![赛道一 SecBERT 与 Transcendent 复现效果图](repro/outputs/tracks/figures/fig_t1_secbert_transcendent.png)

1. **Part A：`ATRDF Dataset1` 闭集多分类与二分类基线**（去重按时间切分：`train=1,906 / val=634 / test=636`，共 7 类）：
   - **`SecBERT`**：多分类准确率 `0.9874`、Macro-F1 **`0.9809`**；二分类（攻击 vs 正常）F1 **`0.9895`**（精确率 `1.0000`、召回率 `0.9792`、误报率 `0.0000`），`ROC-AUC = 0.9873`，`PR-AUC = 0.9957`，`Recall@1%FPR = 0.9838`；GPU 单请求推理延迟 **`3.645 ms`**（训练耗时 `117.85 s`）。
   - **对照基线 `TFIDF-RF`（随机森林）**：同样可达 Macro-F1 `0.9809`、二分类 F1 `0.9919`、`ROC-AUC = 0.9873`（训练仅 `0.96 s`）。这证明**在词汇相对固化的已知闭集上，轻量 TF-IDF 树模型已有极高性价比，Transformer 的真正不可替代性体现在语义泛化与表示空间拒识上**。
2. **Part B：`ATRDF` 隐藏未知零日漏洞（`LOG4J` 与 `RCE`）开集拒识压测**（`proper_train=1,666 / calibration=566 / test=636`，其中含 `72` 条从未在训练阶段出现过的真实 `LOG4J/RCE` 样本）：
   - **无拒识闭集直接判定**：尽管整体 Binary F1 看似达 `0.9387`，但对 `72` 条未知零日攻击的召回率仅 **`0.3056`**——有多达 **`50 / 72`（`69.44%`）** 的高危零日载荷被误分类为正常流量直接放行！
   - **接入 `Transcendent` 共形拒识后**（`Val/Cal q10` 阈值 `cred_thr_benign = 0.1045`, `cred_thr_attack = 0.1025`）：未知零日攻击的均值 `cred` 坍缩至 **`0.0299`**（正常样本均值为 **`0.4596`**，已知攻击为 **`0.4791`**）。系统以 **`20.60%`**（`131 / 636`）的复核分流率为代价，截获了 **`44`** 条原本漏报的未知载荷，将未知零日漏报从 **`50/72`（`69.44%`）暴降到 `6/72`（`8.33%`）**，且自动放行区的 Binary F1 同步跃升至 **`0.9905`**！
3. **Part C：`ECML/PKDD 2007` 跨源迁移与独立适应评估**（`raw_n=23,892`，`train=14,334 / val=4,779 / test=4,779`）：
   - **跨源零样本直推（`ATRDF -> ECML`）**：未经目标域适配直接跨数据集迁移时，指标显著下滑（Binary F1=`0.7205`，`ROC-AUC = 0.6203`，`PR-AUC = 0.7033`，`Recall@1%FPR = 0.0886`），客观证明 HTTP 头字段/业务逻辑分布变化会导致跨系统语义模型偏移。
   - **目标域适配后（`ECML` 微调）**：`SecBERT` 恢复至 Binary F1=`0.9247`、`ROC-AUC = 0.9675`、`PR-AUC = 0.9808`、`R@1%FPR = 0.8629`（推理延迟 `3.765 ms/req`）；对照 `TFIDF-RF` 取得 Binary F1=`0.9601`、`ROC-AUC = 0.9840`、`PR-AUC = 0.9896`、`R@1%FPR = 0.8795`。

### 3.3 工业数据 API 场景实战应用指南

- **部署层级与路由策略**：部署于工业数据 API 网关旁路或 L7 异步核验节点（~`3.6 ms/req` GPU 批推理）。对于高频常规测点读请求，可用 `TFIDF-RF` 或正则规则快速预筛；对携带复杂 JSON 参数/查询条件的配方写入、文件导出与运维控制 API 启用 `SecBERT + Transcendent`。
- **与零信任响应联动**：`Transcendent` 拒识样本（`cred < 0.10`）**绝不能直接等同于封号或硬断链**（防止业务系统正常版本升级引起 `20%` 误杀），而应向 OPA 传入 `conformal_rejected = true` 与高不确定度 `u`，由 OPA 统一分流至 **`L3_STEP_UP_MFA`** 或网关脱敏/二次验证队列，待校准库完成灰度样本补充后自动回归放行。

---

## 第 4 章 赛道二 & 赛道三：流式动态图异常检测（C++ `AnoEdge/AnoGraph` 与 `SLADE`）

### 4.1 背景与方法论

- **解决什么动态风险**：针对主体与 API 资源/设备端点构成的**动态访问交互图**，重点拦截 **`R01`（合法凭据劫持引发的目标集合突变）**、**`R04`（工单过期或权限收回后的持续越界行为）**、**`R12`（跨服务/跨产线突发资源枚举与横向扫描）** 以及 **`R13`（低慢跨线数据渗出）**。
- **双流派互补方法论**：
  - **赛道二：`AnoEdge-G / L` 与 `AnoGraph / AnoGraph-K`（ACM KDD 2023，纯 CPU C++）**：构建高阶时空哈希计数草图（HCMS Sketch），在恒定亚兆字节级固定内存中实现 $O(1)$ 边更新与稠密子图局部探测（无需训练与梯度反传），专门捕获高速洪水式突发扫描、横向连接膨胀与密集异常子图切片。
  - **赛道三（既有）：`SLADE`（ACM KDD 2024，GPU 自监督动态记忆网络）**：完全无标签训练，维护每个工业主体与 API 节点的动态记忆向量，同时优化**记忆演化漂移对比损失（Drift）**与**被掩码局部交互邻域恢复损失（Recovery）**。它记住了“合法同产线 API 社区流形”，因而在面对测试期新出现的正常接口轮换时不会像静态频次基线那样全部误报。

### 4.2 实证复现结果与分析

![赛道二与赛道三动态图复现效果对比图](repro/outputs/tracks/figures/fig_t2_anograph_darpa.png)

1. **赛道二公开基准 `DARPA`（`4,554,344` 条边，正样本 `60.10%`）与 `ISCX`（`1,097,070` 条边，正样本 `4.23%`）实测**（MinGW `g++ -O3 -std=c++17` 编译运行）：
   - **`DARPA` 边级检测**：`AnoEdge-G` 达到 **`ROC-AUC = 0.9707`**、**`PR-AUC = 0.9845`**、**`R@1%FPR = 0.8304`**、**`R@5%FPR = 0.9054`**（纯 C++ 总耗时 `37.983 s`，平均 `8.34 μs/边`，吞吐 **`119,905 记录/秒`**）；局部版本 `AnoEdge-L` 取得 `ROC-AUC = 0.9641`、`R@1%FPR = 0.8632`，且总耗时仅 `0.452 s`（`0.099 μs/边`，吞吐突破 **`10,075,982 记录/秒`**）。
   - **`DARPA` 子图快照级（`1,553` 个时间窗，`tw=30s`）**：`AnoGraph-K` 达到 `ROC-AUC = 0.8362`、`PR-AUC = 0.7031`、`R@5%FPR = 0.5825`（`5,411 图窗/秒`）。
   - **`ISCX` 强不平衡流量**：边级 `AnoEdge-G` `ROC-AUC = 0.9539`（`R@5%FPR = 0.8950`，`104,912 记录/秒`），而在极低误报区间（1% FPR），**图级子图草图 `AnoGraph-K` 的优势彻底显现**：`R@1%FPR` 从边级 `0.0594` 跃升至 **`0.6344`**（`ROC-AUC = 0.9487`，`PR-AUC = 0.5137`，`6,776 图窗/秒`）。
2. **与既有赛道三 `SLADE` 复现整合对比**（见 [slade_benchmark_summary.csv](file:///E:/API动态监测模型/repro/outputs/slade_benchmark_summary.csv) 与 [SLADE_复现结果报告.md](file:///E:/API动态监测模型/repro/outputs/SLADE_复现结果报告.md)）：
   - **KDD 2024 公开动态图**：`Bitcoin-Alpha` `SLADE-HP` 达 `ROC-AUC = 0.7688 ± 0.0017`（吞吐 `18,493 边/秒`），`Bitcoin-OTC` 达 `0.7715 ± 0.0011`（`19,380 边/秒`），`Wikipedia` 达 `0.8856 ± 0.0041`（`19,415 边/秒`），`synthetic_hijack` 与 `synthetic_new` 高阶异常分别达 `0.9877` 与 `0.9908`。
   - **4 产线零信任工业 API 仿真流（`240` 节点、`30,000` 边，修正小图超参 `lr=5e-4, srf=1.0, drf=1.0` 后）**：静态频次基线因测试集 `15%` 正常未见接口轮换导致 **`R@1%FPR = 0.0000`**、`PR-AUC = 0.2307`；而 **`SLADE` 无标签自监督学出产线社区流形（产线内余弦相似度 `0.7364` vs 跨产线 `0.2920`）**，整体 `ROC-AUC = 0.9265 ± 0.0480`、**`PR-AUC = 0.7028 ± 0.0458`**（静态基线的 3 倍+）、`R@1%FPR = 0.4020`、`R@5%FPR = 0.8081`（`0.1200 ms/边`），分风险下 `R12`（越权突发扫描）`Drift-only` 更达 `0.9996 ROC / 0.9863 PR`，而 `R04`（工单漂移）`Recovery` 贡献更大（`0.9425 ROC`）。

### 4.3 工业数据 API 场景快慢双轨部署架构

- **快轨边网关（`AnoEdge / AnoGraph-K` C++ 微秒级前置阻断）**：直接嵌入工业云边网关或 API 流量探针侧，凭借 `<10 μs/边`（百万至千万级/秒）与极低固定内存开销，毫秒级捕获 DoS/暴力枚举突发（`R11 / R12`），尤其推荐将 `AnoGraph-K` 用于时间窗子图聚合，捕获分散式慢速横向渗透，在 1% FPR 下仍保住高召回。
- **慢轨个体画像引擎（`SLADE` 流式 GPU 服务）**：按 `0.12 ms/边`（`8,371 边/秒`）持续更新每个工程师账号、产线边缘网关和微服务的工作记忆向量。生产实践建议将 `SLADE` 的 **Drift（短期突跳）与 Recovery（长期社区归属偏离）作为两路独立信号**同时汇报给赛道六，兼顾 `R12/R13` 与 `R01/R04` 的互补优势。

---

## 第 5 章 赛道四：无解析器日志与 K8s REST API 审计序列监测（`NeuralLog` vs `DeepLog`）

### 5.1 背景与方法论

- **解决什么动态风险**：针对微服务/容器化工业平台及集群控制面的 **`R05`（异常操作序列与敏感业务流滥用）**、**`R03`（非预期高危控制面 API 操作与越权拒识审计）**，以及持续集成与组件迭代带来的 **`R17`（日志模板/API 端点命名演化引发的规则与解析器失效漂移）**。
- **方法论核心**：
  - **传统解析器依赖路线（`DeepLog`, CCS 2017）**：必须通过正则或 Drain/Spell 解析器先将每条文本映射为离散整数事件 ID（如 `E1..E29`），再训练 LSTM 预测下一步事件 Top-$g$ 候选。一旦系统发版变更日志措辞或新版本 API 上线，解析器失配并输出 `<UNK>`，触发误报雪崩。
  - **无解析器深度语义路线（`NeuralLog`, ASE 2021）**：**彻底绕过日志解析器**，直接将原始日志/审计文本 `"<verb> <resource> <stage>"` 送入冻结预训练 Transformer（本复现统一采用离线 `SecBERT` 进行 Token 均值池化提取 `768` 维语义向量），叠加正弦位置编码（Sinusoidal Positional Encoding）与 `12` 头 `TransformerEncoderLayer` 进行序列建模。在无监督审计场景下，进一步构建 **`NeuralLog-NextVec`** 因果预测下一事件归一化语义向量的余弦距离 $1 - \cos(\hat{v}_t, v_t)$。

### 5.2 实证复现结果与关键洞察

![赛道四无解析器 NeuralLog vs 传统 DeepLog 复现图](repro/outputs/tracks/figures/fig_t4_neurallog_vs_deeplog.png)

1. **`HDFS_v1` 大规模分布式系统会话日志（`575,061` 条会话，严格按行时间顺向切分：`train=345,036 (Fail=11,158) / val=86,259 (Fail=2,414) / test=143,766 (Fail=3,266)`）**：
   - **常规未演化测试集（Clean Test）**：
     - **`NeuralLog`**：`ROC-AUC = 1.0000`（`0.999996`）、`PR-AUC = 0.9998`、**`F1 = 0.9607`**（`Precision = 0.9244`, `Recall = 1.0000`, `FPR = 0.0019`, 验证集校准阈值 `0.0111`）。
     - **`DeepLog`（验证集选优 $g=12$）**：`ROC-AUC = 0.8521`、`PR-AUC = 0.8126`、`F1 = 0.8326`（`Precision = 0.8454`, `Recall = 0.8203`, `FPR = 0.0035`）。
   - **31.03% 日志模板演化压测（将 29 个模板中的 9 个 `E2/E3/E4/E6/E9/E11/E18/E21/E26` 在保持原意前提下同义改写，零重训直推）**：
     - **`DeepLog` 全面崩溃**：静态解析器无法识别新措辞，大面积映射为 `<UNK>` 越界，导致 **`ROC-AUC` 暴跌至 `0.3097`**（倒挂低于随机猜测 `0.5`）、**`PR-AUC` 崩溃至 `0.0163`**、**正常流量误报率 `FPR = 1.0000`**（`F1 = 0.0369`）。
     - **`NeuralLog` 零重训强保持语义排序与深刻工程启示**：依托 `SecBERT` 对同义改写的平滑嵌入，`NeuralLog` 在**零重训**条件下保持了 **`ROC-AUC = 0.8922`**、**`PR-AUC = 0.7352`**（是 `DeepLog` 的 **45 倍**！）与 **`Recall@1%FPR = 0.7697`**。然而，**如实观测到一个关键工程细节**：若死板沿用极紧的旧验证集概率阈值（`0.0111`），微小的嵌入偏移仍会导致固定阈值下 `FPR` 升至 `1.0000`（`F1 = 0.0444`）！这有力证明：**“无解析器语义编码保住了特征可分排序，但生产端仍必须配合赛道六的动态置信度校准/不确定度升级，不可死守闭集极值阈值”**。
2. **真实集群审计流量：`PerfSPEC Kubernetes API Server Audit`（`16,564` 条事件，严格仅用前 `60%` 正常 `2xx` 窗口 `8,176` 条做全无监督训练，文本剥离 HTTP 状态码防泄漏）**：
   - **真值口径声明**：该公开数据源自真实 Helm 装卸压测，原生无二进制入侵标签，包含 `71` 条真实 `403 Forbidden`（主要集中于早期节点启动观察期）。本实验对无监督模型开展了三项透明评估：
     1. **真实 `403 Forbidden` 拒识事件检验（`41` 个含历史上下文窗口 vs `3,289` 测试正常 `2xx` 窗口）**：模型从未见过任何 `403` 及状态码标签，仍成功发现高危异常模式，`NeuralLog-NextVec` 取得 **`ROC-AUC = 0.9622`**、`PR-AUC = 0.2257`、`Recall@5%FPR = 0.6585`、`F1 = 0.3301`（优于 `DeepLog-K8s` 选优 $g=30$ 的 `ROC = 0.9560`、`PR = 0.1305`、`R@5%FPR = 0.4634`、`F1 = 0.2772`）。
     2. **受控权限提升注入探针（向普通非管理员上下文注入 `create secrets` / `patch clusterrolebindings` / `delete apiservices`）**：`NeuralLog-NextVec` **`ROC-AUC = 0.9894`**、**`PR-AUC = 0.8965`**、**`F1 = 0.8020`**（`Recall = 0.8200`）；而 `DeepLog-K8s` `F1` 仅 `0.5357`（`Recall = 0.4500`）。
     3. **良性 K8s API 同义演化漂移（如 `watch -> observe`, `secrets -> secret_objects`）**：无进化前两者正常 `FPR` 相近（`1.37%` vs `1.40%`），演化后 `DeepLog-K8s` 误报率翻至 `5.20%`（增长 `3.7 倍`），`NeuralLog-NextVec` 仅缓升至 **`3.44%`**。
     4. **如实记录的阴性对照发现**：在受控“顺序跳步（将周期性查询窗口倒序重排）”探针中，二者 `ROC-AUC` 仅 `0.0343 / 0.4310`，原因在于 K8s 测试后段主要为同质化的 `get leases / configmaps` 心跳轮询，对称倒排不破坏平稳边际语义——证明仅当工作流存在强前后依赖状态转换（如创建-校验-签发）时，序列倒排才触发可测偏离。

### 5.3 工业数据 API 场景实战应用指南

- **适用定位**：取代传统基于固定正则表达式的 SIEM/K8s Audit 日志规则引擎，作为工业云平台 API 审计流与微服务控制面的语义序列监测器。
- **落地关键实践**：将每条 K8s/工业控制面请求投影为紧凑结构化语句 `"{principal_role} {verb} {resource} {stage}"`，在无标注历史 `2xx` 基线上运行无监督 `NeuralLog-NextVec`。当版本发布引发 API 字段/模板变更（`R17`）导致余弦距离整体温和上抬时，禁止直接自动熔断，而应结合 `DeepLog` OOV 率与历史正常分位数漂移检测向 OPA 发送“疑似版本演化高不确定度”信号（升级 `L3_STEP_UP_MFA` 并触发校准窗口自适应）。

---

## 第 6 章 赛道五：工业物理过程与 OT 传感器数据时序监测（`TranAD` / `USAD` / 去泄漏 `GDN` + 共形不确定带）

### 6.1 背景、方法论与重大防泄漏/工程修复

- **解决什么动态风险**：直接针对工业数据 API **写入/控制生效后**引发的物理过程异常，对应 **`R08`（合法写操作在不安全工况下执行）**、**`R09`（多步微小调节累积越限）**、**`R10`（遥测数据被篡改或冻结）** 与 **`Q4–Q5`（工况安全性与端到端物理效果核验）**。
- **三类权威模型**：
  1. **`TranAD`（VLDB 2022）**：两阶段自条件焦点分数 Transformer，第一阶段粗重构提取趋势残差作为焦点提示，第二阶段引入自我条件注意力放大微弱传感器偏离。本复现通过动态垫片适配了 PyTorch 2.4 传递的 `is_causal` 参数，保持原始模型结构不变。
  2. **`USAD`（KDD 2020）**：双解码器对抗自编码器（`W1`, `W2`），利用极小极大对抗重构放大正常边界附近的微弱物理异常。
  3. **去泄漏 `GDN`（AAAI 2021 图偏差网络）**：基于内置 `torch_scatter` 实现 `GraphLayer` 垫片，严格学习传感器间 Top-$k$ 有向注意力拓扑关系预测当前采样点；**彻底根治官方源码中用测试集计算误差 `median/IQR` 以及用 `report='best'` 挑选测试阈值的两处严重数据泄漏**，全程仅使用验证集（`Val-Normal`）进行每传感器误差标准化与阈值定标。
- **本次公开基准发现的三大实战级数据陷阱**：
  1. **`HAI 20.07` 训练集混杂攻击 & 零方差传感器跨期突变**：诊断核验发现 `train2.csv.gz` 混有 `776` 条攻击行故必须排除；且 `train1`（9 月采集，59 个传感器）中 **`P2_SD01` 等 9 列方差恒为 `0`**——其中 `P2_SD01` 在 9 月 `train1` 恒为 `20`，但在 10–11 月 `test1 / test2` 中变为 `0`！若不基于训练集 `std > 1e-8` 过滤零方差列，`MinMaxScaler` 会对每个测试点施加 `-20.0` 的巨型伪误差，导致三模型在静态 `Val-P99` 阈值下 `FPR = 100%`（`F1` 跌至正样本两倍先验值 `0.076`）。
  2. **`HAI 20.07` 跨 6 周大工况偏移**：`train1`（2019-09-11~15）与 `test1`（10-29~11-01）、`test2`（11-04~06）相隔 6 周以上，剔除 9 个常数列后仍有 30+ 传感器运行设定点漂移，使得 9 月静态 `Val-P99` 依然全部报警（`F1@ValP99 = 0.0758`）。为此我们在保留原生静态 `Val-P99` 如实对比的同时，补充了**零标签因果启动预热阈值（Causal Warm-up P99，仅取每个测试战役前 `250` 步 ≈ `20.8` 分钟确认 `attack=0` 的纯正常预热段定标）**，科学剥离跨月工况整体偏移与真实攻击检出能力。
  3. **`BATADAL` 格式与标签陷阱**：`dataset04.csv` 列名含前导空格（需 `.str.strip()`），且正常标签编码为 **`-999`** 而非 `0`（仅 `ATT_FLAG == 1` 为攻击共 `219` 步）；同样存在 `7` 个训练集零方差泵状态列需基于训练集 `std > 1e-8` 剔除，留存 `36` 维活跃物理通道。

### 6.2 实证复现结果与去 `PA-F1` 失真铁证

![赛道五工业物理过程时序监测及共形分流图](repro/outputs/tracks/figures/fig_t5_ics_hai_batadal.png)

1. **`HAI 20.07`（5 秒均采样，50 维活跃传感器；`train=49,526 / val=12,374 / test1=58,310(pos=2,325) / test2=30,590(pos=1,205)`）**：
   - **`test2`（11 月同季工况段）**：
     - **`TranAD` 表现最优**：**`ROC-AUC = 0.8089`**、**`PR-AUC = 0.5791`**、`Recall@1%FPR = 0.5419`、`Recall@5%FPR = 0.6357`；在零标签因果预热 `WuP99` 阈值下取得逐点 **`F1 = 0.6401`**（`Precision = 0.8702`, `Recall = 0.5062`, `FPR = 0.0031`, 事件段召回 `6/10=0.600`），而若采用传统注水指标 `PA-F1` 则虚高至 `0.8324`（跨月静态 `ValP99` 阈值 F1 仍受 6 周底噪迁移限制为 `0.0758`）。单步推理延迟仅 **`0.0087 ms/step`**。
     - **`USAD`**：`ROC-AUC = 0.7914`、`PR-AUC = 0.4707`、`F1@WuP99 = 0.5529`（`Precision = 0.8670, Recall = 0.4058, FPR = 0.0026`，`PA-F1 = 0.7639`），推理极快（`0.0033 ms/step`）。
     - **`GDN_leak_fixed`**：`ROC-AUC = 0.7438`、`PR-AUC = 0.4779`、`F1@WuP99 = 0.4626`（`PA-F1 = 0.5536`）。
   - **`test1`（跨工况漂移显著段）**：三者 `ROC-AUC` 分别回落至 `TranAD=0.6543 (PR=0.2910)`、`USAD=0.6150 (PR=0.2074)`、`GDN=0.5902 (PR=0.1989)`，即使是因果预热阈值在 `test1` 后段大幅工况切换时仍产生 `36.6%~44.6%` 误报率——这如实警示**在多工况频繁切换的产线中，无工况标签的单一全局模型极易将正常大跨度换型判为异常**。
   - **`Transcendent` 共形拒识（严格时间序 `test1` 校准 -> `test2` 评测，`TranAD`, `alpha=0.10`）**：将置信区间外模糊点分流复核后，保留区 **`F1` 从 `0.6401` 升至 `0.7974`**（`Recall` 从 `0.5062` 升至 `0.7358`，`Precision` 保持 `0.8702`），**漏报样本（FN）由 `595` 条锐减至 `219` 条**；但因 `test1` 与 `test2` 仍存在跨时段域偏移，分流复核率高达 **`50.93%`**，客观提示共形校准库应取自同季近似工况。
2. **`BATADAL` 供水管网基准（36 维活跃传感器；`train=6,998 / val=1,743 / test=4,167(pos=219)`，全部阈值严格仅源自 `Val-Normal P99`）**：
   - **`GDN_leak_fixed` 全面领跑**：即使彻底堵死测试集统计泄漏与先知阈值，依然取得 **`ROC-AUC = 0.8226`**、**`PR-AUC = 0.5466`**、**逐点 `F1@ValP99 = 0.5451`**（`Precision = 0.4777`, `Recall = 0.6347`, `FPR = 0.0385`, `R@1%FPR = 0.5068`, **连续攻击段事件召回 `5/5 = 100%`**），证明传感器图因果结构对供水/管道耦合篡改最具物理区分力（推理耗时 `0.0589 ms/step`）。
   - **`TranAD`**：`ROC-AUC = 0.8981`、`PR-AUC = 0.5020`、`Recall@1%FPR = 0.4064`，但 `ValP99` 固定阈值偏低导致 `FPR = 0.5175`，逐点 `F1` 仅 `0.1669`（`IntRec = 1.000`, `PA-F1 = 0.1765`）。
   - **反面教材——用 `USAD` 戳破 `PA-F1` 学术泡沫**：在严谨逐点评价下，`USAD` 仅检出极少量单点（**`pointwise_F1 = 0.1115`**, `Recall = 0.0685`, `ROC = 0.5815`, `PR = 0.1169`, `IntRec = 0.600`）；然而一旦套用广受诟病的 **`PA-F1`**，只要在 3 段漫长攻击中碰巧命中个别点就把整段算作召回，**瞬间把 `0.1115` 膨胀 7.2 倍虚假拉升至 `0.8019`**！若在生产中误信 `PA-F1 = 0.80` 而上线该模型，实际将遗漏超 93% 的持续攻击时刻！
   - **零标签单类共形不确定带分流（`BATADAL` 仅用 `Val-Normal` 计算 $p$-value 划定 `p in [0.003, 0.05]` 模糊带）**：仅以 **`6.84%`** 的极低复核代价（未动用任何测试集标签！），就从边界地带拦截捕获了 `30` 个高危边界攻击点（占全部攻击样本 `13.70%`），并把明确决策区的 **`Precision` 从 `0.4810` 推高到 `0.6744`**、**逐点 `F1` 从 `0.5472` 提升到 `0.6427`**！

### 6.3 工业数据 API 场景实战应用指南

- **部署定位**：在工控 PLC 参数设定 API、SCADA 遥测采集接口的下游实现**“写后物理状态核验”**与持续异常监测（对应 `Q4 / Q5`）。高耦合流程工业（化工、水务、热网）优先选用基于节点图的 **`GDN`**，通用高频时序首选 **`TranAD`**（`8.7 μs/步` 超低延迟）。
- **必须落地的工程护栏**：(1) **按工况模式切分基线**，并在剔除零方差状态字/开关量后再做缩放，或接入基于正常启动预热窗的因果自校准模块；(2) **生产门限验收严禁使用 `PA-F1`**，须考核逐点 `PR-AUC`、`Recall@1%FPR` 与单事件首次告警延迟；(3) 对处于单类共形模糊带（$p \in [0.003, 0.05]$）的操作（如 `BATADAL` 中的 6.84% 边界工况），联动 OPA 下发 `L3_STEP_UP_MFA` 或工单双人确认，避免因轻微工况切换而盲目断连生产 PLC。

---

## 第 7 章 赛道六：零信任动态融合与 OPA Rego v1 五级联动闭环

### 7.1 背景与方法论

前五个赛道产出的都是**局部且异构的机器学习/统计分数**（BERT 概率、图草图计数、Transformer 重构 MSE、余弦距离），直接将它们硬编码进网关会导致三个零信任痛点：(1) 检测器相互矛盾时无法识别认知不确定度；(2) 攻击者短促试探后蛰伏不动，普通均值窗口迅速将其信任分“洗白”；(3) 缺乏对产线归属、工单有效期与安全互锁等**确定性红线**的硬执行。为此，赛道六构建了“**`Subjective Logic (doxa)` 证据数学融合 + 非对称时间衰减 + `OPA Rego v1` 确定/动态双层裁决**”的统一闭环引擎：

1. **三元组主观逻辑映射 $\omega = (b, d, u, a)$**：使用 [`doxa.Opinion`](file:///E:/API动态监测模型/repro/tracks/repos/doxa/src/doxa/opinion.py) 将每个经过正常中位数与阈值双向尺度校准后的赛道得分映射为可信度 $b$（Belief，支持访问合法）、不信任度 $d$（Disbelief，支持攻击/风险）与认知不确定度 $u$（Uncertainty，满足 $b+d+u=1$，基础值设为 $0.04$ 并由共形拒识 `cred<0.10` 或 OOV 漂移显著抬高）。
2. **可靠度折扣与共识妥协融合（`Trust Discounting + CCF`）**：各赛道依据历史验证集稳健性持有非教条可靠度先验 $\tau_i$（`u >= 0.05`），经 $\tau_i \otimes \omega_i$ 折扣后输入 **`Opinion.ccf`（van der Heijden 2018 共识妥协融合）**。与传统加权平均 `WBF` 最大不同在于：**当各检测器高度一致时，`CCF` 大幅压缩整体不确定度 $u$；一旦跨检测器产生分歧，`CCF` 会将全部冲突剩余质量直接转化为高昂的 $u^{\text{fused}}$！**
3. **非对称指数时间衰减（$\lambda_d < \lambda_b$）**：信任衰减快（$\lambda_b = 0.20 / \text{min}, t_{1/2} = 3.47\text{ min}$），而风险不信任记忆消退慢 6.7 倍（$\lambda_d = 0.03 / \text{min}, t_{1/2} = 23.10\text{ min}$），消退的质量全部自动流向不确定度 $u$，确保静默潜伏期主体处于高警惕状态而非瞬间放行。
4. **`OPA Rego v1` 五级联动与硬红线兜底（[industrial_zt_tiered.rego](file:///E:/API动态监测模型/repro/tracks/industrial_zt_tiered.rego)）**：
   - **第一优先硬零信任门控（不可被任何 ML 绿分绕过）**：RBAC 接口动作权限矩阵、Token TTL 超时（`>900s`）、产线/租户越界（`line_id` 归属）、高危写操作无激活工单（`requires_workorder && !workorder_active`）、OT 物理安全联锁未就绪（`safety_interlock_ok == false`）-> **命中任一条即强制 `L4_REVOKE_DENY`**。
   - **第二优先动态主观逻辑五级策略（按数据敏感度 `L1..L4` 自适应收紧门限）**：`L0_ALLOW`（标准追踪 500 rps）-> `L1_ALLOW_AUDIT`（增强审计 100 rps）-> `L2_THROTTLE_MASK`（限流 20 rps + 配方/PII 字段脱敏）-> `L3_STEP_UP_MFA`（强认证挑战与人工核验）-> `L4_REVOKE_DENY`（SIEM 关键锁定与吊销）。

### 7.2 实证联动测试与 OPA 实机裁决结果

![赛道六主观逻辑融合与非对称衰减闭环图](repro/outputs/tracks/figures/fig_t6_zt_fusion_overview.png)

基于 Tracks 1..5 `.npz` 中抽出的**真实分布样本分**输入 `OPA v1.22.4` 引擎实机求值（`opa.exe eval` 验证日志完整留存于 [track6_zt_opa_results.json](file:///E:/API动态监测模型/repro/outputs/tracks/track6_zt_opa_results.json)），6 个典型零信任工业 API 场景 **`all_opa_invariants_passed = True`**（100% 精准匹配）：

| 场景编号与真实样本来源 | `CCF` 融合观点 `(b, d, u)` | `WBF` 对照 `u` | 资源敏感级 / 硬条件 | `OPA Rego v1` 实机裁决 | 核心触发依据与安全语义验证 |
|---|---|---|---|---|---|
| **`S1` 常规班次遥测读取**（4 赛道中位正常） | `(0.9708, 0.0291, 0.0002)` | `0.1116` | `L1_PUBLIC` / 全合规 | **`L0_ALLOW`** (500 rps) | 4 赛道一致压低 `u` 至 `0.0002` -> 零阻力顺畅放行 |
| **`S2` 敏感工艺配方读取**（`P80..85` 正常抖动） | `(0.9400, 0.0570, 0.0030)` | `0.1431` | `L3_RECIPE` / 全合规 | **`L1_ALLOW_AUDIT`** (100 rps) | 高敏感资源叠加低微风险 -> 自动启用增强审计追溯 |
| **`S3` 跨检测器冲突+API 演化**（`SecBERT` 绿 vs `SLADE R04`+`K8s OOV`） | `(0.2787, 0.0804, 0.6408)` | **`0.1533`** | `L3_RECIPE` / 全合规 | **`L3_STEP_UP_MFA`** (挑战) | **`CCF` 将跨器分歧转成 `u=0.6408`**（而 `WBF` 误将 `u` 压低为 `0.1533` 差点放过），触发 `MFA` |
| **`S4` 隐藏零日载荷 `LOG4J/RCE`**（真实 `cred=0.0000`） | `(0.8405, 0.0259, 0.1336)` | `0.2763` | `L2_BATCH` / `conformal_rejected=true` | **`L3_STEP_UP_MFA`** (挑战) | 虽原生分类器误判正常且 `SLADE` 未报警，共形拒识直接触发 `L3` 拦截 |
| **`S5` 多轨实锤攻击**（`DARPA`+`SLADE R12`+`HDFS`+`HAI`） | `(0.0048, 0.4489, 0.5463)` | `0.1126` | `L4_PLC` / 工单合规 | **`L4_REVOKE_DENY`** (锁定) | 跨 5 轨攻击证据形成高不信任 `d=0.4489 >= 0.35` -> 立即吊销阻断 |
| **`S6` ML 低风险但违反零信任红线**（借 `S1` 正常绿分） | `(0.9708, 0.0291, 0.0002)` | `0.1116` | `L4_PLC` / **跨线+无工单+互锁错** | **`L4_REVOKE_DENY`** (锁定) | 精准命中 RBAC/跨产线/缺工单/OT 互锁 4 条硬规则，证明 ML 无法削弱零信任硬底座 |

**静默潜伏期非对称衰减对比（`t=0..30 min`）**：攻击者在 `t=10..12` 突发试探后随即潜伏发送纯正常心跳或静默。实测显示：**传统对称遗忘机制（$\lambda=0.25$）仅用 `5 分钟` 就将不信任度 $d$ 洗白到 `< 0.12`**（`t=30` 时只余 `0.0036`）；而**非对称衰减（$\lambda_b=0.20, \lambda_d=0.03$）在整个 `18 分钟` 静默观察窗内始终将账号锁定在 `L3/L4` 强审区**（`t=30` 时 $d$ 仍高达 **`0.1803`**，处于 `L2` 限流脱敏警戒），彻底封堵攻击者“打一枪换个姿势等冷静”的洗白逃逸窗口。

---

## 第 8 章 零信任工业数据 API 生产级分层落地架构、选型与边界

### 8.1 生产级融合监测与控制闭环架构

```mermaid
flowchart TD
    Req["工业 API 请求流量 (HTTP/REST / gRPC / OPC UA 代理 / K8s Audit)"] --> GW["工业零信任 PEP 网关 (Envoy / API Gateway)"]
    GW --> FastPath["快轨微秒层: OPA 硬红线检查 + C++ AnoEdge/AnoGraph-K 草图"]
    GW --> SemPath["语义深度层 (L7 旁路): TFIDF-RF 预筛 -> SecBERT + Transcendent 共形拒识"]
    GW --> SeqPath["审计与图记忆层 (毫秒流式): SLADE 双流形(Drift/Rec) + NeuralLog-NextVec"]
    GW --> OTPath["写后物理核验层 (工控旁路): TranAD / 去泄漏 GDN + Val-Normal 共形边界带"]

    FastPath --> Doxa["证据融合引擎: doxa Subjective Logic (信任折扣 + CCF冲突转u + 非对称衰减)"]
    SemPath --> Doxa
    SeqPath --> Doxa
    OTPath --> Doxa

    Doxa --> OPA["OPA Rego v1 策略决策点 (PDP): 数据敏感级 L1..L4 自适应门限"]
    OPA --> Tier0["L0/L1: 放行或增强审计追迹"]
    OPA --> Tier2["L2: 降速限流 + 配方/PII 响应字段动态脱敏"]
    OPA --> Tier3["L3: Step-Up MFA 挑战 / 运维二次审批 (捕获零日与演化不确定性)"]
    OPA --> Tier4["L4: 立即阻断 / 令牌吊销 / SIEM 告警与 PLC 控制权锁定"]
```

### 8.2 分层选型建议与明确工程边界

1. **资源受限边侧 / OT 车间网关**：只运行 **OPA 硬门控 + `AnoGraph-K` C++ 草图（CPU 即可千万级吞吐）+ `TranAD` 轻量时序（`0.0087 ms/步`）**，通过低算力成本先守住物理互锁、突发枚举和明显过程越界红线。
2. **工业云 / 区域平台 API 集中控制面**：全量开启 **`SecBERT + Transcendent`（3.6 ms/req）+ `SLADE`（`0.12 ms/边`）+ `NeuralLog-NextVec` + `GDN`（强耦合流程工艺推荐）+ `doxa + OPA v1`** 全套联动，把不确定度管理纳入工单审批与 MFA 联动之中。
3. **现存局限性与下一步工业化落地边界**：
   - **工控跨季大工况迁移仍需场景标定**：`HAI 20.07` `test1` 实证显示，若产线大跨度换型而模型未接收“当前工况模式编号（Mode ID）”作为条件上下文，单纯依赖全局无条件模型会在切换期拉高误报率。生产上线时建议按 `产品型号/工艺段` 建立多套切换校准基准。
   - **周期性轮询信号中的对称排布限制**：`K8s Audit` 中的阴性结论表明，高频心跳轮询流缺少强前后顺序依赖；因此需将 `NeuralLog` 重点聚焦于具状态变更意义的 `create / update / patch / delete / setpoint` 核心写与控制链路。
   - **非对称衰减需配合人工核销复位通道**：为防合法运维在遭受误警锁定后长期受阻，生产系统需为 `L3_STEP_UP_MFA` 成功完成二次强认证与工单复核的账号提供显式的“安全复核清空 disbelief 通道”。

---

## 附录：核心复现与验证产物全索引

- **总控与资产清单**：[download_plan_a_assets.py](file:///E:/API动态监测模型/repro/tracks/download_plan_a_assets.py) | [download_manifest.json](file:///E:/API动态监测模型/repro/tracks/download_manifest.json)
- **核心复现脚本**：[run_track1_secbert_api.py](file:///E:/API动态监测模型/repro/tracks/run_track1_secbert_api.py) | [run_track2_anograph_darpa.py](file:///E:/API动态监测模型/repro/tracks/run_track2_anograph_darpa.py) | [run_track4_neurallog_audit.py](file:///E:/API动态监测模型/repro/tracks/run_track4_neurallog_audit.py) | [run_track5_ics_process.py](file:///E:/API动态监测模型/repro/tracks/run_track5_ics_process.py) | [run_track6_zt_fusion_opa.py](file:///E:/API动态监测模型/repro/tracks/run_track6_zt_fusion_opa.py)
- **零信任策略与可视化绘图**：[industrial_zt_tiered.rego](file:///E:/API动态监测模型/repro/tracks/industrial_zt_tiered.rego) | [plot_all_tracks.py](file:///E:/API动态监测模型/repro/tracks/plot_all_tracks.py)
- **结构化实验输出 JSON**：[track1_secbert_results.json](file:///E:/API动态监测模型/repro/outputs/tracks/track1_secbert_results.json) | [track2_anograph_results.json](file:///E:/API动态监测模型/repro/outputs/tracks/track2_anograph_results.json) | [track4_neurallog_results.json](file:///E:/API动态监测模型/repro/outputs/tracks/track4_neurallog_results.json) | [track5_ics_results.json](file:///E:/API动态监测模型/repro/outputs/tracks/track5_ics_results.json) | [track6_zt_opa_results.json](file:///E:/API动态监测模型/repro/outputs/tracks/track6_zt_opa_results.json)
- **既有 SLADE 对照文档与结果**：[SLADE_复现结果报告.md](file:///E:/API动态监测模型/repro/outputs/SLADE_复现结果报告.md) | [slade_benchmark_summary.csv](file:///E:/API动态监测模型/repro/outputs/slade_benchmark_summary.csv) | [industrial_api_slade_results.json](file:///E:/API动态监测模型/repro/outputs/industrial_api_slade_results.json)
- **高清实验图表 PNG**：[fig_t1_secbert_transcendent.png](file:///E:/API动态监测模型/repro/outputs/tracks/figures/fig_t1_secbert_transcendent.png) | [fig_t2_anograph_darpa.png](file:///E:/API动态监测模型/repro/outputs/tracks/figures/fig_t2_anograph_darpa.png) | [fig_t4_neurallog_vs_deeplog.png](file:///E:/API动态监测模型/repro/outputs/tracks/figures/fig_t4_neurallog_vs_deeplog.png) | [fig_t5_ics_hai_batadal.png](file:///E:/API动态监测模型/repro/outputs/tracks/figures/fig_t5_ics_hai_batadal.png) | [fig_t6_zt_fusion_overview.png](file:///E:/API动态监测模型/repro/outputs/tracks/figures/fig_t6_zt_fusion_overview.png)
