# 零信任场景下工业数据 API 动态风险监测：领域背景、数据集全景、18 个核心模型与可复现方法论

> **文档定位**：面向科研论证与工程原型构建的全景技术调研报告。本文首先对工作区 `E:/API动态监测模型` 中既有研究材料进行客观代码与方法论审计，在此基础上系统补齐**领域标准与痛点、7 层全谱系数据集、6 大技术支柱 × 18 个精选可复现核心模型**，并提出端到端架构与可复现评测协议。
>
> **本地参考资产说明**：本报告严格保留既有目录所有原始文件不做覆盖，所有本地引用路径均已核验真实存在。

---

## 第 0 章 已有文件夹（`e:\API动态监测模型`）客观审计与取舍结论

既有文件夹（调研日期标注为 `2026-11-12` 至 `2026-11-13`）包含两份主文档、多份仓库源码审计及两条 Python 基线脚本。经逐文件核查源码、实验结果 JSON 与评估逻辑，得出以下“保留—剔除—补齐”三类审计结论。

### 0.1 高价值、建议直接沿用的资产

1. **风险定义与任务基座非常扎实**：
   - [工业零信任API动态风险_背景与风险清单.md](file:///E:/API动态监测模型/工业零信任API动态风险_背景与风险清单.md) 及 `research/risk_background/` 下的三份细化文档（[identity_api.md](file:///E:/API动态监测模型/research/risk_background/identity_api.md)、[ot_process.md](file:///E:/API动态监测模型/research/risk_background/ot_process.md)、[observability.md](file:///E:/API动态监测模型/research/risk_background/observability.md)）依据 **NIST SP 800-207/207A**、**NIST SP 800-82r3**、**2026-04-29 CISA 等多机构 OT 零信任联合指南**、**OWASP API Security Top 10 (2023)** 及 **MITRE ATT&CK for ICS**，系统梳理了 **R01–R20** 二十项可观测动态风险与 **Q1–Q6** 优先研究任务。
   - 其核心方法论边界极清醒：明确区分“静态弱点 / 运行期攻击 / 上下文变化引发的动态风险”，坚持**“异常 ≠ 恶意”**、**“HTTP 200/403 ≠ 授权真值”**、**“不可用响应字段参与前置拦截”**，可直接作为本研究的威胁模型基准。
2. **源码陷阱与评估泄漏审计可信度高**：
   - [方法仓库核验与场景覆盖.md](file:///E:/API动态监测模型/research/方法仓库核验与场景覆盖.md) 与 [existing_repo_audit.md](file:///E:/API动态监测模型/research/existing_repo_audit.md)（含 `diverse_method_audit.md`、`http_method_audit.md`）定位了多个经典开源仓库的真实缺陷，避免后续复现踩坑：
     - **Anomaly Transformer**：`data_loader.py` 中 MSL/SMAP/PSM 存在 `val = test` 泄漏，且原始评估重度依赖 Point-Adjustment；
     - **TranAD**：`src/models.py` 顶层强依赖 DGL 与 `GATConv`，`preprocess.py` 中 SWaT 分支仅为单列短切片，WADI 对 train/test 各自独立归一化（分布泄漏）；
     - **GDN**：`run.sh` 默认 `report='best'`（用测试标签搜最优阈值），且 `evaluate.py` 中 `get_err_scores` 使用测试残差自身计算 median/IQR；
     - **DeepLog (LogDeep)**：README 写的 `test` 参数在源码 CLI 中不存在，实际必须传 `predict`；
     - **LogBERT**：`requirements.txt` 存在 `scikt-learn` 拼写错误，且 `init.sh` 不负责下载 HDFS 日志；
     - **WUSTL-IIoT-2021**：必须剔除官方指明的 6 个捷径泄漏列（`StartTime`、`LastTime`、`SrcAddr`、`DstAddr`、`sIpId`、`dIpId`）；
     - **ModSec-Learn**：`scripts/run_training.py` 中 `LinearSVC` 的 L1 正则与新版本 sklearn 默认 `dual` 参数存在冲突。
3. **本地最小基线与策略原型可直接复用**：
   - [run_atrdf_baseline.py](file:///E:/API动态监测模型/research/run_atrdf_baseline.py)（基于 ATRDF Dataset1 4,282 条原始请求，按标签无关规则去重后保留 3,176 组，train/val/test=1,906/634/636，剔除响应字段构建严格 Request-Only Random Forest）：在测试集上取得二分类 F1 = `0.9919`、AP = `0.9955`、7 类 Macro-F1 = `0.9809`（验证集定阈值 `0.70`），说明**纯字符/载荷层面攻击已基本可被浅层请求基线解决，但这仅基于约 28 分钟合成数据，无法覆盖 BOLA、身份漂移与长周期外泄**。
   - [run_iforest_baseline.py](file:///E:/E:/API动态监测模型/research/run_iforest_baseline.py)（基于 GDN 内置 MSL 小样本，train 1,565 点按 8:2 切分 1,252 拟合 / 313 校准，test 2,049 点，保留 24 个非恒定变量）：在 99% 分位数阈值（`0.5825`）下仅得 F1 = `0.1587`、Recall = `0.0894`、ROC-AUC = `0.6087`（AP `0.8003` 受测试集阳性占比 `78.09%` 虚高影响），直观证明了**静态单点 Isolation Forest 无法捕获多变量时序依赖**。
   - [industrial_api.rego](file:///E:/API动态监测模型/research/policy/industrial_api.rego)：给出了 OPA Rego v1 策略骨架，示范了 `mtls_valid`、`subject.id == resource.owner_id`、`maintenance_window`、`process_interlock_ok` 与风险新鲜度 `risk.age_seconds <= 30` 的组合逻辑。

### 0.2 核心问题、不合适之处与重大盲区（为什么不能直接照搬原清单）

原 [工业零信任API动态安全监测_调研报告.md](file:///E:/API动态监测模型/工业零信任API动态安全监测_调研报告.md) 在从“通用异常检测”转向“零信任工业数据 API 动态风险监测”时存在 **6 大结构性缺陷**：

| 序号 | 审计发现的问题 | 具体体现（对照原报告） | 对科研与落地的实质危害 |
|---|---|---|---|
| 1 | **模型结构严重失衡：时序扎堆，API 与零信任核心失位** | 原 14 个核心模型中有 **7 个是通用多变量时序检测器**（Anomaly Transformer、TranAD、OmniAnomaly、TimesNet、GDN、MTAD-GAT 变体、USAD）+ 1 个通用表格/时序工具（DIF）；其中 `OmniAnomaly` 依赖已停止维护的 Python 3.6/TF 1.x，`MTAD-GAT` 为非官方第三方改版，`Anomaly Transformer` 在 **NeurIPS 2024 TSB-AD** 基准去除 Point-Adjustment 后在突发噪声下精确率骤降 | 工业数据 API 的核心风险是**身份可信度变化、BOLA/BFLA 越权、敏感数据枚举外泄、业务流跳步**，而非单纯传感器曲线波动；照搬原清单会导致“拿 7 个传感器异常模型去顶替 API 安全监测”的严重跑偏 |
| 2 | **零信任“持续信任评估与自适应决策”模型完全空缺** | 仅在工程系统 S18 列了静态规则引擎 OPA（[industrial_api.rego](file:///E:/API动态监测模型/research/policy/industrial_api.rego) 把阈值写死为 `risk.score < 0.7`），没有任何动态贝叶斯更新、主观逻辑（Subjective Logic）、不确定性量化或强化学习风险自适应访问控制（RAdAC）模型 | 缺少把异构观测证据转化为“随时间衰减的动态信任分数/不确定度”并自适应调节策略的数学核心，难以体现“零信任动态性”的论文创新点 |
| 3 | **“主体—API—数据对象”动态/异构图风险模型严重不足** | 原清单仅列了无属性流草图 `MIDAS-F`（只看突发边计数，对低频跨线横向移动无能为力），而把 `GDN` 的“变量关联图”混入时序；完全缺失零信任认证图与横向移动经典模型（**Euler、PIKACHU、AnoEdge、SLADE、TADDY**） | 无法刻画“工作负载/运维人员 -> API 端点 -> 产线/配方/点位数据对象”随时间演化的关系扩张与权限越界 |
| 4 | **工业数据防外泄（UEBA）与安全概念漂移模型缺位** | 仅列通用在线基线 River HST+ADWIN（ADWIN 只发漂移信号，不能做开集异常判别与模型局部自愈），缺失安全顶会级概念漂移与拒绝机制模型（**OWAD、CADE、Transcendent**）以及活动级内部威胁模型（**LAN**） | 工业产线换班、配方切换、滚动发版必然带来正常分布漂移；缺乏安全概念漂移适应与低慢外泄检测，模型上线即因误报泛滥而被运维关闭 |
| 5 | **5 大刚需类别数据集集体漏采** | 原 29 条数据源漏掉了：**少样本/未知 API 风险数据集（FUR-API）**、**零信任认证与横向移动图数据集（LANL / DARPA OpTC）**、**UEBA 内部数据外泄基准（CMU CERT r4.2/r5.2/r6.2）**、**三模态同步微服务基准（GAIA）**以及 **OPC UA 专项入侵检测数据集（Digi2 FEUP / Zenodo 多协议 ICS）** | 导致“无合适数据集验证零信任核心假设（合法账号被盗、低慢配方外泄、跨层认证链异常）” |
| 6 | **“工业数据 API”视角过于偏向水处理物理控制** | 过度聚焦 SWaT/WADI 水厂传感器波动，忽略了工业互联网平台、数据中台、MES/Historian/时序库（TDengine/InfluxDB）查询接口、工业数据空间（IDS）流通场景下的**数据分级访问、过量导出（EX01）与上游数据污染（R16）** | 脱离“工业**数据** API”的核心语义，无法支撑数据安全治理、隐私保护与多租户数据接口动态审计 |

---

## 第 1 章 领域背景、国内外标准体系与核心挑战

### 1.1 场景边界：什么是“零信任场景下的工业数据 API”

在智能制造、工业互联网平台与能源/流程工业数字化体系中，“工业数据 API”并非单一的 Web REST 接口，而是横跨 **IT 业务数据域—工业数据中台域—OT 现场控制域**的三层交互接口体系：

| 架构层级 | 典型接口与协议形态 | 核心流转数据资产 | 必须保留的零信任动态语义 |
|---|---|---|---|
| **业务与工业数据中台层** | HTTP/REST、gRPC、GraphQL；MES 工单/配方 API、Historian 历史数据查询 API、工业数据空间（IDS）共享接口、设备管理平台 | 工艺配方（BOM/参数表）、质量检测结果、设备运行台账、生产排程、批量导出数据流 | 已验证主体/工作负载身份（SPIFFE/OIDC）、租户与产线归属、数据敏感级别、导出配额/目的约束、审批工单有效期 |
| **工业数据服务与消息总线层** | OPC UA（Read/Write/Call/Subscriptions/PubSub）、MQTT v5.0（Broker Topic Pub/Sub）、工业数采边缘网关接口 | 实时测点遥测（Tag/NodeId）、设备状态机、报警事件、控制指令下发通道 | 应用证书与会话绑定、节点/Topic 细粒度 ACL、消息时间戳与质量位（StatusCode）、业务命令 TTL 与幂等键 |
| **现场控制与装备层** | Modbus/TCP、Profinet、IEC 60870-5-104、PLC 厂商工程接口 | 物理寄存器/线圈、安全互锁（Interlock）信号、启停与设定点（Setpoint） | 北向 API 对象到南向物理点位/工程单位的**映射版本**、运行模式（调试/检修/隔离/带载生产）、物理执行回执 |

### 1.2 国内外权威标准与威胁框架依据

构建可发表、可落地的工业零信任 API 风险监测模型，须同时对齐国际标准、国内国家标准及权威攻防知识库：

1. **零信任架构与持续评估标准**：
   - **NIST SP 800-207 (*Zero Trust Architecture*)** 与 **NIST SP 800-207A**：确立“永不信任、始终验证”与控制面/数据面分离（Policy Engine PE / Policy Administrator PA / Policy Enforcement Point PEP），强调对每一次资源请求依据主体身份、资产姿态和行为上下文进行**动态策略再评估**，而非静态一次性认证；207A 明确要求以密码学可验证的应用/服务身份取代源 IP 信任。
   - **NIST SP 1800-35 (*Implementing a Zero Trust Architecture*)**：NCCoE 实践指南，给出多策略决策点协同、微隔离、增强身份治理与动态风险评分引擎落地的参考工程蓝图。
   - **GB/T 43696-2024《网络安全技术 零信任参考体系架构》**（2024 年 11 月实施）：我国零信任领域的国家标准，规定了**策略引擎（PE）、策略管理器（PM）、策略执行点（PEP）及信任评估组件**的协同闭环，要求结合身份、设备环境、行为风险实现动态细粒度访问控制与数据分级保护。
2. **工业控制系统（OT）零信任与安全标准**：
   - **NIST SP 800-82r3 (*Guide to Operational Technology Security*)**：明确 OT 环境高可用、低时延与物理安全优先原则，严禁将 IT 侧粗暴断连直接套用至关键生产控制链路。
   - **2026-04-29 CISA 等多机构联合指南 (*Zero Trust in Operational Technology*)**：直接面向 OT 场景，强调在工业控制与数据接口中引入**工况上下文感知（Operational Context）**、持续验证及可降级安全兜底策略。
3. **API 风险与工业攻防矩阵**：
   - **OWASP API Security Top 10 (2023)**：核心锚定 **API1（对象级授权失效 BOLA）**、**API2（认证失效）**、**API3（对象属性级授权失效 BOPLA）**、**API4（无限制资源消耗）**、**API5（功能级授权失效 BFLA）**、**API6（敏感业务流无限制访问）**、**API9（资产库存管理不当/影子 API）**、**API10（不安全消费上游 API）**。
   - **MITRE ATT&CK for ICS**：覆盖 **T0859（Valid Accounts 合法账号滥用）**、**T0858（Change Operating Mode 变更运行模式）**、**T0836（Modify Parameter 参数篡改）**、**T1692/001（Command Message）**、**T1692/002（Reporting Message）**、**T1691/001（Block Command Message）**。

### 1.3 “动态风险”的工作定义与六大核心挑战

沿用并深化既有的工作定义：**零信任场景下工业数据 API 动态风险，是指在一次或一系列接口调用过程中，由于主体可信度、授权上下文、设备姿态、工艺工况、数据用途或执行链路随时间演化，导致合法或看似正常的调用发生未授权访问、敏感工业数据越界流出或非预期物理/业务后果的条件可能性。**

当前该领域面临 **6 大尚未被现有单一模型解决的核心挑战**：

1. **合法凭证下的“语义隐身攻击”（BOLA / BFLA / 低慢数据外泄）**：攻击者持有合法 JWT/mTLS 证书、请求不含 SQLi/XSS 等任何注入字符且单秒 QPS 极低，只是遍历 `device_id`、`recipe_id` 或跨班次慢速分页拉取工艺数据。传统 WAF、签名规则与流量突发检测完全失效。
2. **IT 权限语义与 OT 工况上下文的强耦合**：同一运维账号调用同一写参数接口，在“检修工单有效 + 设备隔离测试模式”下完全合法；当工单结束且设备切回“带载生产模式”而旧令牌尚未自然过期时，同一请求即转化为高危违规（R04/R08）。
3. **强非平稳性与安全概念漂移（Normality Shift）**：工厂换班、订单换型（配方变更）、设备新增上线、微服务滚动发布都会改变正常调用分布。离线静态训练的模型在产线切换后极易误报爆炸；而直接无门控的在线更新又易遭对抗投毒或灾难性遗忘。
4. **多模态、异步、不同量纲证据的联合建模与校准**：HTTP/gRPC 文本、OpenTelemetry 调用链图、主体—资源认证边流、OPC UA 状态与物理传感器时序分别处于毫秒、秒、分钟级不同步通道；各检测器输出（重构误差、孤立深度、对数似然、规则累积分）量纲完全不同，不能直接相加当概率。
5. **“持续验证阻断”与“工业生产连续性（SLA）”的刚性冲突**：工业数采与控制 API 要求极低的 P95/P99 前置延迟，且绝不允许因未经校准的模型抖动误杀正常生产通信（需支持前置快速放行/降级 + 异步深审 + 分级响应如脱敏/限流/二次确认/吊销）。
6. **真值稀缺、长尾零日与跨厂数据隐私孤岛**：工业现场涉密且攻击罕见（Few-shot / Zero-day），跨企业/跨车间原始业务请求禁止集中出域；同时公开数据集严重缺乏“BOLA 权限矩阵 + 工艺反馈”同步真值。

---

## 第 2 章 数据集全景图谱与缺失真值补齐方案

> **状态标记约定**：`[沿用]` 表示已在原文件夹收录并核实可用边界；`[补齐]` 表示原文件夹漏掉、本调研补全的核心刚需数据集。**严格禁止将不同数据集（如 ATRDF 请求 + SWaT 传感器）强行拼接冒充“真实同步跨层攻击实验”。**

### 2.1 七层数据集全景对照表

| 层次 | 数据集名称与入口 | 状态 | 模态、体量与原生标签 | 适用模型 / 核心实验任务 | 获取条件与关键避坑指南 |
|---|---|---|---|---|---|
| **L1. API 请求与业务语义** | **FUR-API** ([GitHub: yijunL/FUR-API](https://github.com/yijunL/FUR-API)) | `[补齐]` | HTTP/HTTPS 请求+响应 17+ 字段（含 `user_identity`、`request_body`、`response_body`、`response_time`、`status` 等）；训练 ~20,000 正常 + ~60 少样本异常（4 类）；测试 ~1,000 正常 + ~150 异常（7 类，含**未知类别**）；覆盖注入、路径遍历、敏感数据泄露、越权访问、非法参数值 | `M01 FUR-API (AE/VAE/GANomaly)`、`M03 API Transformer`；少样本与未知 API 风险检测 | 开源即用；切分时须保留其“训练仅见部分异常类、测试包含未见未知风险类”的开集设置 |
| L1 | **ATRDF** ([GitHub: ArielCyber](https://github.com/ArielCyber/Cisco_Ariel_Uni_API_security_challenge)) | `[沿用]` | 4 套 API 请求/响应 JSON；Dataset1 本地已存 4,282 条（去重 3,176 组），7 类标签（Benign/SQLi/RCE/DirTraversal/Log4j/LogForging/CookieInj） | 请求基线 RF、`M03 API Transformer` | 官方 validation 无标签、许可未明；约 28 分钟合成流；**仅作请求内容层基线，勿把响应字段作前置特征** |
| L1 | **ModSec-Learn Dataset** ([GitHub](https://github.com/pralab/modsec-learn-dataset)) / **CSIC 2010** / **ECML-PKDD 2007** | `[沿用]` | 良性与 SQLi/Web 攻击 HTTP 载荷字符串 | `M02 ModSec-Learn`、`M03` | 仅限请求载荷规则/文本分类；无会话身份、无 BOLA 与工业上下文 |
| **L2. 零信任认证图与横向移动** | **LANL Multi-Source Cyber-Security Events** ([LANL CSR Data](https://csr.lanl.gov/data/)) | `[补齐]` | 58 天真实企业级多源事件（认证 `auth.txt`、进程、NetFlow、DNS），约 16 亿事件规模级，含已知红队横向移动（Red Team）攻击标签 | `M08 Euler`、`M09 PIKACHU`、`M11 SLADE/TADDY`、`M17`；零信任实体交互图与合法凭据横向移动（R01/R12） | 需按官网条款注册/下载；极度不平衡且跨长周期，非常适合验证**非平稳分布与低频隐蔽连接** |
| L2 | **DARPA OpTC** ([GitHub: FiveDirections/OpTC-data](https://github.com/FiveDirections/OpTC-data)) | `[补齐]` | 企业规模主机与网络 JSON 行为遥测（Kafka 流格式），含真实多阶段 APT 横向移动与数据渗出 | `M08 Euler`、`M09 PIKACHU`、`M11` 及溯源图扩展（MAGIC/KAIROS） | 原生发布存在实体 ID 映射瑕疵，建议参考 KAIROS / INRIA 社区提供的清洗映射与重标脚本 |
| L2 | **MIDAS DARPA Edge Stream** ([GitHub: Stream-AD/MIDAS](https://github.com/Stream-AD/MIDAS/tree/master/data/DARPA)) | `[沿用]` | `(src, dst, timestamp)` 三元组边流约 450 万条 + 逐边标签 | `M10 AnoEdge/AnoGraph` 快速吞吐烟测 | 年代较早的网络流边数据，只验证流式突发图检测，不能证明现代工业 API 越权识别 |
| **L3. UEBA 与数据外泄** | **CMU CERT Insider Threat (r4.2 / r5.2 / r6.2)** ([CMU KiltHub DOI](https://doi.org/10.1184/R1/12841247.v1)；特征提取库：[lcd-dal](https://github.com/lcd-dal/feature-extraction-for-CERT-insider-threat-test-datasets)) | `[补齐]` | 覆盖多类审计行为（`logon`、`device`、`http`、`file`、`email` 及 LDAP 组织岗位属性），含合法账号盗用、权限滥用与敏感数据渐进式外泄场景 | `M12 LAN`、`M13 OWAD`、`M14 CADE`；合法凭据滥用（R01）与低慢敏感数据导出（R13） | 需按主体/时间窗切分；`lcd-dal` 提供现成按天/会话/子会话聚合脚本，可迁移映射到“API 读导出会话” |
| **L4. 微服务调用链与审计日志** | **GAIA (Generic AIOps Atlas)** ([GitHub: CloudWise-OpenSource](https://github.com/CloudWise-OpenSource/GAIA-DataSet)) | `[补齐]` | 真实微服务模拟场景（MicroSS）采集的 **Logs + Metrics + Traces 三模态严格同步数据**，含控制注入的多类故障与异常标签 | `M06 TraceVAE/GTrace`、`M07 Eadro`、`M04 NeuralLog`；跨服务调用链传播（R16/R20） | 为 AIOps 故障标签而非权限标签，适合验证“多模态融合框架”向工业 API 微服务的迁移能力 |
| L4 | **TrainTicket / SockShop Traces** (`TraceAnomaly/train_ticket`、[OpenNetAI/Sock-Shop-Dataset](https://github.com/OpenNetAI/Sock-Shop-Dataset)、`GTrace` 基准) | `[扩展]` | 30+ 微服务多语言 REST 调用拓扑、Trace 时延向量与指标/日志 | `M06 TraceVAE/GTrace`、`M07` | 需注意部分仓库仅提供预处理向量，若做工业网关适配需自建 OTel Trace 向量化管线 |
| L4 | **Loghub (HDFS_v1 / BGL / Thunderbird)** ([GitHub: logpai/loghub](https://github.com/logpai/loghub) / Zenodo) | `[沿用]` | 千万至两亿行级系统审计日志与块/告警异常标签 | `M04 NeuralLog`、`M05 DeepLog/LogBERT`、`M07 PLELog` | 原生属于系统故障日志而非 API 攻击真值；须配合语义模板抽取测试流程跳步 |
| **L5. 工业协议与边缘流量** | **OPC UA Intrusion Detection Dataset** ([Digi2 FEUP](https://digi2-feup.github.io/OPCUADataset/) / IEEE DataPort) & **Zenodo 多协议 ICS (含 OPC UA)** | `[补齐]` | 信息物理生产系统（CPPS）下的真实 **OPC UA** 流量（PCAP + 提取流特征 CSV），以及包含 OPC UA/Modbus/Profinet 的 SDN OT 多协议包 | `M13 OWAD`、`M14 CADE/Transcendent`、IForest/KitNET 协议迁移；OPC UA 扫描、洪泛与异常读写 | 2023–2024 年有专门论文指出其**稀缺性/类别不平衡评测问题**，应避免随机过采样导致的时间泄漏 |
| L5 | **ICS-Flow / ICSSIM** ([GitHub: AlirezaDehlaghi/ICSFlow](https://github.com/AlirezaDehlaghi/ICSFlow)) | `[补齐]` | ICSSIM 工业仿真产生的 PCAP 与自动化攻击日志对齐的流特征 CSV | `M10 AnoEdge`、`M13 OWAD`、在线流式实验 | 支持自定义生成与真值对齐，避开了固定静态数据集的时间冻结缺陷 |
| L5 | **CIC Modbus 2023 / Edge-IIoTset / X-IIoTID / WUSTL-IIoT-2021 / TON_IoT / MQTTset / Kitsune** | `[沿用]` | 工业协议包（Modbus/MQTT/IIoT）及多维流量特征 | 在线漂移、网络基线、边缘设备行为（R11/R12） | **关键坑点**：`X-IIoTID` 原 CloudStor 停服须走 Kaggle/DataPort；`WUSTL-IIoT-2021` 必删 6 个泄漏列；`CIC Modbus 2023` 须统一 PCAP ADT 与日志 UTC 毫秒时区 |
| **L6. 工业过程与权威时序基准** | **HAI / HAIEnd** ([GitHub: icsdataset/hai](https://github.com/icsdataset/hai))、`SWaT / WADI`、`BATADAL` | `[沿用]` | 硬件在环（HIL）锅炉/涡轮/水处理物理传感与执行器多变量时序及攻击标签 | `M15 GDN`、`M16 TranAD/TimesNet/USAD`；过程一致性（R08/R09/R10） | **HAI 最易获取且建议优先**（勿混用 20.07/21.03/22.04/23.05 版本）；SWaT/WADI 须机构实名申请且**禁再分发** |
| L6 | **TSB-AD-U / M** ([TheDatumOrg/TSB-AD](https://thedatumorg.github.io/TSB-AD/)，NeurIPS 2024) | `[沿用]` | 横跨 40 个来源清洗整理的 1,070 条严谨单变量与多变量时序及 VUS-PR 统一基准 | `M15`、`M16` 公平对照评测 | 揭示了去除 Point-Adjustment 后深层时序模型与传统方法的真实差距，建议作为时序层刚性对照基准 |

### 2.2 缺失真值补齐方案：受控零信任工业数据 API 仿真靶场

公开数据集存在一个共同的先天缺口：**没有一套公开现成数据集同时包含“可信工作负载身份 + 动态权限/工单矩阵 + API 对象级操作（BOLA）+ OPC UA/MQTT 南向点位物理反馈”的端到端标注真值。** 补齐这一缺口必须依托受控实验床生成可重放、真值明确的场景数据：

1. **北向 API 越权与业务漏洞靶场组件**：
   - **BOLA 专项实验室**：[abhinandanpandey-in/BOLA-API-Exploit-Lab](https://github.com/abhinandanpandey-in/BOLA-API-Exploit-Lab)（基于 Flask API 网关与 BOLA 利用引擎）、[SEc-123/BolaSecurityTestGate](https://github.com/SEc-123/BolaSecurityTestGate)（支持 HTTP 重放与对象授权变量建模），结合原目录已调研的 [OWASP crAPI](https://github.com/OWASP/crAPI)、[VAmPI](https://github.com/erev0s/VAmPI) 与 [OWASP Juice Shop](https://github.com/juice-shop/juice-shop)。
   - **工业语义映射**：将靶场中的“用户/车辆/订单”映射为“车间运维员/SCADA 服务账号 -> 产线/配方/工单/测点设备”。
2. **零信任身份与工业协议底座组件**：
   - 身份层：**SPIFFE/SPIRE**（签发工作负载短期 SVID mTLS 证书）+ **Keycloak**（人员 OIDC 令牌与角色/工单属性声明）；
   - 网关与策略层：**Envoy / Apache APISIX**（PEP）+ **Open Policy Agent (OPA)**（PDP）+ **OpenTelemetry**（统一采集 Request/Trace/Span）；
   - 南向工业协议层：[php-opcua/uanetstandard-test-suite](https://github.com/php-opcua/uanetstandard-test-suite) / [ifak-prototypes/opcua_examples](https://github.com/ifak-prototypes/opcua_examples)（Docker 化 OPC UA 服务端）+ MQTT Broker + 简化物理过程状态机（或与 **ICSSIM** 联动）。
3. **统一最小观测与真值标注 Schema（必采字段）**：
   - `identity_ctx`：经服务端验证的 `subject_id`、`tenant_id`、`workload_spiffe_id`、`device_posture_score`、`session_fingerprint`（不可逆哈希）；
   - `resource_ctx`：`route_template`、`http_method/rpc_op`、`object_id`、`object_owner`、`data_sensitivity_level`（密级）、`southbound_tag_mapping_ver`；
   - `temporal_auth_ctx`：`event_time`、`decision_time`、`policy_version`、`work_order_id`、`work_order_valid_window`、`command_ttl`、`idempotency_key`；
   - `process_outcome_ctx`：`plant_mode`（维护/隔离/生产）、`interlock_ok`、`response_bytes`、`exec_ack_status`（accepted/delivered/executed）；
   - **真值（Ground Truth）三元独立标签**：由注入脚本与独立权限矩阵生成，严禁以检测器自身告警或 HTTP 200/403 充当标签——分别记录 `is_policy_violation`（明确越权）、`is_malicious_intent`（攻击脚本标注）与 `is_operational_hazard`（违反物理安全边界），并将“正常换班、合法延期检修、主备切换、突发合法报表导出”作为必测负样本（正常对照）。

---

## 第 3 章 18 个精选可复现核心模型全景解析（6 大技术支柱）

为彻底修正原清单“时序扎堆、零信任空心”的弊端，本节按照**“先看 API 内容与少样本未知风险 -> 再看日志与微服务调用链 -> 再看主体与资源动态图 -> 再看 UEBA 外泄与概念漂移 -> 精简工业过程关联 -> 最终落到零信任持续信任量化与自适应决策”**的六大技术支柱，严选 **18 个具备明确论文出处、开源仓库及可复现入口的核心模型**（同时保留通用基线与工程系统作为独立对照，不混入模型计数）。

### 3.1 18 个核心模型全景总览矩阵

| 编号 | 技术支柱 | 核心模型名称 | 代表论文 / 会议年份 | 核心开源仓库（已核验） | 相对原清单状态 | 主攻风险（对照 R01–R20） | 计算与时延画像 | 复现成熟度 |
|---|---|---|---|---|---|---|---|---|
| **M01** | P1 请求语义与未知风险 | **FUR-API (AE / VAE / GANomaly 体系)** | *FUR-API*, Yijun Liu et al. | [yijunL/FUR-API](https://github.com/yijunL/FUR-API) | `[全新补齐]` | R13, R14, R02（已知/未知载荷与越权特征） | CPU/单GPU；推理 < 5 ms | 高（PyTorch 数据+基线齐备） |
| **M02** | P1 请求语义与未知风险 | **ModSec-Learn (CRS 规则学习)** | *ModSec-Learn*, arXiv:2406.13547 / LNCS | [pralab/modsec-learn](https://github.com/pralab/modsec-learn) | `[沿用·降定位]` | R14（参数级 SQLi 规则可解释组合） | 纯 CPU；亚毫秒级 | 中（需固定 ModSec3+CRS4 与 `dual` 补丁） |
| **M03** | P1 请求语义与未知风险 | **Multi-View HTTP/API Transformer (SecBERT/RoBERTa/WADBERT/X-WAD)** | WADBERT / X-WAD (2024–2026) | [ml-web-attacks-detection](https://github.com/kavmax/ml-web-attacks-detection) / [adaptive-_firewall](https://github.com/Jayjoshi08092003/adaptive-_firewall) | `[全新补齐]` | R14, R15, R03（多字段 HTTP/JSON 语义异常与归因） | GPU 训练；蒸馏/小模型可边缘推理 5–20 ms | 中高（需业务数据微调分词与截断） |
| **M04** | P2 日志序列与调用链 | **NeuralLog** | *ASE 2021* | [LogIntelligence/NeuralLog](https://github.com/LogIntelligence/NeuralLog) | `[全新补齐·升级]` | R05, R06, R17（接口变更无解析器日志序列异常） | GPU 训练；无 Drain 解析器脆弱性 | 高（含 `LogADEmpirical` 基准） |
| **M05** | P2 日志序列与调用链 | **DeepLog / LogBERT** | *CCS 2017* / *IJCNN 2021* | [d0ng1ee/logdeep](https://github.com/d0ng1ee/logdeep) / [HelenGuohx/logbert](https://github.com/HelenGuohx/logbert) | `[沿用·合并对照]` | R05, R06（API 流程跳步与调用次序） | GPU/CPU 皆可；推理毫秒级 | 中（须修 `predict` CLI 与依赖拼写） |
| **M06** | P2 日志序列与调用链 | **TraceVAE / GTrace** | *WWW 2023* / *ESEC-FSE 2023* | [NetManAIOps/TraceVAE](https://github.com/NetManAIOps/TraceVAE) / [GTrace](https://github.com/NetManAIOps/GTrace) | `[全新补齐·替代TraceAnomaly]` | R16, R20, R11（跨服务调用拓扑与时延异常） | GPU；GTrace 组级批处理吞吐极高 | 高（现代 PyTorch，替代 TF1.5 老代码） |
| **M07** | P2 日志序列与调用链 | **Eadro / PLELog** | *ICSE 2023* / *ICSE 2021* | [BEbillionaireUSD/Eadro](https://github.com/BEbillionaireUSD/Eadro) / [LeonYang95/PLELog](https://github.com/LeonYang95/PLELog) | `[全新补齐]` | R11, R18, R20（多模态微服务联防与半监督标噪） | GPU 训练；异步批量/准实时 | 中高（依赖完整微服务多源采集） |
| **M08** | P3 动态与时序图风险 | **Euler** | *NDSS 2022* | [iHeartGraph/Euler](https://github.com/iHeartGraph/Euler) | `[全新补齐]` | R01, R12, GV02（零信任认证图与东西向横向移动） | 分布式 CPU/GPU；支持十亿级企业认证流 | 高（LANL 官方实验脚本完整） |
| **M09** | P3 动态与时序图风险 | **PIKACHU** | *IEEE/IFIP NOMS 2022* | [rpaudel42/Pikachu](https://github.com/rpaudel42/Pikachu) | `[全新补齐]` | R01, R12（时序随机游走捕获隐蔽访问路径扩张） | GPU/CPU；时间片增量游走 | 中高（需检查 TF 版本兼容） |
| **M10** | P3 动态与时序图风险 | **AnoEdge / AnoGraph** | *ACM KDD 2023* | [Stream-AD/AnoGraph](https://github.com/Stream-AD/AnoGraph) | `[升级替换 MIDAS-F]` | R11, R12（高阶草图捕获突发微簇与稠密子图异常） | 纯 C++ CPU；微秒级/常量内存流式 | 高（CMake 编译即用，比 MIDAS 保留图结构） |
| **M11** | P3 动态与时序图风险 | **SLADE / TADDY** | *ACM KDD 2024* / *IEEE TKDE 2021* | [jhsk777/SLADE](https://github.com/jhsk777/SLADE) / [yuetan031/TADDY_pytorch](https://github.com/yuetan031/TADDY_pytorch) | `[全新补齐]` | R01, R04, R12（动态交互边流长期记忆漂移与异常链接） | GPU；自监督无需异常标签 | 高（PyTorch 现代实现） |
| **M12** | P4 UEBA 与漂移自适应 | **LAN (Learning Adaptive Neighbors)** | *IEEE TIFS* | [Li1Neo/LAN](https://github.com/Li1Neo/LAN) | `[全新补齐]` | R01, R02, R13（实时活动级内部威胁与低慢数据外泄） | GPU；活动级实时评分 | 高（CERT r4.2/r5.2 完整流水线） |
| **M13** | P4 UEBA 与漂移自适应 | **OWAD (Open World Anomaly Detection)** | *NDSS 2022* | [dongtsi/OWAD](https://github.com/dongtsi/OWAD) | `[全新补齐]` | R04, R17, 工况换型（开放世界分布漂移感知、解释与适配） | GPU/CPU；支持增量无遗忘校准 | 高（安全顶会漂移基准核心参考） |
| **M14** | P4 UEBA 与漂移自适应 | **CADE / Transcendent** | *USENIX Security 2021* / *ACSAC 2021* | [whyisyoung/CADE](https://github.com/whyisyoung/CADE) / [s2labres/transcendent-release](https://github.com/s2labres/transcendent-release) | `[全新补齐]` | R04, R18（对比表示漂移解释 + 保形预测低自信拒识） | CPU/GPU；保形计算轻量可嵌入网关 | 高（直接补全“未知置信度拒识”空白） |
| **M15** | P5 工业多源过程关联 | **GDN (Graph Deviation Network)** | *AAAI 2021* | [d-ailin/GDN](https://github.com/d-ailin/GDN) | `[沿用·修泄漏]` | R08, R09, R10（工业传感/控制变量关联图偏离） | GPU/CPU；滑动窗口近实时 | 中（须剥离测试残差 IQR 缩放与 `best` 阈值） |
| **M16** | P5 工业多源过程关联 | **TranAD / TimesNet / USAD (+ TSB-AD)** | *VLDB 2022 / ICLR 2023 / KDD 2020 / NeurIPS 2024* | [TranAD](https://github.com/imperial-qore/TranAD) / [TSLib](https://github.com/thuml/Time-Series-Library) / [usad](https://github.com/manigalati/usad) / [TSB-AD](https://github.com/TheDatumOrg/TSB-AD) | `[精简整合保留]` | R08, R09, R10, R11（轻量对抗时序与周期轮询节律对照） | TranAD/USAD 轻量；TimesNet 建议 GPU | 高（已合并淘汰 OmniAnomaly/MTAD-GAT 冗余项） |
| **M17** | P6 零信任持续信任评估 | **Subjective Logic + Time-Decay Bayesian/Dirichlet Trust Engine** | *Jøsang SL* + *IEEE TIFS/IoT-J (2023–2025)* | [ctoth/doxa](https://github.com/ctoth/doxa) / [DBF_uncertainty](https://github.com/bezirganyan/DBF_uncertainty) / [data-trust-confidence](https://github.com/Essenam97/data-trust-confidence) | `[全新补齐]` | R01–R04, R18（多源异构证据融合、时间衰减与不确定性量化） | 纯 CPU；微秒至毫秒级在线递推 | 高（数学闭式明确，无黑盒训练包袱） |
| **M18** | P6 零信任自适应决策 | **Uncertainty-Aware RL / Contextual Bandit + OPA** | *ZT-AIR / AdaTrust / UA-PPO (2023–2026)* | [open-policy-agent/opa](https://github.com/open-policy-agent/opa) / [ztbf-ai-firewall](https://github.com/HirulaAbesignha/ztbf-ai-firewall) / [zta-federated-learning](https://github.com/ssam18/zta-federated-learning) | `[全新补齐+升级OPA]` | 全风险动态执行（Q1–Q6 闭环分级响应与硬互锁保护） | 快环 OPA 亚毫秒；慢环 RL 离线/异步策略优化 | 中（策略引擎极熟，工业仿真 reward 须自建） |

---

### 3.2 分支柱模型深度解析（含复现路线与避坑点）

#### 支柱一：API 请求内容、Schema 语义与未知载荷监测

> **支柱定位**：拦截请求体/URI/Header 中的载荷注入、畸形参数、字段滥用与少样本未知 API 异常，充当零信任架构中的**前端请求内容证据源**。

- **M01｜FUR-API（AE / VAE / GANomaly 少样本未知风险检测体系）** `[全新补齐]`
  - **出处与仓库**：Yijun Liu 等人论文 *FUR-API: Dataset and Baselines Toward Realistic API Anomaly Detection*，开源仓库 [yijunL/FUR-API](https://github.com/yijunL/FUR-API)。
  - **核心原理与机制**：针对真实场景中“攻击样本极少且上线后不断出现未知风险类别”的痛点，仅使用大量正常 API 事务（~20,000 条）与极少已知异常或无监督设定，通过 **AutoEncoder (AE) 重构误差**、**Variational AutoEncoder (VAE) 潜空间 ELBO 概率偏差**与 **GANomaly 编码—生成—重编码双潜向量距离**识别分布外（OOD）请求。
  - **工业数据 API 映射**：直接读取请求方法、URI 路径、请求头/体长度及结构嵌入、`user_identity` 与网关基础特征（**注意**：在线前置监测时须剔除其自带的 `response_body`、`response_time`、`status` 字段，将响应侧留给异步事后模型）。
  - **复现与避坑**：按仓库标准将数据分为“正常训练 + 测试（含未见异常类别）”，用正常校准集确定重构损失分位数阈值；重点核查字符/JSON 编码特征化是否产生词表跨期泄漏。

- **M02｜ModSec-Learn（CRS 规则触发特征 + 稀疏线性/树学习）** `[沿用 · 精准降位]`
  - **出处与仓库**：[pralab/modsec-learn](https://github.com/pralab/modsec-learn)（arXiv:2406.13547v2 / DOI `10.1007/978-3-031-76459-2_3`）；详尽源码审计已在本地 [01_ModSec-Learn_方案详解与适配判断.md](file:///E:/API动态监测模型/research/reviews/01_ModSec-Learn_方案详解与适配判断.md) 完成。
  - **核心原理**：不丢弃工业界成熟的 OWASP CRS 专家规则，而是将单条参数触发的 52+ 维 CRS 942 SQLi 规则二值（0/1）向量输入 **L1-SVM / L1-Logistic Regression / Random Forest**，自动降权业务高频误报规则、强化有效组合权重，在 F1/TPR 上相对静态 CRS PL4 提升显著（作者报告 FPR=1% 时从 68.55% 升至 99.45%）。
  - **局限与边界**：**仅能作为 HTTP 参数级 SQLi 专项子模块或可解释对照组**；全零触发向量（未命中任何预设规则的逻辑越权/未知语义攻击）对下游分类器完全不可分。复现需固定 ModSecurity 3.0.10、CRS 4.0.0 与 `pymodsecurity` 3.0.10 分支，并修补 `LinearSVC` L1/dual 参数冲突。

- **M03｜Multi-View HTTP/API Transformer（WADBERT / X-WAD / 多视图交叉注意力防火墙）** `[全新补齐]`
  - **出处与仓库**：近年 HTTP/API 语义检测代表作包括 **WADBERT**（2026，URLBERT + SecBERT 双通道混合粒度嵌入）、**X-WAD**（2026，轻量解码器 Transformer 基于 token 级惊奇度/surprisal 生成局部可解释热力图）、RoBERTa 数据增强 REST 检测（2024），以及可复现开源工程 [kavmax/ml-web-attacks-detection](https://github.com/kavmax/ml-web-attacks-detection) 与 [Jayjoshi08092003/adaptive-_firewall](https://github.com/Jayjoshi08092003/adaptive-_firewall)。
  - **核心原理**：摆脱脆弱的正则黑名单，将 HTTP 请求按字段拆解为 **多视图（Method、Path 模板、Query、Headers、JSON Body）**，利用 SecBERT/URLBERT 或交叉注意力编码字段间上下文依赖，捕捉隐藏在嵌套 JSON 或工业配方参数中的混淆指令、跨字段逻辑矛盾及 SSRF（R15）外部回调模式。
  - **复现与避坑**：工业网关接口常见超长测点数组，直接使用标准 BERT（512 token 限制）容易截断尾部载荷；建议复现时采用多视图字段分桶截断（先剥离高频数字数组，保留 Schema 键名与字符串字段），并在验证集测量边缘 CPU/ONNX 量化后的 P99 推理延迟。

---

#### 支柱二：API 调用序列、审计日志与微服务调用链监测

> **支柱定位**：捕捉单次请求合法、但跨请求时序/流程跳步（R05）、过期命令重放（R06）、版本覆盖漂移（R17）及跨微服务异常传播（R16/R20）。

- **M04｜NeuralLog（无日志解析器的语义 Transformer 异常检测）** `[全新补齐 · 升级]`
  - **出处与仓库**：ASE 2021 论文，官方实现 [LogIntelligence/NeuralLog](https://github.com/LogIntelligence/NeuralLog)，并已纳入统一基准库 [LogIntelligence/LogADEmpirical](https://github.com/LogIntelligence/LogADEmpirical)。
  - **核心原理**：传统 DeepLog/LogBERT 高度依赖 Drain 等前置日志解析器提取固定模板 ID——一旦工业 API 升级新增路由或修改参数日志格式（R17 暴露变更），旧模板库立即失效产生 OOV 误报风暴。NeuralLog **彻底跳过日志解析器**，直接用预训练 BERT 将原始 API 审计日志/请求摘要映射为语义向量序列，再交由 Transformer 编码器建模序列上下文异常。
  - **工业价值**：天然免疫微服务发版、字段微调造成的日志格式漂移，非常适合敏捷迭代的工业互联网数据中台。复现时直接通过 `LogADEmpirical` 运行，避免自行拼接旧脚本。

- **M05｜DeepLog / LogBERT（正常事件序列预测与掩码建模双基线）** `[沿用 · 合并对照]`
  - **出处与仓库**：CCS 2017 DeepLog（[d0ng1ee/logdeep](https://github.com/d0ng1ee/logdeep) 第三方实现）与 IJCNN 2021 LogBERT（[HelenGuohx/logbert](https://github.com/HelenGuohx/logbert) 原作者仓库）。
  - **核心原理**：DeepLog 采用 LSTM 预测下一个 API 动作 Top-$k$ 分布（偏离 Top-$k$ 即判流程跳步）；LogBERT 引入 Masked Log Key Prediction + 正常超球体体积最小化（Deep SVDD 思想），利用双向注意力捕获前后调用依赖。
  - **复现提醒**：必须执行原目录审计指明的修正：`logdeep` CLI 用 `python deeplog.py predict`（不用 README 误写的 `test`）；`logbert` 修正 `scikt-learn` 拼写并人工下载 Zenodo HDFS_v1；迁移工业 API 时应以 `(tenant_id, subject_id, session_id)` 为键切分日志序列，并将默认 28 类模板词表重适配为 `(method, route_template, operation_type)`。

- **M06｜TraceVAE / GTrace（图变分自编码器 / 分组高速调用链异常检测）** `[全新补齐 · 替代 TraceAnomaly]`
  - **出处与仓库**：清华 NetManAIOps 团队针对原有 `TraceAnomaly`（TF1.5 老旧代码、仅读扁平预处理向量）推出的现代升级架构——WWW 2023 **TraceVAE**（[NetManAIOps/TraceVAE](https://github.com/NetManAIOps/TraceVAE)）与 ESEC/FSE 2023 **GTrace**（[NetManAIOps/GTrace](https://github.com/NetManAIOps/GTrace)）。
  - **核心原理**：工业数据 API 往往经过“网关 -> 认证中心 -> 数据服务 -> Historian/OPC UA 代理”多层微服务转发。TraceVAE 使用**双变量图变分自编码器 + 分发层（Dispatching Layer）**，显式对调用拓扑结构与节点耗时联合建模；GTrace 进一步通过**子结构共享分组（Group-wise）+ 批处理缓存**解决高并发 Trace 逐条推理开销过大的工程瓶颈。
  - **工业映射**：通过 OpenTelemetry 采集 `trace_id`/`parent_span_id`，直接检出“绕过网关 PEP 的东西向直连调用（GV02）”、“上游数据服务异常耗时传播（R16）”及“API 受理但南向执行链路丢失（R20）”。

- **M07｜Eadro / PLELog（多模态联防定位 / 半监督概率标签估计）** `[全新补齐]`
  - **出处与仓库**：ICSE 2023 **Eadro**（[BEbillionaireUSD/Eadro](https://github.com/BEbillionaireUSD/Eadro)）与 ICSE 2021 **PLELog**（[LeonYang95/PLELog](https://github.com/LeonYang95/PLELog)）。
  - **核心原理**：
    - **Eadro** 在一个统一框架内同步融合 **Logs + Metrics + Traces**，同时建模服务内特征依赖与服务间因果拓扑，不仅检测异常，还给出根因服务排名（适配 **GAIA / TrainTicket**）；
    - **PLELog** 针对工业日志“大量未标样本 + 极少噪声已知正常/异常”的痛点，利用历史正常知识与 HDBSCAN 聚类生成**概率软标签**，再训练带注意力的 GRU 分类器，显著减少人工标注成本。

---

#### 支柱三：主体—API—数据资源 动态/时序图风险监测

> **支柱定位**：解决零信任最核心的**“关系演化”**问题——谁在什么时候突然访问了从没访问过的产线接口或数据对象？是否存在工作负载横向移动（R01/R12/GV02）？

- **M08｜Euler（可扩展 GNN+RNN 时序图链接预测：零信任认证图标杆）** `[全新补齐]`
  - **出处与仓库**：NDSS 2022 论文 *Detecting Network Lateral Movement via Scalable Temporal Link Prediction*，官方仓库 [iHeartGraph/Euler](https://github.com/iHeartGraph/Euler)。
  - **核心原理**：针对传统 GNN+RNN 强耦合导致无法处理海量企业认证图的问题，Euler 将**各时间片的图卷积空间编码（GraphSAGE/GCN）**与**跨时间片的序列演化编码（GRU/LSTM）**在架构上彻底解耦并分布式并行执行，按时间窗口预测边 `(主体/服务账号, 目标接口/主机)` 在下一窗口出现的概率；**出现极低概率的新跨界调用边即判为横向移动或凭证滥用**。
  - **工业迁移**：在 LANL 认证数据集验证通过后，可将节点替换为 `subject_id / spiffe_workload` 与 `api_route / opcua_node_group`，边权可附加调用频次或响应字节数，专门捕获低频跨产线横向嗅探（R01、R12、GV02）。

- **M09｜PIKACHU（时序随机游走动态图嵌入异常检测）** `[全新补齐]`
  - **出处与仓库**：IEEE/IFIP NOMS 2022 论文 *Temporal Walk Based Dynamic Graph Embedding for Network Anomaly Detection*，官方仓库 [rpaudel42/Pikachu](https://github.com/rpaudel42/Pikachu)。
  - **核心原理**：利用**保序时序随机游走（Temporal Random Walk）**捕获节点间严格按照发生先后顺序的多跳交互路径（区别于静态图混淆先后顺序的缺陷），并通过动态自编码/概率评分量化边在当前上下文中的新颖度，在 LANL 与 DARPA OpTC 上对长周期 APT 横向跳转灵敏度高。

- **M10｜AnoEdge / AnoGraph（高阶草图流式动态图与稠密子图检测）** `[升级替换 MIDAS-F]`
  - **出处与仓库**：ACM KDD 2023 论文 *Sketch-Based Anomaly Detection in Streaming Graphs*，同一原作者团队（Stream-AD）在 MIDAS 之后的全面升级版：[Stream-AD/AnoGraph](https://github.com/Stream-AD/AnoGraph)。
  - **核心原理**：原目录推荐的 `MIDAS-F` 仅用 1D Count-Min Sketch 统计边计数，丢失了图邻接矩阵的局部/全局结构信息。`AnoGraph` 将流式图映射到**高阶结构保持草图（Higher-Order Sketch）**，实现了 **AnoEdge-G / AnoEdge-L（边级）** 与 **AnoGraph / AnoGraph-K（稠密子图级）** 四种算法，依然保持 **C++ 常量内存与微秒级逐边更新**，却能精准检出多主体协同发起的突发扫描、批量枚举与异常子图微簇（R11/R12）。
  - **工程地位**：强烈建议用 `AnoEdge-L` 替换原报告的 `MIDAS-F` 作为**工业网关在线高频边流第一道防线**。

- **M11｜SLADE / TADDY（自监督动态交互边流记忆漂移检测 / 动态图 Transformer）** `[全新补齐]`
  - **出处与仓库**：ACM KDD 2024 **SLADE**（*Self-Supervised Learning for Dynamic Anomaly Detection in Edge Streams*，[jhsk777/SLADE](https://github.com/jhsk777/SLADE)）与 IEEE TKDE 2021 **TADDY**（[yuetan031/TADDY_pytorch](https://github.com/yuetan031/TADDY_pytorch)）。
  - **核心原理**：
    - **SLADE**：专为动态交互边流设计，利用**自监督长期记忆模块 + 局部状态漂移对比损失**，无需任何异常标签即可感知某个主体（节点）自身历史行为轨迹在连续时间流上的突然偏移（极契合“工单到期或账号被接管后行为风格突变”的 R04/R01 场景）；
    - **TADDY**：引入动态图 Transformer 编码节点时空位置与边缘结构上下文，作为高表达力深度学习对照。
  - *(注：若需扩展至工业边缘主机/网关本地系统调用与进程行为联动，可补充 USENIX Security 2024 溯源图模型 **MAGIC** [FDUDSDE/MAGIC](https://github.com/FDUDSDE/MAGIC) 与 IEEE S&P 2024 **KAIROS** [ubc-provenance/kairos] 作为主机侧辅助证据，不计入 18 个 API 核心模型数。)*

---

#### 支柱四：零信任 UEBA 数据外泄与概念漂移自适应

> **支柱定位**：直击“工业数据 API”最棘手的**合法凭证低慢窃密（R13）**与**产线/业务正常分布演变导致误报泛滥（概念漂移）**两大顽疾。

- **M12｜LAN（Learning Adaptive Neighbors：实时活动级内部威胁与数据外泄检测）** `[全新补齐]`
  - **出处与仓库**：IEEE TIFS 论文 *LAN: Learning Adaptive Neighbors for Real-Time Insider Threat Detection*，官方仓库 [Li1Neo/LAN](https://github.com/Li1Neo/LAN)。
  - **核心原理**：突破传统 UEBA 按“整天/整周”滞后聚合的局限，在**单条活动事件（Activity-Level）到达瞬间实时打分**。LAN 基于历史用户活动序列动态学习混合图结构上的“自适应同辈邻域（Adaptive Neighbors）”，通过图融合与细粒度上下文预测捕捉隐蔽的异常导出、非工作时段非常规操作及跨部门数据搜集（在 CMU CERT r4.2 / r5.2 上验证优异）。
  - **工业数据 API 映射**：将 CERT 的 `logon/http/file/device` 映射为工业数据平台的“登录 -> 检索设备台账 -> 查询工艺配方 -> 分页导出 CSV/JSON”行为流，精准捕获 R13（跨班次低慢导出）与 R01。

- **M13｜OWAD（开放世界安全异常检测：分布漂移感知、解释与无遗忘适应）** `[全新补齐]`
  - **出处与仓库**：NDSS 2022 论文 *OWAD: Open-World Anomaly Detection*，官方仓库 [dongtsi/OWAD](https://github.com/dongtsi/OWAD)。
  - **核心原理**：专门针对深度学习安全检测器上线后遇到的 **Normality Shift（正常分布漂移，例如产线工艺调整、API 正常扩容）** 问题，构建了“**分布漂移检测（Shift Detection） -> 漂移特征可解释归因（Shift Explanation） -> 仅针对漂移子空间的轻量无灾难性遗忘适配（Shift Adaptation）**”三段式闭环框架。
  - **科研价值**：相比原清单仅用统计特征做均方差报警的 River ADWIN，OWAD 直接打通了安全深度模型（AE/RNN/MLP 等）在工业非平稳流下的自我演进闭环，极具顶会实验对照价值。

- **M14｜CADE / Transcendent（对比漂移解释与保形预测不确定性拒识）** `[全新补齐]`
  - **出处与仓库**：USENIX Security 2021 **CADE**（[whyisyoung/CADE](https://github.com/whyisyoung/CADE)）与 ACSAC 2021 **Transcendent**（[s2labres/transcendent-release](https://github.com/s2labres/transcendent-release)）。
  - **核心原理**：
    - **CADE**：利用对比自编码器（Contrastive Autoencoder）在潜空间拉开不同正常工况簇的距离，依据隐空间距离定位漂移样本，并反推引起漂移的具体输入特征维度；
    - **Transcendent**：引入**保形预测（Conformal Evaluation / Non-conformity Measure）**，计算每个检测结果的可信度（Credibility）与置信度（Confidence）。**当模型遭遇从未见过的工业维护模式或未知攻击分布时，主动输出“低置信拒识/不确定”信号**，交给人类安全员或进入强化观察期，而非强行给出虚假的高分或误放行——这是与支柱六（M17 主观逻辑不确定度 $u$）天然契合的数学桥梁。

---

#### 支柱五：工业多源数据与物理过程一致性关联

> **支柱定位**：精准去重原清单 7 个同质时序模型，只保留最契合“API 控制命令 ↔ 物理传感关联”的两大代表路线，严格避免无效算力内耗。

- **M15｜GDN（图偏差网络：多变量工业指标与过程依赖破坏检测）** `[沿用 · 须严格修评估泄漏]`
  - **出处与仓库**：AAAI 2021，官方仓库 [d-ailin/GDN](https://github.com/d-ailin/GDN)。
  - **核心原理**：无需先验拓扑，自动学习传感测点/API 指标间的有向图关联嵌入与注意力预测，当攻击者篡改参数（T0836 / R08）或伪造遥测回报（T1692/002 / R10）破坏“阀门开度—压力—流量”物理关联或“API QPS—响应字节—DB 连接”系统关联时，基于节点最大归一化残差定位异常根因点位。
  - **必须保留的修正**：严禁使用原仓 `run.sh` 的 `-report best`；必须修改 `evaluate.py` 中 `get_err_scores` 以**仅从正常训练集/验证集统计 median 与 IQR**，不能依赖测试集残差分布；且在旧版 PyTorch/PyG 环境下需在独立 WSL2/Docker 隔离复现。

- **M16｜TranAD / TimesNet / USAD（工业时序轻量对抗重构与周期节律对照，结合 TSB-AD）** `[精简整合保留]`
  - **出处与仓库**：VLDB 2022 **TranAD**（[imperial-qore/TranAD](https://github.com/imperial-qore/TranAD)）、ICLR 2023 **TimesNet**（[thuml/Time-Series-Library](https://github.com/thuml/Time-Series-Library) 的 `models/TimesNet.py`）、KDD 2020 **USAD**（[manigalati/usad](https://github.com/manigalati/usad)）及 NeurIPS 2024 **TSB-AD** 基准（[TheDatumOrg/TSB-AD](https://github.com/TheDatumOrg/TSB-AD)）。
  - **为什么做精简整合**：
    - 保留 **TranAD**（自条件 + 对抗训练，CPU 路线可行）与 **USAD**（轻量双解码对抗自编码，适合网关/边缘侧对比）、**TimesNet**（2D 多周期傅里叶变换，专门捕获工业轮询、班次切换节律异常）；
    - **降级/淘汰原清单其余冗余项**：剔除 `OmniAnomaly`（TF1.x/Py3.5 老古董，复现性价比极低）、降级 `ML4ITS/mtad-gat-pytorch`（非原作者精确复现且与 GDN 图视角重复）、不把 `Anomaly Transformer` 作为主推荐（结合 **NeurIPS 2024 TSB-AD** 结论：去除 Point-Adjustment 后深度 Transformer 在大量单变量/噪声场景下并不显著优于轻量统计或线性基线）。
  - **复现必改**：复现 `TranAD` 时若使用 WADI/SWaT，务必修改其 `preprocess.py` 中 train/test 各自归一化的缺陷，统一以训练集均值/极值变换验证与测试集。

---

#### 支柱六：零信任动态信任评估、持续风险量化与自适应策略闭环

> **支柱定位**：**全系统与零信任结合的灵魂核心（原清单完全空白）**。负责把支柱一至五输出的异构分数、设备姿态、身份校验及工况状态融合为带时间衰减和不确定性的实时信任度，并驱动 OPA/PEP 执行分级动态访问控制。

- **M17｜Subjective Logic + Time-Decay Bayesian/Dirichlet Trust Engine（主观逻辑与动态贝叶斯持续信任引擎）** `[全新补齐]`
  - **理论与学术来源**：Jøsang 主观逻辑（Subjective Logic）与近年发表于 *IEEE TIFS*、*IEEE IoT-J* 等期刊的 **Dynamic Bayesian / Dirichlet Trust Evaluation & Discounted Belief Fusion (2023–2025)** 框架（如工业联邦/边云零信任中的 Beta-Dirichlet 后验更新、时间衰减和证据折扣融合）。
  - **可复现核心库与实现底座**：
    - 纯 Python 主观逻辑计算引擎：[ctoth/doxa](https://github.com/ctoth/doxa)（无额外重依赖，直接支持主观意见运算、Beta 证据映射与多源信念融合）；
    - 数据血缘与信任传播参考实现：[Essenam97/data-trust-confidence](https://github.com/Essenam97/data-trust-confidence)；
    - 深度学习不确定度结合主观逻辑融合：[bezirganyan/DBF_uncertainty](https://github.com/bezirganyan/DBF_uncertainty)；
    - 时序状态动态贝叶斯更新参考：[weiwei12456/Dynamic-bayesian-network](https://github.com/weiwei12456/Dynamic-bayesian-network)。
  - **核心数学模型（可直接写入论文方法论章节）**：
    1. **意见空间映射（Opinion Triple）**：将每个主体/设备 $e$ 在时刻 $t$ 的可信度表示为四元组 $\omega_e(t) = (b, d, u, a)$，满足约束 $b + d + u = 1$（其中 $b$ 为可信度 Belief，$d$ 为不可信度/风险 Disbelief，$u$ 为**认知不确定性 Uncertainty**，$a$ 为先验基础率 Base Rate）。当检测器处于 `Transcendent` 拒识状态、遥测断流或长时间未观测到新证据时，$u$ 升高而非武断判 $d$。
    2. **时间衰减与持续遗忘（Time-Decay）**：距离上次观测经过 $\Delta t = t - t_{\text{last}}$ 后，历史正负证据按指数/半衰期衰减，或直接向高不确定状态弛豫：
       $$b'(t) = b(t_{\text{last}}) \cdot e^{-\lambda_b \Delta t}, \quad d'(t) = d(t_{\text{last}}) \cdot e^{-\lambda_d \Delta t}, \quad u'(t) = 1 - b'(t) - d'(t)$$
       其中对危险行为通常设 $\lambda_d < \lambda_b$（**信任难建易毁原则**：异常扣分衰减慢、正常加分衰减快）。
    3. **多源证据折扣融合（Trust-Discounted Consensus）**：针对来自 M01–M16 不同模态的校准后证据（经保形/Isotonic 验证校准），按各检测器当前置信权重（含延迟与漂移状态折扣因子 $\gamma_k \in [0,1]$）进行主观逻辑融合算子 $\bigoplus$：
       $$\omega_e^{\text{fused}}(t) = (\gamma_1 \otimes \omega_{e}^{(1)}) \oplus (\gamma_2 \otimes \omega_{e}^{(2)}) \oplus \dots \oplus (\gamma_K \otimes \omega_{e}^{(K)})$$
    4. **上下文预期信任阈值**：最终期望信任度 $E(\omega_e) = b + a \cdot u$ 与目标工业数据的**敏感密级 + 当前物理工况风险等级**进行比较，输出连续信任状态而不只是单次孤立告警。

- **M18｜Uncertainty-Aware RL / Contextual Bandit + OPA（双环风险自适应访问控制 RAdAC 决策模型）** `[全新补齐 + 升级原 OPA]`
  - **理论与学术来源**：**ZT-AIR**（*Zero Trust-Enabled Adaptive Incident Response*, HRL）、**AdaTrust**（双环架构：快速 Beta-Bayesian 评估 + 慢速 PPO 自适应调参）与 **Uncertainty-Aware PPO for ZTA**（2023–2026）；工程与开源参考 [open-policy-agent/opa](https://github.com/open-policy-agent/opa)、[HirulaAbesignha/ztbf-ai-firewall](https://github.com/HirulaAbesignha/ztbf-ai-firewall)、[ssam18/zta-federated-learning](https://github.com/ssam18/zta-federated-learning)。
  - **核心架构：快慢双环 + 硬边界安全兜底（专为工业 SLA 设计）**：
    - **快环（Fast Loop，毫秒级确定性执行）**：OPA Rego 策略引擎作为 PEP 决策核心，首先强制校验**硬授权与 OT 物理安全边界**（如 `subject.id == resource.owner_id`、`work_order_valid`、`process_interlock_ok`、`risk.age_seconds <= 30`）。**绝对底线：即使异常模型给出满分信任，也绝不放行违反明确 RBAC/ABAC 或物理互锁的请求。**
    - **慢环（Slow Loop，秒/分钟级自适应策略与分级动作优化）**：采用上下文赌博机（Contextual Bandit）或不确定性感知 PPO（输入：信任三元组 $(b, d, u)$、数据密级、产线当前生产负载、告警预算余量），输出**五级渐进式访问控制动作**：
      `L0 全量放行` → `L1 字段脱敏/限分页深度` → `L2 降速限流 + 影子旁路强审计` → `L3 Step-up MFA / 工单二次签批` → `L4 仅保留安全读或吊销会话/隔离工作负载`。
    - 通过奖励函数平衡“拦截越权外泄收益 $R_{\text{sec}}$”与“生产停机/误报代价 $C_{\text{avail}}$”，彻底解决 OPA 硬写死阈值 `< 0.7` 无法适应产线波峰波谷和误报代价差异的痛点。

---

### 3.3 独立单列的通用算法基线与工程底座（不计入 18 模型）

为保证对比公平与科研严谨，以下模块单独保留作为**基线对照组**与**工程基础设施**：

1. **通用浅层/流式基线（6 项）**：Random Forest（[run_atrdf_baseline.py](file:///E:/API动态监测模型/research/run_atrdf_baseline.py)）、Isolation Forest（sklearn / [PyOD](https://github.com/yzhao062/pyod)）、Half-Space Trees + ADWIN（[River](https://github.com/online-ml/river) 逐事件 `score_one -> learn_one` 在线流对照）、PCA + InvariantsMiner（[Loglizer](https://github.com/logpai/loglizer)）、KitNET（[Kitsune-py](https://github.com/ymirsky/Kitsune-py) 边缘包统计自编码集成）、DIF（[xuhongzuo/deep-iforest](https://github.com/xuhongzuo/deep-iforest) 表格/时序深层孤立对照）。
2. **工程系统底座（4 项）**：OWASP CRS + ModSecurity / Coraza（静态规则防线）、open-appsec（Nginx 在线机器学习代理工程参考）、SPIFFE / SPIRE（工作负载身份底座）、OPA + Envoy / APISIX（策略执行点与决策点）。
3. **静态 BOLA 源码分析互补视野（2 项代表作）**：ACM CCS 2024（*Detecting Broken Object-Level Authorization Vulnerabilities in Database-Backed Applications*）与 IEEE S&P 2025（*Mocguard: Automatically Detecting Missing-Owner-Check Vulnerabilities in Java Web Applications*）——用于上线前在源码/API 路由层面排查缺失的 Ownership Check，与本报告聚焦的**运行时动态监测**形成“左移静态排雷 + 运行期动态兜底”闭环。

---

## 第 4 章 可复现的端到端方法论与统一严谨评测协议

### 4.1 零信任工业数据 API 动态风险监测参考架构

以下参考架构严格贯彻 **NIST SP 800-207 控制/数据面分离**与**工业业务连续性优先**原则：

```mermaid
flowchart TB
    subgraph S["1. 多源观测与可信身份输入层"]
        direction LR
        API["北向工业数据 API\n(REST / gRPC / DataHub)"]
        OT["南向协议与过程遥测\n(OPC UA / MQTT / 传感器)"]
        IDP["可信身份与权限源\n(SPIFFE / OIDC / 工单与密级矩阵)"]
    end

    subgraph P["2. PEP 网关与双通道特征流水线"]
        direction TB
        PEP["API 网关 / Envoy / APISIX\n(强制阻断、脱敏、限流与 OTel 埋点)"]
        FAST["同步快路径: 毫秒级前置\n(仅请求侧: 规则 / M01 / M02 / M10 AnoEdge)"]
        ASYNC["异步深路径: 准实时关联\n(跨请求/响应: M03 / M04 / M06 / M08 / M12 / M15)"]
    end

    subgraph C["3. 校准、漂移适应与持续信任引擎"]
        direction TB
        CAL["概率校准与不确定性量化\n(M13 OWAD / M14 Transcendent 保形拒识)"]
        TRUST["持续信任与动态风险引擎\n(M17 主观逻辑 b,d,u + 时间衰减 + 折扣融合)"]
    end

    subgraph D["4. 策略决策与自适应闭环 (PDP)"]
        direction TB
        OPA["OPA 硬边界策略校验\n(所有权矩阵 + 工单时效 + 物理互锁)"]
        RL["M18 双环自适应策略器\n(五级响应: 放行 / 脱敏 / 限流 / Step-up / 吊销)"]
    end

    API --> PEP
    IDP --> OPA
    IDP --> TRUST
    PEP --> FAST
    PEP --> ASYNC
    OT --> ASYNC
    FAST --> CAL
    ASYNC --> CAL
    CAL --> TRUST
    TRUST --> OPA
    TRUST --> RL
    OPA --> PEP
    RL --> PEP
```

**架构设计四条硬约束**：
1. **前置/事后严格分离**：进入 `FAST` 同步拦截路径的特征绝不允许包含网关响应长度、HTTP 状态码、后端耗时等响应字段；`response_body` 与物理过程反馈仅流向 `ASYNC` 异步路径，通过更新主体/会话下一时刻的信任度 $\omega_e(t)$ 实现闭环降权。
2. **所有原始分数先校准后融合**：不同模型输出的孤立深度、重建 MSE、对数似然与分类概率必须在**独立正常验证集**上经 Isotonic Regression / Platt Scaling / 保形非符合性分数（Conformal p-value）校准为统一区间的置信证据，严禁裸分直接加权求和。
3. **硬策略与物理安全高于 AI 评分**：即使 `M17` 输出高信任度，一旦 OPA 发现主体无该产线对象所有权或南向安全互锁未满足，仍直接拒绝。
4. **可审计的证据有效期**：`M17` 输出必须附带 `risk_timestamp` 与 TTL，网关超过 TTL 未收到新证据时自动抬升不确定性 $u$ 并收紧策略（Fail-Safe 降级，不盲目放行亦不误中断核心安全保底读链）。

### 4.2 统一严谨评测协议（融合 USENIX Security 2022 与 NeurIPS 2024 准则）

结合安全机器学习顶会规范 **USENIX Security 2022 (*Dos and Don'ts of Machine Learning in Computer Security*)** 与 **NeurIPS 2024 (*TSB-AD*)**，在后续实验中强制执行以下 **6 条评测铁律**：

1. **防时间与实体泄漏的严格切分（Anti-Leakage Split）**：
   - 严禁对多轮会话、重叠滑窗或同一工单周期做随机行打散切分；统一采用**按时间轴切分 + 跨实体/未见路由/未见工单组留出（Out-of-Entity / Out-of-Route Split）**。
   - 词表、TF-IDF、标准化均值/方差、残差 IQR 缩放与阈值分位数**100% 仅在训练集/正常校准集上拟合**。
2. **剔除虚高指标，建立多维度评价矩阵**：
   - **时序层**：禁用 Point-Adjustment（PA-F1）作为主判定标准，主报 **VUS-PR**（Volume Under Precision-Recall Surface）与原始点级/事件级 **PR-AUC**；
   - **API/图/UEBA 层**：由于真实攻击正样本比例极低，主报 **PR-AUC** 与 **固定超低误报率下的召回率（Recall @ FPR = 0.1% 与 0.01%）**，并换算为工程可读的**“每万次正常调用误报数 / 告警预算”**。
3. **严格区分两种延迟指标**：
   - 前置模型（`M01`–`M03`、`M10`、`M17`、`OPA`）：实测并报告 **P50 / P95 / P99 推理延迟（ms）** 与单核 CPU/GPU 吞吐（RPS）；
   - 异步连续模型（`M08`、`M12`、`M15`）：额外报告 **Time-to-Detect (TTD)**（从低慢外泄或工况越界开始到首次跨过动作阈值的时间/事件步数）。
4. **在线漂移与流式评测规范（Test-then-Train）**：
   - 严禁先学后测或查看测试标签；按时间戳逐条执行 `score(x_t) -> emit_decision -> observe_feedback/gate -> update_model`；
   - 强制单列**“合法概念漂移对照组”**（正常换班、工单延期、版本发布），同时评测模型对旧攻击的**灾难性遗忘率（BWT）**。
5. **消融与开集未知攻击压力测试**：
   - 使用 `FUR-API`、留出攻击族或 `CADE/Transcendent` 测试“训练未见新型攻击”时，观察不确定性 $u$ 是否显著升高并成功触发拒识/人工复核。
6. **端到端访问决策增益指标（区分“分类模型”与“零信任系统”）**：
   - 不只对比检测 F1，还须对比“固定静态阈值 OPA” vs “`M17` 主观逻辑时间衰减 + `M18` 自适应响应”在**攻击滞留时间缩短率（攻击成功截取字节减少量）**与**合法正常业务阻塞率（Friction Cost）**上的权衡帕累托前沿。

### 4.3 分阶段可落地复现路线图

| 阶段 | 建议周期与硬件 | 目标与复现模型清单 | 数据与基线对齐 | 阶段交付物与验收标准 |
|---|---|---|---|---|
| **阶段一：CPU 最小闭环验证** | 1–2 周；当前 Windows/WSL2 单机 CPU | `M01 FUR-API (AE/VAE)` + `ATRDF RF`（已跑通）+ `M10 AnoEdge-L`（C++ 编译）+ `M17` 主观逻辑最小引擎（`doxa`）+ `OPA` 扩展 | `FUR-API`、`ATRDF`、`MIDAS DARPA` | 跑通“单次请求检测 + 流式图边计数 -> `doxa` 信念衰减融合 -> OPA 分级决策”闭环脚本；产出首份带 PR-AUC 与 Recall@0.1%FPR 的对照表 |
| **阶段二：多模态深学与漂移突破** | 2–4 周；单 GPU（WSL2 / Linux 容器隔离旧依赖） | `M04 NeuralLog`、`M06 TraceVAE/GTrace`、`M08 Euler`、`M12 LAN`、`M15 GDN`（修泄漏版）、`M13 OWAD` & `M14 Transcendent` | `Loghub`、`GAIA`、`LANL`、`CERT r4.2/r5.2`、`HAI`、`OPC UA` | 完成 5 个垂直领域顶会模型原生指标（修泄漏后）复现；验证 `OWAD/Transcendent` 在换班/发版漂移场景下较静态模型降低的误报幅度 |
| **阶段三：受控靶场零信任联调与论文创新验证** | 3–6 周；Docker Compose 靶场 + 单 GPU | 全链路集成本体系：**`M01/M03` + `M06` + `M08/M10` + `M12` + `M15` -> `M14` 拒识校准 -> `M17` 动态信任 -> `M18` 双环 RL+OPA** | 自建“crAPI/VAmPI + OPC UA + SPIFFE + OTel”受控同步日志库（注入 R01–R13/R19–R20 与正常对照） | 证明**多证据时间衰减 + 不确定性分级动作**相比静态阈值与单模态检测器，在相同低误报约束下大幅减少 BOLA 枚举和低慢外泄损失 |

---

## 第 5 章 面向不同科研与工程目标的选型推荐组合

根据团队算力条件与研究侧重点，推荐直接采用以下三种精选组合：

### 组合 A：顶会/顶刊创新与全链路科研原型路线（最推荐）
> **核心学术故事**：“如何在高非平稳工业数据接口环境下，融合异步多模态监测证据并量化不确定性，实现兼顾物理安全边界与低误报的持续信任评估与分级访问控制？”
- **推荐模型栈**：`M01 FUR-API (VAE)` + `M04 NeuralLog` + `M08 Euler`（或 `M11 SLADE`）+ `M12 LAN` + `M15 GDN` + **`M14 Transcendent`（保形不确定性）** + **`M17` 主观逻辑时间衰减引擎** + **`M18` 双环自适应 OPA**。
- **核心验证基准**：`FUR-API` + `LANL` + `CMU CERT` + `HAI` + 自建“crAPI/OPC UA/OPA”同步受控靶场。

### 组合 B：工业边缘网关低延迟工程落地路线
> **核心工程诉求**：无 GPU 或弱边缘算力、P99 前置延迟 < 10 ms、不误断关键生产指令、可解释易排查。
- **推荐模型栈**：同步前置采用 `M02 ModSec-Learn`（或轻量化规则）+ `M10 AnoEdge-L`（微秒级 C++ 边流草图）+ `OPA` 硬授权/工况互锁；旁路异步服务器采用 `M16 TranAD / USAD`（轻量时序关联）+ `M17` 贝叶斯时间衰减，定时回写撤销/降级列表至网关缓存。

### 组合 C：工业数据安全与防内部低慢泄密（UEBA）专项路线
> **核心场景**：工业数据中台、配方库/图纸库/Historian 数据开放 API 防内部人员与服务账号隐蔽窃取（R01、R02、R13）。
- **推荐模型栈**：`M01 FUR-API`（敏感字段响应与异常参数校验）+ `M08 Euler`（工作负载访问范围图扩展检测）+ `M12 LAN`（实时活动级数据导出行为监控）+ `M13 OWAD`（适应季度/月度合法报表业务变化）+ `M18` 动态分级脱敏与分页熔断。

---

## 附录：与已有研究目录文件交叉索引

- 已有风险定义基座（继续沿用）：[工业零信任API动态风险_背景与风险清单.md](file:///E:/API动态监测模型/工业零信任API动态风险_背景与风险清单.md)
- 既有调研报告（了解前序工作与审计背景）：[工业零信任API动态安全监测_调研报告.md](file:///E:/API动态监测模型/工业零信任API动态安全监测_调研报告.md)
- 既有仓库源码陷阱审计（复现 `M02`/`M05`/`M15`/`M16` 时必读）：[方法仓库核验与场景覆盖.md](file:///E:/API动态监测模型/research/方法仓库核验与场景覆盖.md)、[existing_repo_audit.md](file:///E:/API动态监测模型/research/existing_repo_audit.md)
- 已本地验证基线与 OPA 策略原型：[run_atrdf_baseline.py](file:///E:/API动态监测模型/research/run_atrdf_baseline.py)、[run_iforest_baseline.py](file:///E:/API动态监测模型/research/run_iforest_baseline.py)、[industrial_api.rego](file:///E:/API动态监测模型/research/policy/industrial_api.rego)
- 18 个核心模型结构化矩阵表（便于 Excel 筛选排序）：[curated_models_18_matrix.csv](file:///E:/API动态监测模型/research/curated_models_18_matrix.csv)
