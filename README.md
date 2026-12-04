# 零信任工业数据 API 动态风险监测与复现仓库

## 一、项目背景：为什么工业数据 API 需要“动态风险监测”？

在工业互联网与智能制造平台中，MES、SCADA、边缘网关与云端数据中台之间通过大量数据接口（API）完成**工艺配方查询、生产任务下发、PLC 设备参数修改、传感器遥测采集**等关键操作。

传统边界安全（静态防火墙、一次性账号密码/Token 校验）在工业场景下存在明显盲区：**同一条格式完全合规、持真实门禁凭证的“修改设备参数”API 请求，10:10 在停机检修工单有效期内调用是正常业务，10:30 工单结束、设备切回带载高速生产后继续调用就会引发安全事故。**

本项目围绕**零信任“持续验证、动态评估”**理念，将工业数据 API 面临的动态风险清晰拆解为五类核心单点风险（及可选的第六类多源融合与策略联动），为每一类风险复现国际权威方法、明确区分**方法代码 / 数据集 / 测试结果**，并建立统一的可扩展目录规范，方便后续持续补充新方法复现（如 `LAN`、`TADDY`、`GTrace`、`Eadro`、`OWAD` 等）。

---

## 二、统一仓库组织规范（后续复现严格沿用此结构）

为保证每类风险的方法、数据集与实测结果一目了然，本仓库采用**“按工业 API 风险分模块，模块内三层解耦”**的标准结构：

```text
industrial-zt-api-risk-monitor/
├── README.md                                  # 项目总览、工业背景、统一规范与全量结果总表
├── requirements.txt                           # 复现环境依赖
├── .gitignore
├── common/                                    # 跨模块公共工具（公开资产下载、统一绘图、Word/PPT 生成）
├── docs/                                      # 调研报告、实战应用文档、精简三章 Word 汇报文档
├── risk1_payload_injection_and_zeroday/       # 风险一：请求夹带毒代码与未知新漏洞
├── risk2_high_freq_scan_and_flood/            # 风险二：高频并发冲击与满厂乱扫
├── risk3_compromised_account_and_exfil/       # 风险三：真账号干坏事（盗号越界/工单过期/蚂蚁搬家）
├── risk4_workflow_bypass_and_api_drift/       # 风险四：办事不按流程（跳步越权与发版改名误报）
├── risk5_physical_process_tampering/          # 风险五：口令全合法但把机器改坏了（物理过程异常与假仪表盘）
└── risk6_zt_fusion_and_opa_policy/            # 风险六（扩展）：多源融合、防洗白与 OPA 五级联动
```

**每个风险模块内部严格统一为 4 个部分：**
- `README.md`：该类风险的**工业 API 业务背景与工厂示例**、所选方法与对比基线原理、数据集说明及实测结论；
- `methods/`：该类风险的模型复现脚本与策略代码；
- `datasets/`：所用公开数据集的详细说明（规模、字段、下载链接、与工业 API 场景的映射关系）及轻量输入样例；
- `results/`：结构化实测指标（JSON/CSV）与 300-DPI 高清对比图（PNG）。

> **后续新增复现约定**：例如后续复现 `LAN + CMU CERT` 或 `TADDY` 时，直接放入 `risk3_compromised_account_and_exfil/` 对应的 `methods/`、`datasets/`、`results/` 中并更新模块 `README.md` 与根表即可。

---

## 三、已复现方法、数据集与测试结果总览

| 风险模块 | 工业 API 动态风险场景 | 已复现方法（与对比基线） | 所用数据集 | 核心实测结果 |
|---|---|---|---|---|
| [风险一](risk1_payload_injection_and_zeroday/) | 查产量/改配方参数中夹带毒代码，及未见过的新型漏洞 | `SecBERT + Transcendent`<br>*(对比：`TF-IDF+RF`、无拒识 `SecBERT`)* | `ATRDF 2023`<br>`ECML-PKDD 2007` | 常见毒代码准度 **98.95%**（3.65 ms/条）；72 次隐藏新漏洞漏报由 50 次压至 **6 次（降 88%）**，放行区准度 **99.1%** |
| [风险二](risk2_high_freq_scan_and_flood/) | 边缘盒子中毒高频冲击网关、满厂乱扫 PLC 接口 | `AnoEdge-L / AnoGraph-K`<br>*(对比：`AnoEdge-G`、`AnoGraph`)* | `DARPA`（455.4 万条）<br>`ISCX IDS 2012`（109.7 万条） | 纯 CPU 吞吐 **1,008 万条/秒**（0.1 μs/条），DARPA 区分度 **0.96+**；ISCX 子图抓捕率由 5.9% 跃升至 **63.4%** |
| [风险三](risk3_compromised_account_and_exfil/) | 真实账号盗用跨产线、工单过期继续调参、蚂蚁搬家窃密 | `SLADE` 动态图记忆网络<br>*(对比：传统新奇度统计基线)* | `Bitcoin-Alpha / OTC`、`Wikipedia`、工业多产线交互基准 | 混入 15% 正常换班新接口轮换时，1% 误报线下精准抓捕力高出传统基线 **3 倍以上** |
| [风险四](risk4_workflow_bypass_and_api_drift/) | 跳过审批执行任务、K8s 越权删密钥、发版改名致老工具误报 | 无解析器 `NeuralLog`<br>*(对比：经典模板解析 `DeepLog`)* | `HDFS_v1`（57.5 万会话）<br>`K8s 审计集`（IEEE TDSC 2024） | 改写 30% 日志模拟发版改名后，精准度高出 DeepLog **45 倍**；真实 K8s 零标注抓 403 越权区分度 **0.96** |
| [风险五](risk5_physical_process_tampering/) | 身份工单全合法，但带载乱改、温水煮青蛙或伪造假仪表盘 | `TranAD` & `去泄漏 GDN`<br>*(对比：`USAD`)* | `HAI 20.07`（50 路热工）<br>`BATADAL`（36 路供水管网） | HAI 上 TranAD 最优（0.009 ms/步）；BATADAL 上去泄漏 GDN 5 次隐蔽攻击 **100% 检出**；揭穿 PA-F1 注水陷阱 |
| [风险六（扩展）](risk6_zt_fusion_and_opa_policy/) | 多模型意见打架、攻击后停手洗白、物理安全锁硬红线兜底 | `doxa` 主观逻辑 + `OPA` 五级联动<br>*(对比：加权平均、对称衰减)* | 六类工厂现场综合场景（OPA 实机验算） | **6 / 6 精准拍板**：冲突转 L3 二次认证、静默 18 分钟不洗白、安全锁未就绪 100% 硬拦截（L4） |

---

## 四、汇总文档与公共工具

- **汇总文档（`docs/`）**：
  - [零信任工业数据API动态风险监测_汇报文档.docx](docs/零信任工业数据API动态风险监测_汇报文档.docx)（白纸黑字精简三章版，聚焦前五类单点风险）
  - [零信任工业数据API动态风险监测_全赛道复现与实战应用文档.md](docs/零信任工业数据API动态风险监测_全赛道复现与实战应用文档.md)（完整复现数据与工厂落地应用指南）
  - [零信任工业数据API动态风险监测_全景调研与可复现方法论.md](docs/零信任工业数据API动态风险监测_全景调研与可复现方法论.md)（18 个代表性方法全景调研与数据集清单）
- **公共工具（`common/`）**：包含公开数据集一键下载脚本 `download_plan_a_assets.py`、下载清单 `download_manifest.json`、统一绘图脚本 `plot_all_tracks.py` 及 Word/PPT 自动生成脚本。
