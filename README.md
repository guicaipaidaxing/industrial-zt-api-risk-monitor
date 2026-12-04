# 零信任工业数据 API 动态风险监测与全量复现仓库（18/18 方法全覆盖）

## 一、项目背景：为什么工业数据 API 需要“动态风险监测”？

在工业互联网与智能制造平台中，MES、SCADA、边缘网关与云端数据中台之间通过大量数据接口（API）完成**工艺配方查询、生产任务下发、PLC 参数修改、传感器遥测采集**等核心操作。传统边界安全只在进门一刻校验门禁卡和静态格式，无法识别“合法账号在工单过期/设备带载运转时发起的危险调用”。

本项目围绕**零信任“持续验证、动态评估”**理念，将工业数据 API 动态风险拆解为六大模块，**已完成前期调研全部 18 个代表性方法（含核心方法与全部备选对比模型）在真实公开数据集上的完整复现**，并严格按照**“工业背景 + 完整方法代码 / 数据集说明 / 测试结果”三层解耦规范**归档。

---

## 二、统一仓库组织规范（后续扩展严格沿用）

```text
industrial-zt-api-risk-monitor/
├── README.md                                  # 项目总览、工业背景、全量 18 方法实测总表
├── requirements.txt                           # 复现环境依赖（复用统一 PyTorch+CUDA 环境）
├── .gitignore
├── common/                                    # 公共工具（资产下载脚本、清单、统一绘图、Word/PPT 生成）
├── docs/                                      # 汇报文档（白纸黑字精简三章 Word、实战应用、全景调研）
├── risk1_payload_injection_and_zeroday/       # 风险一：毒代码与未知漏洞（SecBERT+Transcendent, FUR-API, ModSec-Learn, CADE）
├── risk2_high_freq_scan_and_flood/            # 风险二：高频冲击与满厂乱扫（AnoEdge-L/G, AnoGraph/K）
├── risk3_compromised_account_and_exfil/       # 风险三：真账号干坏事与横向渗透（SLADE, TADDY, LAN, Euler, PIKACHU）
├── risk4_workflow_bypass_and_api_drift/       # 风险四：跳步越权、调用链与发版漂移（NeuralLog, DeepLog, LogBERT, GTrace, TraceVAE, Eadro）
├── risk5_physical_process_tampering/          # 风险五：物理过程篡改与工况漂移（TranAD, 去泄漏 GDN, USAD, TimesNet, OWAD）
└── risk6_zt_fusion_and_opa_policy/            # 风险六（扩展）：多源融合、防洗白与 OPA 五级联动（doxa + OPA）
```

每个风险模块内部均包含：
- `README.md`：工业 API 业务背景、方法原理对比、实测结论与高清图预览
- `methods/`：本项目的完整可运行复现脚本 + 完整上游方法核心源码（`upstream_*/`）
- `datasets/`：`DATASET.md`（所用公开数据集规模、内容、获取链接与工业场景映射）
- `results/`：全部结构化实测 JSON/CSV 与 300-DPI 高清对比图

---

## 三、全量 18 个已复现方法、公开数据集与核心实测总览

| 风险模块 | 已复现完整方法列表 | 实测公开数据集 | 核心实测亮点 |
|---|---|---|---|
| [风险一](risk1_payload_injection_and_zeroday/) | `SecBERT + Transcendent`、`FUR-API (AE/VAE/GANomaly)`、`ModSec-Learn (L1/L2 SVC & LogReg)`、`CADE` | `ATRDF 2023`、`ECML-PKDD 2007`、`FUR-API (17字段)`、`ModSec-Learn (5万条SQLi)` | SecBERT 准度 **98.95%** + Transcendent 未知漏洞漏报降 **88%**；FUR-VAE ROC **0.8748**；ModSec-Learn L1-SVC F1 **0.9841**（R@1% **98.06%**，剪枝至 27 条规则）；CADE 对比自编码器零日漂移 ROC **0.606** |
| [风险二](risk2_high_freq_scan_and_flood/) | `AnoEdge-L / G`、`AnoGraph / AnoGraph-K`（C++ 极速草图） | `DARPA`（455.4 万条）、`ISCX IDS 2012`（109.7 万条） | 纯 CPU 吞吐 **1,008 万条/秒**（0.1 μs/条），DARPA 区分度 **0.96+**；ISCX 子图抓捕率由 5.9% 跃升至 **63.4%** |
| [风险三](risk3_compromised_account_and_exfil/) | `SLADE`、`TADDY`、`LAN`、`Euler`、`PIKACHU` | `Bitcoin-Alpha / OTC`、`Wikipedia`、`CMU CERT r1`、工业多产线基准 | SLADE 抗 15% 换班漂移抓捕力高基线 **3 倍+**；TADDY 在 Alpha/OTC 上 ROC **0.9935–0.9994**；LAN 在 CMU CERT r1 上 ROC **0.9970**（R@1% **1.0**）；Euler 认证图 ROC **0.7978** 优于 PIKACHU（0.6107） |
| [风险四](risk4_workflow_bypass_and_api_drift/) | `NeuralLog`、`DeepLog`、`LogBERT`、`GTrace`、`TraceVAE`、`Eadro (三模态)` | `HDFS_v1`（57.5 万会话）、`K8s 审计集`、`Zenodo Eadro SN`（Logs+Metrics+Traces） | 发版改名压测 NeuralLog 精准度高 DeepLog **45 倍**；LogBERT 在 HDFS_v1 上 ROC **0.9854**（F1 **0.9539**）；Eadro 三模态融合 ROC **0.7168** / F1 **0.8683** 全面超越单模态消融；GTrace 在 SN 链路低误报召回率达 TraceVAE **3 倍** |
| [风险五](risk5_physical_process_tampering/) | `TranAD`、`去泄漏 GDN`、`USAD`、`TimesNet`、`OWAD` | `HAI 20.07`（50 路热工）、`BATADAL`（36 路供水管网） | TimesNet 在 HAI 上 ROC **0.8447**、F1 **0.6711**；去泄漏 GDN 在 BATADAL 上 5 次隐蔽攻击 **100% 检出**；OWAD 仅用 **2% 标注预算**即将 HAI 漂移 ROC 由 0.9141 提至 **0.9229**、PR 由 0.7659 提至 **0.7915** |
| [风险六（扩展）](risk6_zt_fusion_and_opa_policy/) | `doxa` 主观逻辑融合 + `OPA` 五级联动 | 六类工厂现场综合场景（OPA 实机验算） | **6 / 6 精准拍板**：模型冲突自动转 L3 二次认证、静默 18 分钟不洗白、物理安全锁断开 100% 硬拦截（L4） |
