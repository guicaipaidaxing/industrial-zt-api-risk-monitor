# 风险四：“办事不按流程”——跳步越权、微服务调用链与发版漂移监测

## 1. 工业 API 动态风险背景
现代工业互联网平台普遍采用微服务 + K8s 云边架构，核心风险包括：跳过审批流程直接执行、普通服务越权访问集群密钥、微服务跨节点调用链异常绕行或时延劣化，以及系统发版改名导致老审计规则满屏误报。本模块已完整复现全部 6 个方法：**`NeuralLog`、`DeepLog`、`LogBERT`、`GTrace`、`TraceVAE`、`Eadro`**。

## 2. 完整方法代码（`methods/`）
- `run_track4_neurallog_audit.py` + `upstream_NeuralLog/`、`upstream_logdeep/`
- `run_ext_risk4_gtrace_tracevae_eadro_logbert.py` + `upstream_logbert/`、`upstream_GTrace/`、`upstream_TraceVAE/`、`upstream_Eadro/`

## 3. 核心实测结果（`results/`）
- **发版改名漂移（HDFS_v1 改写 30% 日志）**：无解析器 `NeuralLog` 精准度高出传统 `DeepLog` **45 倍**；在真实 K8s 上零标注抓 403 越权区分度达 **0.96**。
- **LogBERT（HDFS_v1 洁净序列）**：掩码预测 + 超球面约束取得 ROC **0.9854**、PR **0.9752**、F1 **0.9539**、R@1% **95.70%**。
- **GTrace vs TraceVAE（Zenodo SN 调用树）**：`GTrace` F1 达 **0.7466**，低误报召回率（R@5% **26.42%**）为 `TraceVAE`（8.87%）的 **3 倍**。
- **Eadro 三模态融合（Zenodo SN 5s 对齐窗口）**：`Eadro_TriModal`（ROC **0.7168** / PR **0.8910** / F1 **0.8683**）全面优于 `Metrics Only`（ROC 0.6627 / F1 0.8459）与 `Traces Only`（ROC 0.6911 / F1 0.8672）。

![NeuralLog vs DeepLog 实测结果](results/fig_t4_neurallog_vs_deeplog.png)

![GTrace、TraceVAE、Eadro 与 LogBERT 实测结果](results/fig_ext_r4_gtrace_eadro_logbert.png)
