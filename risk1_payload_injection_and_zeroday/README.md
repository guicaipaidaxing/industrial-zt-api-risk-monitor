# 风险一：请求夹带毒代码、API 滥用与未知新漏洞监测

## 1. 工业 API 动态风险背景
工业数据平台的查询、报表导出与配方写入接口常面临参数夹带毒代码（SQLi/RCE/Log4j）、API 响应异常泄露与未知零日攻击。本模块完整复现了该方向全部代表性方法：**安全预训练语义模型（`SecBERT + Transcendent`）、无监督 API 事务重构（`FUR-API: AE/VAE/GANomaly`）、可解释 WAF 规则学习（`ModSec-Learn`）以及对比漂移检测（`CADE`，脚本见风险五漂移合集）**。

## 2. 完整方法代码（`methods/`）
- `run_track1_secbert_api.py`：SecBERT + Transcendent 共形拒识 + TF-IDF/RF 对比
- `run_ext_risk1_furapi_modsec.py`：FUR-API (AE / VAE / GANomaly) + ModSec-Learn (OWASP CRS L1/L2 SVC & LogReg)
- `upstream_transcendent/`、`upstream_FUR-API/`、`upstream_modsec-learn/`：完整上游参考源码

## 3. 核心实测结果（`results/`）
- **SecBERT + Transcendent（ATRDF）**：常见毒代码准度 **98.95%**（3.65 ms/条）；72 次隐藏 LOG4J/RCE 新漏洞漏报由 50 次压至 **6 次（降 88%）**，放行区准度 **99.1%**。
- **FUR-API（17 字段 API 事务）**：`FUR-VAE` 表现最优（ROC **0.8748**，PR **0.6071**，Recall@5%FPR **67.33%**，0.0035 ms/条），显著优于 `FUR-AE`（0.8202）和 `FUR-GANomaly`（0.7357）。
- **ModSec-Learn（5 万条 SQLi 载荷）**：默认等权 OWASP CRS 规则 F1 仅 **0.9245**（R@1% **86.80%**）；经 `ModSecLearn_LinearSVC_L1` 学习规则权重后，ROC 达 **0.9927**、F1 跃升至 **0.9841**、**R@1% 提升至 98.06%（+11.3%）**，且自动将 36 条规则剪枝至 27 条（`LogReg_L1` 剪枝至 23 条）。

![SecBERT + Transcendent 实测结果](results/fig_t1_secbert_transcendent.png)

![FUR-API 与 ModSec-Learn 实测结果](results/fig_ext_r1_furapi_modsec.png)
