# 风险五：“口令全合法，但把机器改坏了”——物理过程异常与工况漂移适应

## 1. 工业 API 动态风险背景
即便调用 API 的身份与工单全部合法，仍可能因带载乱改、温水煮青蛙式微调或假仪表盘酿成物理事故；此外，工厂换季、换产品带来的正常工况分布漂移常令静态模型误报飙升。本模块完整复现了 **`TranAD`、`去泄漏 GDN`、`USAD`、`TimesNet`、`OWAD`（开放世界漂移适应）与 `CADE`（对比漂移检测）**。

## 2. 完整方法代码（`methods/`）
- `run_track5_ics_process.py` + `upstream_TranAD/`、`upstream_GDN/`、`upstream_usad/`
- `run_ext_risk5_owad_cade_timesnet.py` + `upstream_OWAD/`、`upstream_Kitsune/`

## 3. 核心实测结果（`results/`）
- **热工系统（HAI 20.07）**：`TimesNet`（FFT 周期 2D 卷积）取得最高 ROC **0.8447** / F1 **0.6711**；`TranAD` 极速 0.009 ms/步（ROC **0.8089**）；`USAD` 揭穿学术界 PA-F1 注水陷阱。
- **供水管网（BATADAL）**：`去泄漏 GDN` 夺冠，5 次隐蔽物理攻击 **100% 全部发现**；`TimesNet` 亦达 ROC **0.8598**。
- **OWAD 漂移适应（HAI 工况漂移）**：仅用 **2% 主动标注预算**，即在不遗忘旧工况前提下将 ROC 由 0.9141 提至 **0.9229**、PR 由 0.7659 提至 **0.7915**、R@1% 由 72.31% 提至 **73.83%**。

![TranAD / GDN / USAD 实测结果](results/fig_t5_ics_hai_batadal.png)

![OWAD、CADE 与 TimesNet 实测结果](results/fig_ext_r5_owad_cade_timesnet.png)
