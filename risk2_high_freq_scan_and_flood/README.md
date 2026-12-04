# 风险二：高频并发冲击与“满厂乱扫”监测

## 1. 工业 API 动态风险背景
车间边缘网关算力受限（无 GPU），当边缘采集盒子中毒后高频冲击网关或满厂乱扫 PLC 接口时，需要免训练、占内存极小的纯 CPU 微秒级拦截方案。

## 2. 完整方法代码（`methods/`）
- `run_track2_anograph_darpa.py` + `upstream_AnoGraph/`（完整 C++ 高阶计数草图源码：`AnoEdge-G / L`、`AnoGraph / AnoGraph-K`）。

## 3. 核心实测结果（`results/`）
- **DARPA（455.4 万条）**：纯 CPU 吞吐 **1,008 万条/秒（0.1 μs/条）**，综合区分度 **0.96+**。
- **ISCX（95.8% 正常背景）**：1% 误报红线下单边检测仅抓 **5.9%**，子图级 `AnoGraph-K` 跃升至 **63.4%**。

![风险二实测结果](results/fig_t2_anograph_darpa.png)
