# 风险三：“真账号干坏事”——盗号越界、工单过期与蚂蚁搬家

## 1. 工业 API 动态风险背景
工业零信任中最隐蔽的威胁不是暴力破解，而是**真实账号干坏事**：账号、密码、Token 全部真实有效，请求频率也不高，但访问行为偏离了该账号平时的工段圈子。典型场景包括：① A 产线员工账号被盗，深夜去读 B 产线工艺配方；② 外包维修工单 10:30 到期，旧令牌 11:00 仍在改参数；③ 持合法权限每天只查 5 条配方，一个月悄悄把机密搬空。

## 2. 所选方法与对比基线（`methods/`）
- **核心方法：`SLADE`（动态图记忆网络，ACM KDD 2024）**
  - `methods/run_slade_repro.py`：官方公开动态图基准完整复现与消融。
  - `methods/run_industrial_api_slade.py`：工业多产线动态 API 调用与换班漂移实验。
  - 无需黑客标注，自监督维护每个主体的长期工段记忆向量，输出“短期突变（抓乱扫/蚂蚁搬家）+ 长期圈子偏离（抓跨产线/过期越界）”两路互补信号。
- **对比基线**：传统“见新接口就报警”的频率/新奇度统计基线。

## 3. 所用数据集（`datasets/`）
详见 [datasets/DATASET.md](datasets/DATASET.md)。

## 4. 实测结果（`results/`）
- 详见 [results/SLADE_复现结果报告.md](results/SLADE_复现结果报告.md) 与 [results/slade_benchmark_summary.csv](results/slade_benchmark_summary.csv)。
- **工业多产线换班压测**：在混入 15% 合法新接口轮换的测试中，传统统计基线“见新就误报”（1% 误报线下抓捕率为 0）；SLADE 容忍同产线正常换班，低误报线下精准抓捕力高出 **3 倍以上**。

![SLADE 工业 API 实测效果](results/fig4_industrial_api_effect.png)
