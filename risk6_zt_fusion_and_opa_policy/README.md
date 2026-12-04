# 风险六（扩展）：多源决策融合、防停手洗白与 OPA 五级联动

## 1. 工业 API 动态风险背景
解决多模型意见打架、攻击后停手几分钟洗白风险分、AI 亮绿灯但物理安全锁断开时的硬红线兜底问题。

## 2. 完整方法代码（`methods/`）
- `run_track6_zt_fusion_opa.py`、`industrial_zt_tiered.rego`、`opa_policy_data.json` + `upstream_doxa/`

## 3. 核心实测结果（`results/`）
- 真实 OPA 策略引擎 **6 / 6 精准命中**：模型打架不确定度跃升至 **64%**（触发 L3 二次认证）、攻击后静默 **18 分钟**不洗白、物理安全锁未就绪即便 AI 信任 97% 仍 100% 硬拦截（L4）。

![风险六实测结果](results/fig_t6_zt_fusion_overview.png)
