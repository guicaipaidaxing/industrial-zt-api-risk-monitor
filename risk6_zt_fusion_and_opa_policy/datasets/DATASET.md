# 风险六（扩展）所用综合验证场景集说明

本模块不直接读取原始流量，而是承接前五类真实模型的实测打分输出，构造 **6 类典型工业现场综合场景**（样例输入位于 `datasets/opa_inputs/`），交由真实 OPA 策略引擎逐一验算：
1. `S1_normal_shift.json`：全绿常规读取 → 预期 **L0 无感放行**
2. `S2_sensitive_recipe_mild_drift.json`：正常访问核心工艺配方 → 预期 **L1 加强全量审计**
3. `S3_cross_detector_conflict.json`：两路模型意见打架 → 预期不确定度飙升并触发 **L3 二次认证**
4. `S4_zeroday_transcendent_reject.json`：未知新漏洞举手拒识 → 预期 **L3 二次认证**
5. `S5_post_attack_quiescent_probe.json`：攻击后静默 18 分钟防洗白 → 预期维持强监管不洗白
6. `S6_safety_interlock_hard_veto.json`：AI 信任 97% 但物理安全锁断开 → 预期 **L4 硬红线一票否决**
