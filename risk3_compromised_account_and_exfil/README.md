# 风险三：“真账号干坏事”——盗号越界、横向移动与蚂蚁搬家监测

## 1. 工业 API 动态风险背景
当攻击者窃取真实员工账号、或内部人员利用合法权限跨产线访问配方/工单过期后继续调参/低频慢速窃密时，单条请求的凭证与格式全部合法，必须依靠**主体历史交互圈子与同行对比**识别异常。本模块已完整复现全部 5 个代表性方法：**`SLADE`、`TADDY`、`LAN`、`Euler`、`PIKACHU`**。

## 2. 完整方法代码（`methods/`）
- `run_slade_repro.py` & `run_industrial_api_slade.py` + `upstream_SLADE/`
- `run_ext_risk23_taddy_lan_euler_pikachu.py` + `upstream_TADDY/`、`upstream_LAN/`、`upstream_Euler/`、`upstream_Pikachu/`

## 3. 核心实测结果（`results/`）
- **SLADE（工业多产线换班基准）**：混入 15% 正常换班新接口轮换时，低误报线下抓捕力高出传统统计基线 **3 倍以上**。
- **TADDY（Bitcoin-Alpha & OTC，1%/5%/10% 异常）**：Alpha ROC **0.9935–0.9947**（R@1% **93.6%–96.8%**）；OTC ROC **0.9976–0.9994**（R@1% **98.9%–99.7%**）。
- **LAN（CMU CERT r1 UEBA）**：结合登录时段、跨主机比例与外设连接序列自适应同行注意力，ROC 达 **0.9970**，R@1% 达 **1.0000**。
- **Euler vs PIKACHU（CMU CERT r1 认证图横向移动）**：`Euler`（快照 GCN + GRU）在千人级二部认证图上取得 ROC **0.7978**，明显优于纯游走特征的 `PIKACHU`（ROC **0.6107**）。

![SLADE 工业 API 实测结果](results/fig4_industrial_api_effect.png)

![TADDY、LAN、Euler 与 PIKACHU 实测对比](results/fig_ext_r23_taddy_lan_euler_pikachu.png)
