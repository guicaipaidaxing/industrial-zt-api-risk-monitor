# -*- coding: utf-8 -*-
"""
Generate 4 publication-quality 300-DPI Chinese comparison figures for the 12 newly
reproduced methods across Risks 1-5:
  1. fig_ext_r1_furapi_modsec.png
  2. fig_ext_r23_taddy_lan_euler_pikachu.png
  3. fig_ext_r4_gtrace_eadro_logbert.png
  4. fig_ext_r5_owad_cade_timesnet.png
"""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "repro" / "outputs" / "tracks"
FIG_DIR = OUT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def load_json(name):
    return json.loads((OUT_DIR / name).read_text(encoding="utf-8"))


def plot_r1():
    d = load_json("ext_risk1_furapi_modsec_results.json")
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=300)

    # Panel A: FUR-API
    ax = axes[0]
    models = ["FUR_AE", "FUR_VAE", "FUR_GANomaly"]
    labels = ["FUR-AE", "FUR-VAE", "FUR-GANomaly"]
    x = np.arange(len(models))
    w = 0.26
    roc = [d["fur_api"]["models"][m]["roc_auc"] for m in models]
    pr = [d["fur_api"]["models"][m]["pr_auc"] for m in models]
    r5 = [d["fur_api"]["models"][m]["recall_at_fpr_5pct"] for m in models]
    b1 = ax.bar(x - w, roc, w, label="ROC-AUC", color="#2563EB")
    b2 = ax.bar(x, pr, w, label="PR-AUC", color="#10B981")
    b3 = ax.bar(x + w, r5, w, label="Recall@FPR=5%", color="#F59E0B")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.08)
    ax.set_title("FUR-API (17字段API事务无监督检测)", fontsize=11.5, fontweight="bold")
    ax.set_ylabel("指标分数")
    ax.legend(frameon=False, fontsize=8.5)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel B: ModSec-Learn
    ax = axes[1]
    ms = ["Default_OWASP_CRS_EqualWeight", "ModSecLearn_LinearSVC_L2", "ModSecLearn_LinearSVC_L1", "ModSecLearn_LogReg_L1"]
    ml = ["默认CRS\n(36条)", "SVC-L2\n(36条)", "SVC-L1\n(27条)", "LogReg-L1\n(23条)"]
    x = np.arange(len(ms))
    f1 = [d["modsec_learn"]["models"][m]["f1"] for m in ms]
    r1 = [d["modsec_learn"]["models"][m]["recall_at_fpr_1pct"] for m in ms]
    b1 = ax.bar(x - 0.18, f1, 0.34, label="F1", color="#0EA5E9")
    b2 = ax.bar(x + 0.18, r1, 0.34, label="Recall@FPR=1%", color="#DC2626")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.008, f"{h:.3f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(ml, fontsize=8.5)
    ax.set_ylim(0.75, 1.04)
    ax.set_title("ModSec-Learn (5万条SQLi载荷规则权重学习)", fontsize=11.5, fontweight="bold")
    ax.set_ylabel("指标分数")
    ax.legend(frameon=False, fontsize=8.5)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_ext_r1_furapi_modsec.png", bbox_inches="tight")
    plt.close(fig)


def plot_r23():
    d = load_json("ext_risk23_taddy_lan_euler_pikachu_results.json")
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=300)

    # Panel A: TADDY across ratios
    ax = axes[0]
    ratios = ["anom_1pct", "anom_5pct", "anom_10pct"]
    rlabels = ["1% 异常", "5% 异常", "10% 异常"]
    x = np.arange(len(ratios))
    w = 0.20
    a_roc = [d["taddy"]["bitcoin_alpha"]["results_by_ratio"][r]["roc_auc"] for r in ratios]
    a_r1 = [d["taddy"]["bitcoin_alpha"]["results_by_ratio"][r]["recall_at_fpr_1pct"] for r in ratios]
    o_roc = [d["taddy"]["bitcoin_otc"]["results_by_ratio"][r]["roc_auc"] for r in ratios]
    o_r1 = [d["taddy"]["bitcoin_otc"]["results_by_ratio"][r]["recall_at_fpr_1pct"] for r in ratios]
    ax.bar(x - 1.5 * w, a_roc, w, label="Alpha ROC-AUC", color="#2563EB")
    ax.bar(x - 0.5 * w, a_r1, w, label="Alpha R@1%", color="#60A5FA")
    ax.bar(x + 0.5 * w, o_roc, w, label="OTC ROC-AUC", color="#059669")
    ax.bar(x + 1.5 * w, o_r1, w, label="OTC R@1%", color="#34D399")
    ax.set_xticks(x)
    ax.set_xticklabels(rlabels)
    ax.set_ylim(0.85, 1.03)
    ax.set_title("TADDY 动态图 Transformer (Bitcoin-Alpha & OTC)", fontsize=11.5, fontweight="bold")
    ax.set_ylabel("指标分数")
    ax.legend(frameon=False, fontsize=8, ncol=2)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel B: LAN, Euler, PIKACHU on CMU CERT r1
    ax = axes[1]
    names = ["LAN\n(UEBA行为)", "Euler\n(认证图GCN+GRU)", "PIKACHU\n(游走+GRU)"]
    rocs = [
        d["lan_cert_r1"]["LAN"]["roc_auc"],
        d["euler_and_pikachu_cert_r1"]["Euler"]["roc_auc"],
        d["euler_and_pikachu_cert_r1"]["PIKACHU"]["roc_auc"],
    ]
    prs = [
        d["lan_cert_r1"]["LAN"]["pr_auc"],
        d["euler_and_pikachu_cert_r1"]["Euler"]["pr_auc"],
        d["euler_and_pikachu_cert_r1"]["PIKACHU"]["pr_auc"],
    ]
    x = np.arange(len(names))
    b1 = ax.bar(x - 0.18, rocs, 0.34, label="ROC-AUC", color="#7C3AED")
    b2 = ax.bar(x + 0.18, prs, 0.34, label="PR-AUC", color="#F59E0B")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.3f}", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylim(0, 1.12)
    ax.set_title("CMU CERT r1 内部威胁与横向移动实测对比", fontsize=11.5, fontweight="bold")
    ax.set_ylabel("指标分数")
    ax.legend(frameon=False, fontsize=8.5)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_ext_r23_taddy_lan_euler_pikachu.png", bbox_inches="tight")
    plt.close(fig)


def plot_r4():
    d = load_json("ext_risk4_gtrace_tracevae_eadro_logbert_results.json")
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=300)

    # Panel A: GTrace, TraceVAE, Eadro Tri-Modal & Ablations on Zenodo SN
    ax = axes[0]
    labels = ["GTrace\n(链路树)", "TraceVAE\n(双分支)", "Eadro\n(三模态融合)", "仅Metrics\n(消融)", "仅Traces\n(消融)"]
    rocs = [
        d["gtrace_and_tracevae"]["GTrace"]["roc_auc"],
        d["gtrace_and_tracevae"]["TraceVAE"]["roc_auc"],
        d["eadro_trimodal"]["Eadro_TriModal"]["roc_auc"],
        d["eadro_trimodal"]["Ablation_Metrics_Only"]["roc_auc"],
        d["eadro_trimodal"]["Ablation_Traces_Only"]["roc_auc"],
    ]
    f1s = [
        d["gtrace_and_tracevae"]["GTrace"]["best_f1"],
        d["gtrace_and_tracevae"]["TraceVAE"]["best_f1"],
        d["eadro_trimodal"]["Eadro_TriModal"]["best_f1"],
        d["eadro_trimodal"]["Ablation_Metrics_Only"]["best_f1"],
        d["eadro_trimodal"]["Ablation_Traces_Only"]["best_f1"],
    ]
    x = np.arange(len(labels))
    b1 = ax.bar(x - 0.18, rocs, 0.34, label="ROC-AUC", color="#2563EB")
    b2 = ax.bar(x + 0.18, f1s, 0.34, label="Best F1", color="#10B981")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=7.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.2)
    ax.set_ylim(0, 1.05)
    ax.set_title("Zenodo SN 微服务调用链与三模态融合实测", fontsize=11.5, fontweight="bold")
    ax.set_ylabel("指标分数")
    ax.legend(frameon=False, fontsize=8.5)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel B: LogBERT on HDFS_v1
    ax = axes[1]
    lb = d["logbert_hdfs"]["LogBERT"]
    metrics = ["ROC-AUC", "PR-AUC", "Best F1", "Recall@1%FPR"]
    vals = [lb["roc_auc"], lb["pr_auc"], lb["best_f1"], lb["recall_at_fpr_1pct"]]
    colors = ["#2563EB", "#0EA5E9", "#10B981", "#D97706"]
    bars = ax.bar(metrics, vals, width=0.52, color=colors)
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.01, f"{h:.4f}", ha="center", va="bottom", fontsize=9)
    ax.set_ylim(0.80, 1.04)
    ax.set_title("LogBERT 在 HDFS_v1 (57.5万会话) 实测指标", fontsize=11.5, fontweight="bold")
    ax.set_ylabel("指标分数")
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_ext_r4_gtrace_eadro_logbert.png", bbox_inches="tight")
    plt.close(fig)


def plot_r5():
    d = load_json("ext_risk5_owad_cade_timesnet_results.json")
    t5 = load_json("track5_ics_results.json")
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=300)

    # Panel A: OWAD Drift Adaptation + CADE Zero-Day Drift
    ax = axes[0]
    st = d["owad_hai_drift"]["Static_AE"]
    ow = d["owad_hai_drift"]["OWAD_Adapted"]
    ca = d["cade_atrdf_zeroday"]["CADE"]
    labels = ["静态AE\n(未适应漂移)", "OWAD\n(2%预算适应)", "CADE\n(未知漏洞漂移)"]
    rocs = [st["roc_auc"], ow["roc_auc"], ca["roc_auc"]]
    prs = [st["pr_auc"], ow["pr_auc"], ca["pr_auc"]]
    x = np.arange(len(labels))
    b1 = ax.bar(x - 0.18, rocs, 0.34, label="ROC-AUC", color="#7C3AED")
    b2 = ax.bar(x + 0.18, prs, 0.34, label="PR-AUC", color="#EC4899")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.3f}", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.12)
    ax.set_title("OWAD 工况漂移适应 & CADE 未知漏洞漂移检测", fontsize=11.2, fontweight="bold")
    ax.set_ylabel("指标分数")
    ax.legend(frameon=False, fontsize=8.5)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel B: TimesNet vs TranAD / GDN / USAD on HAI & BATADAL
    ax = axes[1]
    models = ["TranAD", "GDN(去泄漏)", "USAD", "TimesNet"]
    hai_rocs = [
        t5["hai_20_07"]["models"]["TranAD"]["test2"]["roc_auc"],
        t5["hai_20_07"]["models"]["GDN_leak_fixed"]["test2"]["roc_auc"],
        t5["hai_20_07"]["models"]["USAD"]["test2"]["roc_auc"],
        d["timesnet_ics"]["hai_20_07"]["TimesNet"]["roc_auc"],
    ]
    bat_rocs = [
        t5["batadal"]["models"]["TranAD"]["roc_auc"],
        t5["batadal"]["models"]["GDN_leak_fixed"]["roc_auc"],
        t5["batadal"]["models"]["USAD"]["roc_auc"],
        d["timesnet_ics"]["batadal"]["TimesNet"]["roc_auc"],
    ]
    x = np.arange(len(models))
    b1 = ax.bar(x - 0.18, hai_rocs, 0.34, label="HAI 20.07 (热工)", color="#D97706")
    b2 = ax.bar(x + 0.18, bat_rocs, 0.34, label="BATADAL (供水)", color="#0284C7")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.3f}", ha="center", va="bottom", fontsize=8.2)
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylim(0, 1.12)
    ax.set_title("工业物理过程四模型横向对比 (ROC-AUC)", fontsize=11.5, fontweight="bold")
    ax.set_ylabel("ROC-AUC")
    ax.legend(frameon=False, fontsize=8.5)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_ext_r5_owad_cade_timesnet.png", bbox_inches="tight")
    plt.close(fig)


def main():
    plot_r1()
    plot_r23()
    plot_r4()
    plot_r5()
    print("Generated all 4 extended 300-DPI figures OK!", flush=True)


if __name__ == "__main__":
    main()
