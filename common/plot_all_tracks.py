# -*- coding: utf-8 -*-
"""
Generate 5 high-resolution (300 DPI) Chinese visualizations for Plan A Tracks 1..6.
Reads only persisted JSON & NPZ outputs in e:\API动态监测模型\repro\outputs\tracks\.
"""
import os
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRACK_DIR = ROOT / "repro" / "tracks"
OUT_DIR = ROOT / "repro" / "outputs" / "tracks"
FIG_DIR = OUT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
os.environ["MPLCONFIGDIR"] = str(TRACK_DIR / ".mplcache")
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, precision_recall_curve

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 300


def annotate_bars(ax, bars, fmt="{:.3f}", fontsize=8.5, dy=0.015):
    for b in bars:
        h = b.get_height()
        ax.text(
            b.get_x() + b.get_width() / 2.0,
            h + dy,
            fmt.format(h),
            ha="center",
            va="bottom",
            fontsize=fontsize,
        )


def plot_t1():
    t1 = json.loads((OUT_DIR / "track1_secbert_results.json").read_text(encoding="utf-8"))
    z1 = np.load(OUT_DIR / "track1_secbert_preds.npz")

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), constrained_layout=True)

    # Panel 1: Closed-Set vs Cross-Source Zero-Shot vs Adapted (ECML)
    ax = axes[0]
    groups = ["ATRDF 闭集\n(SecBERT)", "ATRDF->ECML\n零样本迁移", "ECML 适配\n(SecBERT)", "ECML 基线\n(TFIDF-RF)"]
    pa = t1["part_a_atrdf_closed_set"]["secbert"]
    pc_zs = t1["part_c_ecml_pkdd_2007"]["atrdf_to_ecml_zeroshot"]
    pc_sb = t1["part_c_ecml_pkdd_2007"]["ecml_secbert"]
    pc_rf = t1["part_c_ecml_pkdd_2007"]["ecml_tfidf_rf"]
    f1s = [pa["binary_f1"], pc_zs["binary_f1"], pc_sb["binary_f1"], pc_rf["binary_f1"]]
    aucs = [pa["roc_auc"], pc_zs["roc_auc"], pc_sb["roc_auc"], pc_rf["roc_auc"]]

    x = np.arange(len(groups))
    w = 0.34
    b1 = ax.bar(x - w / 2, f1s, w, label="Binary F1", color="#2563EB", alpha=0.9)
    b2 = ax.bar(x + w / 2, aucs, w, label="ROC-AUC", color="#10B981", alpha=0.9)
    annotate_bars(ax, b1, fmt="{:.3f}", fontsize=8, dy=0.015)
    annotate_bars(ax, b2, fmt="{:.3f}", fontsize=8, dy=0.015)
    ax.set_xticks(x)
    ax.set_xticklabels(groups, fontsize=8.8)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("分数")
    ax.set_title("ATRDF 与 ECML/PKDD 跨源载荷检测对比")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", fontsize=8.5)

    # Panel 2: Transcendent Conformal Credibility Distribution (Known vs Hidden Zero-Day LOG4J/RCE)
    ax = axes[1]
    cred = z1["openset_te_cred"]
    y_bin = z1["openset_te_y"]
    unk = z1["openset_unk_mask"] == 1
    known_benign = cred[(y_bin == 0) & (~unk)]
    known_atk = cred[(y_bin == 1) & (~unk)]
    unk_atk = cred[unk]
    bins = np.linspace(0, 1, 21)
    ax.hist(known_benign, bins=bins, alpha=0.55, density=True, label=f"正常流量 (均值={known_benign.mean():.3f})", color="#10B981")
    ax.hist(known_atk, bins=bins, alpha=0.55, density=True, label=f"已知攻击 (均值={known_atk.mean():.3f})", color="#3B82F6")
    ax.hist(unk_atk, bins=bins, alpha=0.75, density=True, label=f"未知零日 LOG4J/RCE (均值={unk_atk.mean():.3f})", color="#EF4444")
    ax.axvline(0.103, color="#111827", linestyle="--", linewidth=1.4, label="共形拒识阈值 (q10≈0.103)")
    ax.set_xlabel("Transcendent 可信度 (Credibility p-value)")
    ax.set_ylabel("概率密度")
    ax.set_title("开集拒识：未知零日载荷可信度坍缩至左侧")
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend(loc="upper right", fontsize=8.2)

    # Panel 3: Missed Unknown Attacks & Accepted F1 Before vs After Rejection
    ax = axes[2]
    pb = t1["part_b_atrdf_openset_transcendent"]
    no_rej = pb["without_rejection"]
    with_rej = pb["with_transcendent_rejection"]
    cats = ["未知零日漏报数\n(共72条隐藏样本)", "未知零日漏报率", "放行区 Binary F1"]
    # Plot dual-axis for count vs rates cleanly by normalizing or annotating
    ax2 = ax.twinx()
    b_cnt = ax.bar([0 - 0.18, 0 + 0.18], [no_rej["unknown_attack_missed_as_benign"], with_rej["unknown_missed_after_rejection"]],
                   width=0.32, color=["#EF4444", "#F59E0B"], alpha=0.9)
    ax.set_ylabel("未知攻击漏报样本数 (条)", color="#B91C1C")
    ax.set_ylim(0, 62)
    for b in b_cnt:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2, f"{int(b.get_height())} 条", ha="center", va="bottom", fontsize=9, fontweight="bold")

    vals_no = [no_rej["unknown_miss_rate"], no_rej["overall_binary_f1"]]
    vals_yes = [with_rej["unknown_miss_rate_after_rejection"], with_rej["accepted_binary_f1"]]
    b_r1 = ax2.bar([1 - 0.18, 2 - 0.18], vals_no, width=0.32, label="无拒识基线", color="#9CA3AF", alpha=0.85)
    b_r2 = ax2.bar([1 + 0.18, 2 + 0.18], vals_yes, width=0.32, label=f"Transcendent拒识(复核率={with_rej['rejection_rate']:.1%})", color="#2563EB", alpha=0.9)
    annotate_bars(ax2, b_r1, fmt="{:.3f}", fontsize=8.5, dy=0.015)
    annotate_bars(ax2, b_r2, fmt="{:.3f}", fontsize=8.5, dy=0.015)
    ax2.set_ylim(0, 1.15)
    ax2.set_ylabel("比率 / F1 分数")
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(cats, fontsize=8.8)
    ax.set_title("共形拒识拦截未知零日风险闭环收益")
    ax2.legend(loc="upper center", fontsize=8.2)
    ax.grid(axis="y", linestyle="--", alpha=0.3)

    fig.suptitle("赛道一：SecBERT 语义载荷检测 + Transcendent 未知零日共形拒识（ATRDF & ECML/PKDD）", fontsize=13, fontweight="bold")
    fig.savefig(FIG_DIR / "fig_t1_secbert_transcendent.png", dpi=300)
    plt.close(fig)


def plot_t2():
    t2 = json.loads((OUT_DIR / "track2_anograph_results.json").read_text(encoding="utf-8"))
    t3 = json.loads((ROOT / "repro" / "outputs" / "industrial_api_slade_results.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), constrained_layout=True)

    # Panel 1: DARPA & ISCX ROC-AUC & PR-AUC across AnoEdge-G/L & AnoGraph/K
    ax = axes[0]
    algos = ["anoedge_g", "anoedge_l", "anograph", "anograph_k"]
    labels_a = ["AnoEdge-G\n(边级全局)", "AnoEdge-L\n(边级局部)", "AnoGraph\n(子图草图)", "AnoGraph-K\n(Top-K子图)"]
    darpa_roc = [next(r["roc_auc"] for r in t2["results"] if r["dataset"] == "DARPA" and r["algorithm"] == a) for a in algos]
    iscx_roc = [next(r["roc_auc"] for r in t2["results"] if r["dataset"] == "ISCX" and r["algorithm"] == a) for a in algos]
    darpa_pr = [next(r["pr_auc"] for r in t2["results"] if r["dataset"] == "DARPA" and r["algorithm"] == a) for a in algos]

    x = np.arange(len(algos))
    w = 0.26
    b1 = ax.bar(x - w, darpa_roc, w, label="DARPA ROC-AUC", color="#2563EB")
    b2 = ax.bar(x, darpa_pr, w, label="DARPA PR-AUC", color="#F59E0B")
    b3 = ax.bar(x + w, iscx_roc, w, label="ISCX ROC-AUC", color="#10B981")
    annotate_bars(ax, b1, fmt="{:.3f}", fontsize=7.5, dy=0.012)
    annotate_bars(ax, b2, fmt="{:.3f}", fontsize=7.5, dy=0.012)
    annotate_bars(ax, b3, fmt="{:.3f}", fontsize=7.5, dy=0.012)
    ax.set_xticks(x)
    ax.set_xticklabels(labels_a, fontsize=8.5)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("AUC 分数")
    ax.set_title("DARPA(455万边) & ISCX(110万边) 检测性能")
    ax.legend(loc="lower right", fontsize=8.2)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel 2: R@1%FPR vs C++ Throughput (Log scale RPS)
    ax = axes[1]
    r1_darpa = [next(r["recall_at_fpr_1pct"] for r in t2["results"] if r["dataset"] == "DARPA" and r["algorithm"] == a) for a in algos]
    r1_iscx = [next(r["recall_at_fpr_1pct"] for r in t2["results"] if r["dataset"] == "ISCX" and r["algorithm"] == a) for a in algos]
    rps_darpa = [next(r["throughput_per_sec"] for r in t2["results"] if r["dataset"] == "DARPA" and r["algorithm"] == a) for a in algos]

    ax2 = ax.twinx()
    b_d = ax.bar(x - 0.17, r1_darpa, 0.32, label="DARPA R@1%FPR", color="#6366F1", alpha=0.88)
    b_i = ax.bar(x + 0.17, r1_iscx, 0.32, label="ISCX R@1%FPR", color="#EC4899", alpha=0.88)
    annotate_bars(ax, b_d, fmt="{:.2f}", fontsize=8, dy=0.015)
    annotate_bars(ax, b_i, fmt="{:.2f}", fontsize=8, dy=0.015)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Recall @ 1% FPR")
    ax2.plot(x, rps_darpa, "o--", color="#111827", linewidth=2, markersize=6, label="DARPA 吞吐量 (记录/秒)")
    ax2.set_yscale("log")
    ax2.set_ylim(5e2, 6e7)
    ax2.set_ylabel("C++ 吞吐量 (记录/秒, 对数轴)")
    for xi, rps in zip(x, rps_darpa):
        txt = f"{rps/1e6:.1f}M/s" if rps >= 1e6 else f"{rps/1e3:.1f}K/s"
        if rps < 1e4:
            ax2.text(xi, rps * 0.55, txt, ha="center", va="top", fontsize=7.8, fontweight="bold",
                     bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
        else:
            ax2.text(xi, rps * 1.45, txt, ha="center", va="bottom", fontsize=7.8, fontweight="bold",
                     bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
    ax.set_xticks(x)
    ax.set_xticklabels(labels_a, fontsize=8.5)
    ax.set_title("极低误报率召回与 C++ 草图吞吐量")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.8)
    ax.grid(axis="y", linestyle="--", alpha=0.3)

    # Panel 3: Integration with Prior SLADE Track (4 Risk Types on Industrial API Stream)
    ax = axes[2]
    r_keys = ["R01_hijack", "R04_workorder_drift", "R12_rogue_scan", "R13_slow_exfil"]
    r_names = ["R01 身份劫持", "R04 工单漂移", "R12 越权扫描", "R13 慢速渗出"]
    pr_slade = [t3["per_risk_type"][k]["slade"]["pr_auc_mean"] for k in r_keys]
    pr_drift = [t3["per_risk_type"][k]["drift_only"]["pr_auc_mean"] for k in r_keys]
    pr_stat = [t3["per_risk_type"][k]["static_freq"]["pr_auc_mean"] for k in r_keys]

    xr = np.arange(len(r_keys))
    w = 0.26
    bs1 = ax.bar(xr - w, pr_slade, w, label="SLADE 完整版 PR-AUC", color="#2563EB")
    bs2 = ax.bar(xr, pr_drift, w, label="SLADE Drift-only", color="#0EA5E9")
    bs3 = ax.bar(xr + w, pr_stat, w, label="静态频次基线", color="#9CA3AF")
    annotate_bars(ax, bs1, fmt="{:.2f}", fontsize=7.8, dy=0.015)
    annotate_bars(ax, bs2, fmt="{:.2f}", fontsize=7.8, dy=0.015)
    annotate_bars(ax, bs3, fmt="{:.2f}", fontsize=7.8, dy=0.015)
    ax.set_xticks(xr)
    ax.set_xticklabels(r_names, fontsize=8.8)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("PR-AUC")
    ax.set_title("结合先前 SLADE：工业动态图 API 风险分类效果")
    ax.legend(loc="upper left", fontsize=8.2)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    fig.suptitle("赛道二 & 三：流式动态图异常检测（C++ AnoEdge/AnoGraph）与 SLADE 记忆网络对照", fontsize=13, fontweight="bold")
    fig.savefig(FIG_DIR / "fig_t2_anograph_darpa.png", dpi=300)
    plt.close(fig)


def plot_t4():
    t4 = json.loads((OUT_DIR / "track4_neurallog_results.json").read_text(encoding="utf-8"))
    h = t4["hdfs"]
    k = t4["k8s_audit"]

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), constrained_layout=True)

    # Panel 1: HDFS Clean vs 31% Template Evolution OOV Drift (ROC-AUC & PR-AUC & R@1%FPR)
    ax = axes[0]
    metrics = ["Clean\nROC-AUC", "Clean\nPR-AUC", "31%演化\nROC-AUC", "31%演化\nPR-AUC", "31%演化\nR@1%FPR"]
    nl_v = [h["neurallog_clean"]["roc_auc"], h["neurallog_clean"]["pr_auc"], h["neurallog_evolved_oov"]["roc_auc"], h["neurallog_evolved_oov"]["pr_auc"], h["neurallog_evolved_oov"]["recall_at_fpr_1pct"]]
    dl_v = [h["deeplog_clean"]["roc_auc"], h["deeplog_clean"]["pr_auc"], h["deeplog_evolved_oov"]["roc_auc"], h["deeplog_evolved_oov"]["pr_auc"], h["deeplog_evolved_oov"]["recall_at_fpr_1pct"]]
    x = np.arange(len(metrics))
    w = 0.34
    b1 = ax.bar(x - w / 2, nl_v, w, label="NeuralLog (无解析器 SecBERT)", color="#2563EB")
    b2 = ax.bar(x + w / 2, dl_v, w, label="DeepLog (依赖解析器 LSTM)", color="#EF4444", alpha=0.85)
    annotate_bars(ax, b1, fmt="{:.2f}", fontsize=7.6, dy=0.015)
    annotate_bars(ax, b2, fmt="{:.2f}", fontsize=7.6, dy=0.015)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=8.2)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("分数")
    ax.set_title("HDFS_v1 (57.5万会话)：常规 vs 31% 模板演化")
    ax.legend(loc="upper right", fontsize=8.0)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel 2: K8s Audit Unsupervised Detection (Real 403, PrivEsc, OOV FPR)
    ax = axes[1]
    k_scen = ["真实 403 越权拒识\n(PR-AUC)", "真实 403\n(R@5%FPR)", "受控权限提升\n(F1)", "受控权限提升\n(Recall)"]
    nl_roc = [
        k["real_403_holdout"]["neurallog_nextvec"]["pr_auc"],
        k["real_403_holdout"]["neurallog_nextvec"]["recall_at_fpr_5pct"],
        k["controlled_priv_escalation"]["neurallog_nextvec"]["f1"],
        k["controlled_priv_escalation"]["neurallog_nextvec"]["recall"],
    ]
    dl_roc = [
        k["real_403_holdout"]["deeplog_k8s"]["pr_auc"],
        k["real_403_holdout"]["deeplog_k8s"]["recall_at_fpr_5pct"],
        k["controlled_priv_escalation"]["deeplog_k8s"]["f1"],
        k["controlled_priv_escalation"]["deeplog_k8s"]["recall"],
    ]
    xk = np.arange(len(k_scen))
    b1 = ax.bar(xk - w / 2, nl_roc, w, label="NeuralLog-NextVec", color="#10B981")
    b2 = ax.bar(xk + w / 2, dl_roc, w, label="DeepLog-K8s", color="#F59E0B")
    annotate_bars(ax, b1, fmt="{:.3f}", fontsize=7.8, dy=0.015)
    annotate_bars(ax, b2, fmt="{:.3f}", fontsize=7.8, dy=0.015)
    ax.set_xticks(xk)
    ax.set_xticklabels(k_scen, fontsize=8.2)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("分数")
    ax.set_title("PerfSPEC K8s API Audit 无监督检测 (真实403 & 提权)")
    ax.legend(loc="upper left", fontsize=8.2)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel 3: Benign API Naming Evolution False Positive Rate (K8s) + Clean F1 vs HDFS OOV Lesson
    ax = axes[2]
    oov_cats = ["HDFS Clean\n测试集 F1", "HDFS 31%演化\nPR-AUC 保持", "K8s 演化前\n正常 FPR (×10)", "K8s API同义演化\n正常 FPR (×10)"]
    nl_clean_vals = [
        h["neurallog_clean"]["f1"],
        h["neurallog_evolved_oov"]["pr_auc"],
        k["benign_api_evolution_oov"]["neurallog_clean_fpr"] * 10.0,
        k["benign_api_evolution_oov"]["neurallog_evolved_fpr"] * 10.0,
    ]
    dl_clean_vals = [
        h["deeplog_clean"]["f1"],
        h["deeplog_evolved_oov"]["pr_auc"],
        k["benign_api_evolution_oov"]["deeplog_clean_fpr"] * 10.0,
        k["benign_api_evolution_oov"]["deeplog_evolved_fpr"] * 10.0,
    ]
    xo = np.arange(len(oov_cats))
    b_nl = ax.bar(xo - 0.18, nl_clean_vals, 0.34, label="NeuralLog", color="#2563EB")
    b_dl = ax.bar(xo + 0.18, dl_clean_vals, 0.34, label="DeepLog", color="#DC2626", alpha=0.85)
    annotate_bars(ax, b_nl, fmt="{:.3f}", fontsize=7.8, dy=0.015)
    annotate_bars(ax, b_dl, fmt="{:.3f}", fontsize=7.8, dy=0.015)
    ax.set_xticks(xo)
    ax.set_xticklabels(oov_cats, fontsize=8.0)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("F1 / PR-AUC 或 10×FPR")
    ax.set_title("HDFS 演化保留度 & K8s 接口同义演化误报率对比")
    ax.legend(loc="upper right", fontsize=8.2)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    fig.suptitle("赛道四：无解析器 NeuralLog vs 传统 DeepLog（HDFS_v1 & Kubernetes API Audit）", fontsize=13, fontweight="bold")
    fig.savefig(FIG_DIR / "fig_t4_neurallog_vs_deeplog.png", dpi=300)
    plt.close(fig)


def plot_t5():
    t5 = json.loads((OUT_DIR / "track5_ics_results.json").read_text(encoding="utf-8"))
    hai_m = t5["hai_20_07"]["models"]
    bat_m = t5["batadal"]["models"]
    models = ["TranAD", "USAD", "GDN_leak_fixed"]
    m_labels = ["TranAD\n(Transformer)", "USAD\n(对抗双解码)", "去泄漏 GDN\n(图偏差网络)"]

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), constrained_layout=True)

    # Panel 1: Pointwise ROC-AUC & PR-AUC across HAI test2 & BATADAL (Zero PA)
    ax = axes[0]
    hai_roc = [hai_m[m]["test2"]["roc_auc"] for m in models]
    hai_pr = [hai_m[m]["test2"]["pr_auc"] for m in models]
    bat_roc = [bat_m[m]["roc_auc"] for m in models]
    bat_pr = [bat_m[m]["pr_auc"] for m in models]

    x = np.arange(len(models))
    w = 0.19
    b1 = ax.bar(x - 1.5 * w, hai_roc, w, label="HAI test2 ROC-AUC", color="#2563EB")
    b2 = ax.bar(x - 0.5 * w, hai_pr, w, label="HAI test2 PR-AUC", color="#60A5FA")
    b3 = ax.bar(x + 0.5 * w, bat_roc, w, label="BATADAL ROC-AUC", color="#10B981")
    b4 = ax.bar(x + 1.5 * w, bat_pr, w, label="BATADAL PR-AUC", color="#6EE7B7")
    annotate_bars(ax, b1, fmt="{:.2f}", fontsize=7.5, dy=0.012)
    annotate_bars(ax, b2, fmt="{:.2f}", fontsize=7.5, dy=0.012)
    annotate_bars(ax, b3, fmt="{:.2f}", fontsize=7.5, dy=0.012)
    annotate_bars(ax, b4, fmt="{:.2f}", fontsize=7.5, dy=0.012)
    ax.set_xticks(x)
    ax.set_xticklabels(m_labels, fontsize=8.8)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("AUC 分数 (无 PA)")
    ax.set_title("去泄漏逐点 AUC 对比 (HAI test2 & BATADAL)")
    ax.legend(loc="upper right", fontsize=7.8)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel 2: Honest Pointwise Val-P99 F1 vs Interval Recall vs Inflated PA-F1 Ref
    ax = axes[1]
    pw_f1 = [bat_m[m]["pointwise_f1"] for m in models]
    int_rec = [bat_m[m]["interval_recall"] for m in models]
    pa_f1 = [bat_m[m]["pa_f1_inflated_ref"] for m in models]

    w3 = 0.25
    b1 = ax.bar(x - w3, pw_f1, w3, label="逐点 F1 (Val-P99 主指标)", color="#2563EB")
    b2 = ax.bar(x, int_rec, w3, label="连续攻击段召回率 (事件级)", color="#F59E0B")
    b3 = ax.bar(x + w3, pa_f1, w3, label="PA-F1 (膨胀参考对比)", color="#D1D5DB", hatch="//")
    annotate_bars(ax, b1, fmt="{:.3f}", fontsize=7.8, dy=0.015)
    annotate_bars(ax, b2, fmt="{:.3f}", fontsize=7.8, dy=0.015)
    annotate_bars(ax, b3, fmt="{:.3f}", fontsize=7.8, dy=0.015)
    ax.set_xticks(x)
    ax.set_xticklabels(m_labels, fontsize=8.8)
    ax.set_ylim(0, 1.32)
    ax.set_ylabel("F1 / 召回率")
    ax.set_title("BATADAL：真实逐点指标 vs PA-F1 虚高对比")
    ax.legend(loc="upper left", fontsize=8.0)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel 3: Conformal Rejection Benefit on Track 5 (HAI Transcendent & BATADAL Band)
    ax = axes[2]
    ht = t5["hai_20_07"]["transcendent_rejection"]
    bc = t5["batadal"]["conformal_boundary_band"]
    cats = ["HAI 精确率\nPrecision", "HAI F1", "BATADAL 精确率\nPrecision", "BATADAL F1"]
    base_v = [ht["baseline_precision"], ht["baseline_f1"], bc["baseline_precision"], bc["baseline_f1"]]
    kept_v = [ht["kept_precision"], ht["kept_f1"], bc["kept_precision"], bc["kept_f1"]]
    xc = np.arange(len(cats))
    b_base = ax.bar(xc - 0.18, base_v, 0.34, label="无拒识全量判定", color="#9CA3AF")
    b_kept = ax.bar(xc + 0.18, kept_v, 0.34, label=f"共形不确定带分流后保留区", color="#10B981")
    annotate_bars(ax, b_base, fmt="{:.3f}", fontsize=8, dy=0.015)
    annotate_bars(ax, b_kept, fmt="{:.3f}", fontsize=8, dy=0.015)
    ax.set_xticks(xc)
    ax.set_xticklabels(cats, fontsize=8.4)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("分数")
    ax.set_title(f"工控时序引入共形不确定带效果\n(HAI复核={ht['rejection_rate']:.1%}, BATADAL复核={bc['rejection_rate']:.1%})")
    ax.legend(loc="lower right", fontsize=8.0)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    fig.suptitle("赛道五：工业物理过程时序监测（TranAD / USAD / 去泄漏 GDN + 共形分流）", fontsize=13, fontweight="bold")
    fig.savefig(FIG_DIR / "fig_t5_ics_hai_batadal.png", dpi=300)
    plt.close(fig)


def plot_t6():
    t6 = json.loads((OUT_DIR / "track6_zt_opa_results.json").read_text(encoding="utf-8"))
    scenarios = t6["scenarios"]
    trace = t6["asymmetric_decay_trace"]

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.4), constrained_layout=True)

    # Panel 1: 6 Scenarios Subjective Logic (b, d, u) stacked bar + OPA Action badge
    ax = axes[0]
    short_names = [
        "S1 常规遥测\n(L1_PUBLIC)",
        "S2 敏感配方\n(L3_RECIPE)",
        "S3 冲突/演化\n(CCF升u)",
        "S4 未知零日\n(Transcendent)",
        "S5 多轨实锤\n(全赛道协同)",
        "S6 物理联锁\n(硬红线否决)",
    ]
    b_vals = [s["risk_opinion"]["b"] for s in scenarios]
    u_vals = [s["risk_opinion"]["u"] for s in scenarios]
    d_vals = [s["risk_opinion"]["d"] for s in scenarios]
    y_pos = np.arange(len(scenarios))

    ax.barh(y_pos, b_vals, color="#10B981", alpha=0.88, label="信任信念 b (Belief)")
    ax.barh(y_pos, u_vals, left=b_vals, color="#F59E0B", alpha=0.88, label="认知不确定度 u (Uncertainty)")
    left_d = [b + u for b, u in zip(b_vals, u_vals)]
    ax.barh(y_pos, d_vals, left=left_d, color="#EF4444", alpha=0.88, label="攻击不信任度 d (Disbelief)")

    for i, s in enumerate(scenarios):
        act = s["opa_decision"]["action"]
        ax.text(1.02, i, f"OPA -> {act}", va="center", ha="left", fontsize=8.8, fontweight="bold",
                color=("#B91C1C" if "REVOKE" in act else ("#D97706" if "STEP_UP" in act else "#065F46")))

    ax.set_yticks(y_pos)
    ax.set_yticklabels(short_names, fontsize=8.8)
    ax.set_ylim(5.6, -1.05)
    ax.set_xlim(0, 1.56)
    ax.set_xlabel("主观逻辑观点分布 (b + u + d = 1.0)")
    ax.set_title("六类零信任场景：主观逻辑融合观点与 OPA 五级联动裁决")
    ax.legend(loc="upper center", ncol=3, fontsize=8.0, frameon=True)
    ax.grid(axis="x", linestyle="--", alpha=0.3)

    # Panel 2: Asymmetric vs Symmetric Exponential Time-Decay over 30 mins
    ax = axes[1]
    t = [p["t_min"] for p in trace]
    asym_d = [p["asymmetric"]["d"] for p in trace]
    asym_b = [p["asymmetric"]["b"] for p in trace]
    sym_d = [p["symmetric"]["d"] for p in trace]

    ax.axvspan(10, 12, color="#FEE2E2", alpha=0.7, label="攻击突发窗口 (t=10..12 min)")
    ax.plot(t, asym_d, "r-o", markersize=4, linewidth=2.2, label="非对称衰减 Disbelief d (λ_d=0.03/min)")
    ax.plot(t, sym_d, color="#9CA3AF", linestyle="--", marker="s", markersize=3.5, linewidth=1.8, label="对称遗忘基准 Disbelief d (λ=0.25/min)")
    ax.plot(t, asym_b, color="#10B981", linestyle="-.", linewidth=1.8, label="非对称衰减 Belief b (λ_b=0.20/min)")
    ax.axhline(0.35, color="#B91C1C", linestyle=":", linewidth=1.3, label="L4 吊销阈值 (d=0.35)")
    ax.axhline(0.22, color="#D97706", linestyle=":", linewidth=1.3, label="L3 强认证阈值 (d=0.22)")
    ax.set_xlabel("时间 (分钟)")
    ax.set_ylabel("主观逻辑质量分数")
    ax.set_ylim(0, 1.05)
    ax.set_title("静默潜伏期非对称时间衰减：防止攻击者停手后快速“洗白”")
    ax.legend(loc="upper right", fontsize=7.8)
    ax.grid(True, linestyle="--", alpha=0.3)

    fig.suptitle("赛道六：Subjective Logic (doxa) 跨赛道融合 + 非对称衰减 + OPA Rego v1 零信任闭环", fontsize=13, fontweight="bold")
    fig.savefig(FIG_DIR / "fig_t6_zt_fusion_overview.png", dpi=300)
    plt.close(fig)


def main():
    plot_t1()
    print("Generated fig_t1_secbert_transcendent.png")
    plot_t2()
    print("Generated fig_t2_anograph_darpa.png")
    plot_t4()
    print("Generated fig_t4_neurallog_vs_deeplog.png")
    plot_t5()
    print("Generated fig_t5_ics_hai_batadal.png")
    plot_t6()
    print("Generated fig_t6_zt_fusion_overview.png")


if __name__ == "__main__":
    main()
