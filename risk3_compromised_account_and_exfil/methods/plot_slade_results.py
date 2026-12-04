import json
import os
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "mpl_slade_cache"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import auc, average_precision_score, precision_recall_curve, roc_curve

REPRO_DIR = Path(__file__).resolve().parent
OUTPUTS_DIR = REPRO_DIR / "outputs"
PREDS_DIR = OUTPUTS_DIR / "preds"
FIG_DIR = OUTPUTS_DIR / "figures"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "figure.facecolor": "white",
        "axes.facecolor": "#fcfcfd",
    }
)


def load_benchmark_map():
    bench_path = OUTPUTS_DIR / "slade_benchmark_results.json"
    data = json.loads(bench_path.read_text(encoding="utf-8"))
    return data, {exp["name"]: exp for exp in data["experiments"]}


def load_industrial_results():
    ind_path = OUTPUTS_DIR / "industrial_api_slade_results.json"
    return json.loads(ind_path.read_text(encoding="utf-8"))


def annotate_bars(ax, rects, fmt="{:.3f}", dy=0.012, fontsize=8.5):
    for rect in rects:
        h = rect.get_height()
        ax.text(
            rect.get_x() + rect.get_width() / 2.0,
            h + dy,
            fmt.format(h),
            ha="center",
            va="bottom",
            fontsize=fontsize,
            color="#1f2937",
        )


def plot_fig1_official_benchmarks(exp_map: dict, out_path: Path):
    datasets = [("bitcoinalpha", "Bitcoin-Alpha"), ("bitcoinotc", "Bitcoin-OTC"), ("wikipedia", "Wikipedia")]
    slade_roc = [exp_map[f"{d}_slade"]["roc_auc_mean"] for d, _ in datasets]
    slade_roc_std = [exp_map[f"{d}_slade"]["roc_auc_std"] for d, _ in datasets]
    hp_roc = [exp_map[f"{d}_slade_hp"]["roc_auc_mean"] for d, _ in datasets]
    hp_roc_std = [exp_map[f"{d}_slade_hp"]["roc_auc_std"] for d, _ in datasets]

    slade_pr = [exp_map[f"{d}_slade"]["pr_auc_mean"] for d, _ in datasets]
    slade_pr_std = [exp_map[f"{d}_slade"]["pr_auc_std"] for d, _ in datasets]
    hp_pr = [exp_map[f"{d}_slade_hp"]["pr_auc_mean"] for d, _ in datasets]
    hp_pr_std = [exp_map[f"{d}_slade_hp"]["pr_auc_std"] for d, _ in datasets]

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), gridspec_kw={"width_ratios": [1.15, 1.15, 0.95]})

    x = np.arange(len(datasets))
    w = 0.34

    # Panel 1: Main ROC-AUC
    ax = axes[0]
    r1 = ax.bar(x - w / 2, slade_roc, w, yerr=slade_roc_std, capsize=4, label="SLADE (default)", color="#2563eb", alpha=0.9)
    r2 = ax.bar(x + w / 2, hp_roc, w, yerr=hp_roc_std, capsize=4, label="SLADE-HP (tuned)", color="#0ea5e9", alpha=0.9)
    ax.axhline(0.5, color="#9ca3af", linestyle=":", linewidth=1.2, label="Random (0.50)")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in datasets])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("ROC-AUC")
    ax.set_title("Main Benchmarks: ROC-AUC")
    ax.legend(loc="lower right", frameon=True, fontsize=8.5)
    annotate_bars(ax, r1, dy=0.018)
    annotate_bars(ax, r2, dy=0.018)

    # Panel 2: Main PR-AUC
    ax = axes[1]
    r1 = ax.bar(x - w / 2, slade_pr, w, yerr=slade_pr_std, capsize=4, label="SLADE (default)", color="#059669", alpha=0.9)
    r2 = ax.bar(x + w / 2, hp_pr, w, yerr=hp_pr_std, capsize=4, label="SLADE-HP (tuned)", color="#34d399", alpha=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in datasets])
    max_pr = max(max(slade_pr), max(hp_pr))
    ax.set_ylim(0, max(0.35, max_pr * 1.32))
    ax.set_ylabel("PR-AUC (Average Precision)")
    ax.set_title("Main Benchmarks: PR-AUC")
    ax.legend(loc="upper right", frameon=True, fontsize=8.5)
    annotate_bars(ax, r1, dy=max_pr * 0.03)
    annotate_bars(ax, r2, dy=max_pr * 0.03)

    # Panel 3: Synthetic Type Analysis
    ax = axes[2]
    syn_exps = [("synthetic_hijack_slade", "Synthetic-Hijack\n(Type 1 & 3)"), ("synthetic_new_slade", "Synthetic-New\n(Type 2 & 3)")]
    xs = np.arange(len(syn_exps))
    syn_roc = [exp_map[k]["roc_auc_mean"] for k, _ in syn_exps]
    syn_pr = [exp_map[k]["pr_auc_mean"] for k, _ in syn_exps]
    r_roc = ax.bar(xs - w / 2, syn_roc, w, label="ROC-AUC", color="#7c3aed", alpha=0.9)
    r_pr = ax.bar(xs + w / 2, syn_pr, w, label="PR-AUC", color="#f59e0b", alpha=0.9)
    ax.set_xticks(xs)
    ax.set_xticklabels([lbl for _, lbl in syn_exps])
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score")
    ax.set_title("Anomaly Type Analysis (SLADE)")
    ax.legend(loc="upper right", frameon=True, fontsize=8.5)
    annotate_bars(ax, r_roc, dy=0.018)
    annotate_bars(ax, r_pr, dy=0.018)

    fig.suptitle("SLADE (KDD 2024) Official Benchmark Reproduction Results", fontsize=13.5, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_fig2_ablation_study(exp_map: dict, out_path: Path):
    variants = [
        ("slade", "Full SLADE\n(Both + Comb)"),
        ("only_drift_loss_score", "Drift Loss\n+ Drift Score"),
        ("only_recovery_loss_score", "Rec Loss\n+ Rec Score"),
        ("only_drift_score", "Both Losses\n+ Drift Score"),
        ("only_rec_score", "Both Losses\n+ Rec Score"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.4))

    for ax, (ds, title) in zip(axes, [("bitcoinalpha", "Bitcoin-Alpha Ablation (3 runs)"), ("bitcoinotc", "Bitcoin-OTC Ablation (1 run)")]):
        rocs = [exp_map[f"{ds}_{suffix}"]["roc_auc_mean"] for suffix, _ in variants]
        roc_stds = [exp_map[f"{ds}_{suffix}"]["roc_auc_std"] for suffix, _ in variants]
        prs = [exp_map[f"{ds}_{suffix}"]["pr_auc_mean"] for suffix, _ in variants]
        pr_stds = [exp_map[f"{ds}_{suffix}"]["pr_auc_std"] for suffix, _ in variants]

        x = np.arange(len(variants))
        w = 0.36
        r1 = ax.bar(x - w / 2, rocs, w, yerr=roc_stds, capsize=3, label="ROC-AUC", color="#1d4ed8", alpha=0.9)
        r2 = ax.bar(x + w / 2, prs, w, yerr=pr_stds, capsize=3, label="PR-AUC", color="#10b981", alpha=0.9)
        ax.axhline(0.5, color="#9ca3af", linestyle=":", linewidth=1.1, label="Random ROC (0.50)")
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in variants], fontsize=8.8)
        ax.set_ylim(0, 1.04)
        ax.set_ylabel("Metric Value")
        ax.set_title(title)
        ax.legend(loc="upper right", frameon=True, fontsize=8.5)
        annotate_bars(ax, r1, dy=0.018, fontsize=8)
        annotate_bars(ax, r2, dy=0.018, fontsize=8)

    fig.suptitle("SLADE Ablation Study: Memory Drift vs. Neighborhood Recovery", fontsize=13.5, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_fig3_roc_pr_distributions(ind_res: dict, out_path: Path):
    rows_cfg = [
        ("Bitcoin-Alpha", "bitcoinalpha_slade", "bitcoinalpha_slade_hp"),
        ("Bitcoin-OTC", "bitcoinotc_slade", "bitcoinotc_slade_hp"),
        ("Wikipedia", "wikipedia_slade", "wikipedia_slade_hp"),
        ("Industrial-API-ZT (Synthetic)", "industrial_api_zt_slade", None),
    ]

    fig, axes = plt.subplots(len(rows_cfg), 3, figsize=(15.5, 14.5))

    for r_idx, (title, base_name, hp_name) in enumerate(rows_cfg):
        base_npz = np.load(PREDS_DIR / f"{base_name}.npz", allow_pickle=False)
        labels = base_npz["labels"].astype(int)
        scores = base_npz["scores"].astype(float)
        pos_rate = float(labels.mean())

        # ROC curve
        ax_roc = axes[r_idx, 0]
        fpr, tpr, _ = roc_curve(labels, scores)
        roc_val = auc(fpr, tpr)
        if base_name == "industrial_api_zt_slade":
            roc_lbl = f"SLADE (run3={roc_val:.3f}, 3-run={ind_res['overall']['slade']['roc_auc_mean']:.3f})"
        else:
            roc_lbl = f"SLADE (AUC={roc_val:.3f})"
        ax_roc.plot(fpr, tpr, color="#2563eb", lw=2.0, label=roc_lbl)
        if hp_name and (PREDS_DIR / f"{hp_name}.npz").exists():
            hp_npz = np.load(PREDS_DIR / f"{hp_name}.npz", allow_pickle=False)
            fpr_h, tpr_h, _ = roc_curve(hp_npz["labels"].astype(int), hp_npz["scores"].astype(float))
            ax_roc.plot(fpr_h, tpr_h, color="#f97316", lw=1.8, linestyle="--", label=f"SLADE-HP (AUC={auc(fpr_h, tpr_h):.3f})")
        elif "static_scores" in base_npz:
            st_scores = base_npz["static_scores"].astype(float)
            fpr_s, tpr_s, _ = roc_curve(labels, st_scores)
            ax_roc.plot(fpr_s, tpr_s, color="#dc2626", lw=1.6, linestyle="--", label=f"Static-Freq (AUC={auc(fpr_s, tpr_s):.3f})")
        ax_roc.plot([0, 1], [0, 1], color="#9ca3af", lw=1.0, linestyle=":")
        ax_roc.set_xlim(0, 1)
        ax_roc.set_ylim(0, 1.02)
        ax_roc.set_xlabel("False Positive Rate")
        ax_roc.set_ylabel("True Positive Rate")
        ax_roc.set_title(f"{title} — ROC Curve")
        ax_roc.legend(loc="lower right", fontsize=8.2, frameon=True)

        # PR curve (use true step curve & average_precision_score to avoid tie-interpolation distortion)
        ax_pr = axes[r_idx, 1]
        prec, rec, _ = precision_recall_curve(labels, scores)
        ap_val = float(average_precision_score(labels, scores))
        if base_name == "industrial_api_zt_slade":
            pr_lbl = f"SLADE (run3={ap_val:.3f}, 3-run={ind_res['overall']['slade']['pr_auc_mean']:.3f})"
        else:
            pr_lbl = f"SLADE (AP={ap_val:.3f})"
        ax_pr.step(rec, prec, where="post", color="#059669", lw=2.0, label=pr_lbl)
        if hp_name and (PREDS_DIR / f"{hp_name}.npz").exists():
            hp_npz = np.load(PREDS_DIR / f"{hp_name}.npz", allow_pickle=False)
            hp_lbls = hp_npz["labels"].astype(int)
            hp_sc = hp_npz["scores"].astype(float)
            prec_h, rec_h, _ = precision_recall_curve(hp_lbls, hp_sc)
            ap_h = float(average_precision_score(hp_lbls, hp_sc))
            ax_pr.step(rec_h, prec_h, where="post", color="#f97316", lw=1.8, linestyle="--", label=f"SLADE-HP (AP={ap_h:.3f})")
        elif "static_scores" in base_npz:
            st_sc = base_npz["static_scores"].astype(float)
            prec_s, rec_s, _ = precision_recall_curve(labels, st_sc)
            ap_s = float(average_precision_score(labels, st_sc))
            ax_pr.step(rec_s, prec_s, where="post", color="#dc2626", lw=1.6, linestyle="--", label=f"Static-Freq (AP={ap_s:.3f})")
        ax_pr.axhline(pos_rate, color="#9ca3af", lw=1.0, linestyle=":", label=f"Pos Rate ({pos_rate:.3f})")
        ax_pr.set_xlim(0, 1)
        ax_pr.set_ylim(0, 1.02)
        ax_pr.set_xlabel("Recall")
        ax_pr.set_ylabel("Precision")
        ax_pr.set_title(f"{title} — PR Curve")
        ax_pr.legend(loc="upper right", fontsize=8.2, frameon=True)

        # Score Distribution
        ax_dist = axes[r_idx, 2]
        norm_s = scores[labels == 0]
        anom_s = scores[labels == 1]
        bins = np.linspace(max(0.0, float(scores.min()) - 0.02), min(1.0, float(scores.max()) + 0.02), 36)
        ax_dist.hist(norm_s, bins=bins, density=True, alpha=0.55, color="#3b82f6", label=f"Normal (n={len(norm_s)})")
        ax_dist.hist(anom_s, bins=bins, density=True, alpha=0.60, color="#ef4444", label=f"Anomaly (n={len(anom_s)})")
        ax_dist.axvline(float(np.mean(norm_s)), color="#1d4ed8", lw=1.4, linestyle="--")
        ax_dist.axvline(float(np.mean(anom_s)), color="#b91c1c", lw=1.4, linestyle="--")
        if base_name == "industrial_api_zt_slade":
            ax_dist.set_yscale("log")
            ax_dist.set_ylabel("Density (log scale)")
        else:
            ax_dist.set_ylabel("Density")
        ax_dist.set_xlabel("SLADE Anomaly Score")
        ax_dist.set_title(f"{title} — Score Separation")
        ax_dist.legend(loc="upper right", fontsize=8.2, frameon=True)

    fig.suptitle("ROC Curves, Precision-Recall Curves & Normal vs. Anomaly Score Distributions", fontsize=14, fontweight="bold", y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.978])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_fig4_industrial_api_effect(ind_res: dict, out_path: Path):
    ind_npz = np.load(PREDS_DIR / "industrial_api_zt_slade.npz", allow_pickle=False)
    scores = ind_npz["scores"].astype(float)
    labels = ind_npz["labels"].astype(int)
    risk_types = ind_npz["risk_types"].astype(str)

    fig, axes = plt.subplots(1, 2, figsize=(16.5, 6.0), gridspec_kw={"width_ratios": [1.05, 1.25]})

    # Left: Per-Risk-Type ROC-AUC Comparison
    ax = axes[0]
    risk_keys = ["R01_hijack", "R04_workorder_drift", "R12_rogue_scan", "R13_slow_exfil"]
    risk_labels = ["R01\nIdentity Hijack", "R04\nWorkorder Drift", "R12\nRogue Scan", "R13\nSlow Exfil", "Overall\nTest Stream"]

    methods = [
        ("slade", "SLADE (Full)", "#2563eb"),
        ("drift_only", "SLADE (Drift-only)", "#0ea5e9"),
        ("rec_only", "SLADE (Rec-only)", "#10b981"),
        ("static_freq", "Static-Freq Baseline", "#f97316"),
    ]

    x = np.arange(len(risk_labels))
    w = 0.19
    for idx_m, (mkey, mlabel, mcolor) in enumerate(methods):
        vals = [ind_res["per_risk_type"][rk][mkey]["roc_auc_mean"] for rk in risk_keys]
        vals.append(ind_res["overall"][mkey]["roc_auc_mean"])
        offset = (idx_m - 1.5) * w
        rects = ax.bar(x + offset, vals, w, label=mlabel, color=mcolor, alpha=0.9)
        if mkey in ("slade", "static_freq"):
            annotate_bars(ax, rects, fmt="{:.2f}", dy=0.015, fontsize=7.8)

    ax.axhline(0.5, color="#9ca3af", linestyle=":", lw=1.1)
    ax.set_xticks(x)
    ax.set_xticklabels(risk_labels, fontsize=9)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("ROC-AUC")
    ax.set_title("Per-Risk Detection Comparison (3-Run Mean ROC-AUC)")
    ax.legend(loc="lower right", frameon=True, fontsize=8.5)

    # Right: Test Stream Timeline
    ax = axes[1]
    idx_arr = np.arange(len(scores))
    norm_mask = labels == 0
    ax.scatter(idx_arr[norm_mask], scores[norm_mask], s=6, color="#94a3b8", alpha=0.45, label="Normal API Call", rasterized=True)

    # Shaded attack windows & colored markers
    risk_styles = [
        ("R01_hijack", "R01 Identity Hijack", "#ef4444", "#fee2e2", "o"),
        ("R04_workorder_drift", "R04 Workorder Drift", "#f59e0b", "#fef3c7", "s"),
        ("R12_rogue_scan", "R12 Rogue Scan", "#8b5cf6", "#ede9fe", "^"),
        ("R13_slow_exfil", "R13 Slow Exfil", "#059669", "#d1fae5", "D"),
    ]
    for rkey, rlabel, rcolor, shade_color, marker in risk_styles:
        rmask = risk_types == rkey
        if np.any(rmask):
            r_indices = idx_arr[rmask]
            ax.axvspan(int(r_indices.min()), int(r_indices.max()), color=shade_color, alpha=0.45, zorder=0)
            ax.scatter(r_indices, scores[rmask], s=22, color=rcolor, marker=marker, edgecolor="white", linewidth=0.4, label=rlabel, zorder=3)

    p99_thresh = float(np.quantile(scores[norm_mask], 0.99))
    ax.axhline(p99_thresh, color="#dc2626", linestyle="--", lw=1.3, label=f"Normal 99th Pct Threshold ({p99_thresh:.3f})")

    ax.set_xlim(0, len(scores))
    ax.set_ylim(max(0.0, float(scores.min()) - 0.03), min(1.18, float(scores.max()) + 0.18))
    ax.set_xlabel("Chronological Test Event Index")
    ax.set_ylabel("SLADE Anomaly Score")
    ax.set_title("Online SLADE Score Timeline (Run 3, seed=2028)")
    ax.legend(loc="upper left", ncol=2, frameon=True, fontsize=8)

    fig.suptitle(
        "Zero-Trust Industrial Data API Dynamic Risk Monitoring Effect (SLADE, Synthetic 4-Line Simulation)",
        fontsize=13.5,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    _, exp_map = load_benchmark_map()
    ind_res = load_industrial_results()

    p1 = FIG_DIR / "fig1_official_benchmarks.png"
    p2 = FIG_DIR / "fig2_ablation_study.png"
    p3 = FIG_DIR / "fig3_roc_pr_distributions.png"
    p4 = FIG_DIR / "fig4_industrial_api_effect.png"

    plot_fig1_official_benchmarks(exp_map, p1)
    plot_fig2_ablation_study(exp_map, p2)
    plot_fig3_roc_pr_distributions(ind_res, p3)
    plot_fig4_industrial_api_effect(ind_res, p4)

    for p in (p1, p2, p3, p4):
        print(f"Generated {p} ({p.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
