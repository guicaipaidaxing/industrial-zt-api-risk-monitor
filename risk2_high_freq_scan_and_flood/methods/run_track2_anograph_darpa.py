import json
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

REPRO_DIR = Path(__file__).resolve().parent.parent
ANO_DIR = REPRO_DIR / "tracks/repos/AnoGraph"
CODE_DIR = ANO_DIR / "code"
DATA_DIR = ANO_DIR / "data"
RESULTS_DIR = ANO_DIR / "results"
OUT_DIR = REPRO_DIR / "outputs/tracks"


def compute_recall_at_fpr(labels: np.ndarray, scores: np.ndarray, target_fpr: float) -> float:
    if len(np.unique(labels)) < 2:
        return 0.0
    fpr, tpr, _ = roc_curve(labels, scores)
    valid = np.where(fpr <= target_fpr)[0]
    return float(tpr[valid[-1]]) if len(valid) else 0.0


def run_cmd(cmd: list[str], cwd: Path) -> float:
    t0 = time.perf_counter()
    res = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True, check=True)
    dt = time.perf_counter() - t0
    if res.stdout.strip():
        print(res.stdout.strip(), flush=True)
    if res.stderr.strip():
        print(res.stderr.strip(), flush=True)
    return dt


def eval_score_file(score_path: Path, time_path: Path) -> dict:
    df = pd.read_csv(score_path, names=["score", "label"], sep=" ")
    tdf = pd.read_csv(time_path, sep=r":\s*", engine="python", header=None, names=["metric", "val"])
    avg_s = float(str(tdf["val"].iloc[0]).rstrip("s"))
    total_s = float(str(tdf["val"].iloc[1]).rstrip("s"))

    y = df["label"].values.astype(int)
    s = df["score"].values.astype(np.float64)
    n = len(y)
    pos = int(y.sum())
    roc = float(roc_auc_score(y, s))
    pr = float(average_precision_score(y, s))
    r1 = compute_recall_at_fpr(y, s, 0.01)
    r5 = compute_recall_at_fpr(y, s, 0.05)
    us_per_item = (total_s * 1e6) / max(1, n)
    throughput = n / total_s if total_s > 0 else 0.0
    return {
        "n_records": n,
        "n_pos": pos,
        "pos_rate": float(pos / max(1, n)),
        "roc_auc": roc,
        "pr_auc": pr,
        "recall_at_fpr_1pct": r1,
        "recall_at_fpr_5pct": r5,
        "cpp_avg_time_s": avg_s,
        "cpp_total_time_s": total_s,
        "us_per_record": us_per_item,
        "throughput_per_sec": throughput,
    }


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    exe = CODE_DIR / "main.exe"
    if not exe.exists():
        raise FileNotFoundError(f"Expected compiled binary at {exe}")

    datasets_cfg = [
        {"dataset": "DARPA", "time_window": 30, "edge_threshold": 50},
        {"dataset": "ISCX", "time_window": 60, "edge_threshold": 100},
    ]

    all_results = []
    darpa_sample_npz = {}

    for dcfg in datasets_cfg:
        ds = dcfg["dataset"]
        tw = dcfg["time_window"]
        et = dcfg["edge_threshold"]

        print(f"\n=== Preparing {ds} graph labels (tw={tw}, edge_thr={et}) ===", flush=True)
        run_cmd(
            [str(REPRO_DIR.parent / ".conda_slade/python.exe"), "-s", "process_data.py", ds, str(tw), str(et)],
            cwd=CODE_DIR,
        )

        runs = [
            ("anoedge_g", [str(exe), "anoedge_g", ds, "2", "32", "0.9"], "edge"),
            ("anoedge_l", [str(exe), "anoedge_l", ds, "2", "32", "0.9"], "edge"),
            ("anograph", [str(exe), "anograph", ds, str(tw), str(et), "2", "32"], "graph"),
            ("anograph_k", [str(exe), "anograph_k", ds, str(tw), str(et), "2", "32", "5"], "graph"),
        ]

        for algo, cmd, gran in runs:
            print(f"Running {algo} on {ds}...", flush=True)
            wall_s = run_cmd(cmd, cwd=CODE_DIR)
            if gran == "edge":
                sp = RESULTS_DIR / f"{algo}_{ds}_score.csv"
                tp = RESULTS_DIR / f"{algo}_{ds}_time.csv"
            else:
                sp = RESULTS_DIR / f"{algo}_{ds}_{tw}_{et}_score.csv"
                tp = RESULTS_DIR / f"{algo}_{ds}_{tw}_{et}_time.csv"
            m = eval_score_file(sp, tp)
            m.update({
                "algorithm": algo,
                "dataset": ds,
                "granularity": gran,
                "wall_time_s": wall_s,
                "params": {"rows": 2, "buckets": 32, "decay": 0.9 if gran == "edge" else None, "time_window": tw if gran == "graph" else None, "edge_threshold": et if gran == "graph" else None},
            })
            all_results.append(m)
            print(
                f"  [{ds}][{algo}] ROC-AUC={m['roc_auc']:.4f} | PR-AUC={m['pr_auc']:.4f} | "
                f"R@1%FPR={m['recall_at_fpr_1pct']:.4f} | total_s={m['cpp_total_time_s']:.4f}s "
                f"({m['us_per_record']:.2f} us/rec, {m['throughput_per_sec']:.0f}/s)",
                flush=True,
            )

            if ds == "DARPA" and algo in ("anoedge_g", "anoedge_l"):
                df_tmp = pd.read_csv(sp, names=["score", "label"], sep=" ")
                # Downsample uniformly (keeping all positives + sample of negatives) or store stride for plotting + full ROC
                darpa_sample_npz[f"{algo}_scores"] = df_tmp["score"].values.astype(np.float32)
                if "labels" not in darpa_sample_npz:
                    darpa_sample_npz["labels"] = df_tmp["label"].values.astype(np.int8)

    np.savez_compressed(OUT_DIR / "track2_anograph_darpa_scores.npz", **darpa_sample_npz)
    payload = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "track": "Track 2: AnoEdge / AnoGraph (ACM KDD 2023) on DARPA & ISCX",
        "compiler": "MinGW g++ (-O3 -std=c++17)",
        "results": all_results,
    }
    (OUT_DIR / "track2_anograph_results.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Saved Track 2 results OK.", flush=True)


if __name__ == "__main__":
    main()
