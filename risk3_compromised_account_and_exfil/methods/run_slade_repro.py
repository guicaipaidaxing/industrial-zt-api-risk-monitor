import argparse
import csv
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

REPRO_DIR = Path(__file__).resolve().parent
SLADE_DIR = REPRO_DIR / "SLADE"
OUTPUTS_DIR = REPRO_DIR / "outputs"
PREDS_DIR = OUTPUTS_DIR / "preds"

if str(SLADE_DIR) not in sys.path:
    sys.path.insert(0, str(SLADE_DIR))

from model.SLADE_TGN import SLADE_TGN  # noqa: E402
from utils.data_processing import get_data_node_classification  # noqa: E402
from utils.utils import get_neighbor_finder  # noqa: E402


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_recall_at_fpr(labels: np.ndarray, scores: np.ndarray, target_fpr: float) -> float:
    fpr, tpr, _ = roc_curve(labels, scores)
    valid = np.where(fpr <= target_fpr)[0]
    if len(valid) == 0:
        return 0.0
    return float(tpr[valid[-1]])


def evaluate_slade(
    model: SLADE_TGN,
    data,
    batch_size: int,
    n_neighbors: int,
    device: torch.device,
    only_rec_score: bool = False,
    only_drift_score: bool = False,
    test_inference_time: bool = False,
):
    pred_score = np.zeros(len(data.sources), dtype=np.float64)
    num_instance = len(data.sources)
    num_batch = math.ceil(num_instance / batch_size)

    with torch.no_grad():
        model.eval()
        for k in range(num_batch):
            s_idx = k * batch_size
            e_idx = min(num_instance, s_idx + batch_size)

            if test_inference_time:
                for idx in range(s_idx, e_idx):
                    u = data.sources[idx]
                    v = data.destinations[idx]
                    ts = data.timestamps[idx]
                    model.neighbor_finder.node_to_neighbors[u] = np.append(
                        model.neighbor_finder.node_to_neighbors[u], v
                    )
                    model.neighbor_finder.node_to_neighbors[v] = np.append(
                        model.neighbor_finder.node_to_neighbors[v], u
                    )
                    model.neighbor_finder.node_to_edge_timestamps[u] = np.append(
                        model.neighbor_finder.node_to_edge_timestamps[u], ts
                    )
                    model.neighbor_finder.node_to_edge_timestamps[v] = np.append(
                        model.neighbor_finder.node_to_edge_timestamps[v], ts
                    )

            sources_batch = torch.from_numpy(data.sources[s_idx:e_idx]).long().to(device)
            destinations_batch = torch.from_numpy(data.destinations[s_idx:e_idx]).long().to(device)
            timestamps_batch = torch.from_numpy(data.timestamps[s_idx:e_idx]).float().to(device)

            src_neighbors_np, _, src_neighbors_time_np = model.neighbor_finder.get_temporal_neighbor(
                data.sources[s_idx:e_idx], data.timestamps[s_idx:e_idx], n_neighbors
            )
            dst_neighbors_np, _, dst_neighbors_time_np = model.neighbor_finder.get_temporal_neighbor(
                data.destinations[s_idx:e_idx], data.timestamps[s_idx:e_idx], n_neighbors
            )
            src_neighbors_batch = torch.from_numpy(src_neighbors_np).long().to(device)
            dst_neighbors_batch = torch.from_numpy(dst_neighbors_np).long().to(device)
            src_neighbors_time_batch = torch.from_numpy(src_neighbors_time_np).long().to(device)
            dst_neighbors_time_batch = torch.from_numpy(dst_neighbors_time_np).long().to(device)

            positive_memory_score, drift_score, _, _ = model.compute_anomaly_score(
                sources_batch,
                destinations_batch,
                timestamps_batch,
                src_neighbors_batch,
                dst_neighbors_batch,
                src_neighbors_time_batch,
                dst_neighbors_time_batch,
                n_neighbors,
            )

            rec_np = positive_memory_score.reshape(-1).cpu().numpy()
            drift_np = drift_score.reshape(-1).cpu().numpy()
            if np.isnan(rec_np).any() or np.isnan(drift_np).any():
                raise ValueError("NaN detected in SLADE anomaly scores during evaluation.")

            if only_drift_score:
                pred_score[s_idx:e_idx] = (-drift_np + 1.0) / 2.0
            elif only_rec_score:
                pred_score[s_idx:e_idx] = (-rec_np + 1.0) / 2.0
            else:
                pred_score[s_idx:e_idx] = (-drift_np - rec_np + 2.0) / 4.0

    roc_auc = float(roc_auc_score(data.labels, pred_score))
    pr_auc = float(average_precision_score(data.labels, pred_score))
    rec_1pct = compute_recall_at_fpr(data.labels, pred_score, 0.01)
    rec_01pct = compute_recall_at_fpr(data.labels, pred_score, 0.001)
    return {
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "recall_at_fpr_1pct": rec_1pct,
        "recall_at_fpr_01pct": rec_01pct,
        "pred_score": pred_score,
    }


def run_single_experiment(cfg: dict, device: torch.device, cached_datasets: dict) -> dict:
    dataset = cfg["dataset"]
    bs = cfg.get("bs", 100)
    n_degree = cfg.get("n_degree", 20)
    n_head = cfg.get("n_head", 2)
    n_epoch = cfg.get("n_epoch", 10)
    lr = cfg.get("lr", 3e-6)
    drop_out = cfg.get("drop_out", 0.1)
    message_dim = cfg.get("message_dim", 128)
    memory_dim = cfg.get("memory_dim", 256)
    agg_type = cfg.get("agg_type", "TGAT")
    negative_memory_type = cfg.get("negative_memory_type", "train")
    message_updater = cfg.get("message_updater", "mlp")
    memory_updater = cfg.get("memory_updater", "gru")
    training_ratio = cfg.get("training_ratio", 0.85)
    lr_decay = cfg.get("lr_decay", 0.8)
    weight_decay = cfg.get("weight_decay", 0.0001)
    srf = cfg.get("srf", 0.1)
    drf = cfg.get("drf", 0.1)
    only_drift_loss_score = cfg.get("only_drift_loss_score", False)
    only_recovery_loss_score = cfg.get("only_recovery_loss_score", False)
    only_drift_score = cfg.get("only_drift_score", False)
    only_rec_score = cfg.get("only_rec_score", False)
    test_inference_time = cfg.get("test_inference_time", False)
    n_runs = cfg.get("n_runs", 1)
    base_seed = cfg.get("seed", 0)

    cache_key = (dataset, training_ratio, n_degree)
    if cache_key not in cached_datasets:
        full_data, train_data, test_data = get_data_node_classification(
            dataset, training_ratio=training_ratio
        )
        max_idx = max(full_data.unique_nodes)
        train_ngh_finder = get_neighbor_finder(train_data, uniform=False, max_node_idx=max_idx)
        full_ngh_finder = get_neighbor_finder(full_data, uniform=False, max_node_idx=max_idx)
        src_neighbors, _, src_neighbors_time = train_ngh_finder.get_temporal_neighbor_tqdm(
            train_data.sources, train_data.timestamps, n_degree
        )
        dst_neighbors, _, dst_neighbors_time = train_ngh_finder.get_temporal_neighbor_tqdm(
            train_data.destinations, train_data.timestamps, n_degree
        )
        cached_datasets[cache_key] = {
            "full_data": full_data,
            "train_data": train_data,
            "test_data": test_data,
            "max_idx": max_idx,
            "train_ngh_finder": train_ngh_finder,
            "full_ngh_finder": full_ngh_finder,
            "src_neighbors": src_neighbors,
            "dst_neighbors": dst_neighbors,
            "src_neighbors_time": src_neighbors_time,
            "dst_neighbors_time": dst_neighbors_time,
        }

    ds = cached_datasets[cache_key]
    full_data = ds["full_data"]
    train_data = ds["train_data"]
    test_data = ds["test_data"]
    max_idx = ds["max_idx"]
    train_ngh_finder = ds["train_ngh_finder"]
    full_ngh_finder = ds["full_ngh_finder"]
    src_neighbors = ds["src_neighbors"]
    dst_neighbors = ds["dst_neighbors"]
    src_neighbors_time = ds["src_neighbors_time"]
    dst_neighbors_time = ds["dst_neighbors_time"]

    run_records = []
    last_pred_score = None

    for run_idx in range(n_runs):
        run_seed = base_seed + run_idx
        set_seed(run_seed)

        model = SLADE_TGN(
            neighbor_finder=train_ngh_finder,
            n_nodes=full_data.n_unique_nodes,
            n_edges=full_data.n_interactions,
            device=device,
            n_layers=1,
            n_heads=n_head,
            dropout=drop_out,
            message_dimension=message_dim,
            memory_dimension=memory_dim,
            n_neighbors=n_degree,
            memory_agg_type=agg_type,
            negative_memory_type=negative_memory_type,
            message_updater=message_updater,
            memory_updater=memory_updater,
            src_reg_factor=srf,
            dst_reg_factor=drf,
            only_drift_loss=only_drift_loss_score,
            only_recovery_loss=only_recovery_loss_score,
        ).to(device)

        train_data_sources = torch.from_numpy(train_data.sources).long().to(device)
        train_data_destinations = torch.from_numpy(train_data.destinations).long().to(device)
        train_data_timestamps = torch.from_numpy(train_data.timestamps).float().to(device)
        train_data_src_neighbors = torch.from_numpy(src_neighbors).long().to(device)
        train_data_dst_neighbors = torch.from_numpy(dst_neighbors).long().to(device)
        train_data_src_neighbors_time = torch.from_numpy(src_neighbors_time).long().to(device)
        train_data_dst_neighbors_time = torch.from_numpy(dst_neighbors_time).long().to(device)

        num_instance = len(train_data.sources)
        num_batch = math.ceil(num_instance / bs)

        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
        scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=lr_decay)
        negative_train_nodes = (
            torch.from_numpy(np.array(list(set(train_data.destinations) | set(train_data.sources))))
            .long()
            .to(device)
        )

        epoch_train_times = []
        epoch_infer_times = []
        epoch_losses = []
        epoch_aucs = []
        final_eval = None

        for epoch in range(n_epoch):
            model.memory.__init_memory__()
            model.set_neighbor_finder(train_ngh_finder)
            m_loss = []

            t0 = time.time()
            for k in range(num_batch):
                optimizer.zero_grad()
                s_idx = k * bs
                e_idx = min(num_instance, s_idx + bs)

                sources_batch = train_data_sources[s_idx:e_idx]
                destinations_batch = train_data_destinations[s_idx:e_idx]
                timestamps_batch = train_data_timestamps[s_idx:e_idx]
                src_neighbors_batch = train_data_src_neighbors[s_idx:e_idx]
                dst_neighbors_batch = train_data_dst_neighbors[s_idx:e_idx]
                src_neighbors_time_batch = train_data_src_neighbors_time[s_idx:e_idx]
                dst_neighbors_time_batch = train_data_dst_neighbors_time[s_idx:e_idx]

                model.train()
                _, _, _, _, contrastive_loss = model.compute_node_diff_score(
                    sources_batch,
                    destinations_batch,
                    timestamps_batch,
                    src_neighbors_batch,
                    dst_neighbors_batch,
                    src_neighbors_time_batch,
                    dst_neighbors_time_batch,
                    n_degree,
                    negative_train_nodes,
                )
                if only_drift_loss_score and k == 0:
                    continue
                contrastive_loss.backward()
                optimizer.step()
                m_loss.append(float(contrastive_loss.item()))
                model.memory.detach_memory()
            t1 = time.time()
            epoch_train_times.append(t1 - t0)

            scheduler.step()
            if test_inference_time:
                eval_ngh_finder = get_neighbor_finder(train_data, uniform=False, max_node_idx=max_idx)
                model.set_neighbor_finder(eval_ngh_finder)
            else:
                model.set_neighbor_finder(full_ngh_finder)

            if device.type == "cuda":
                torch.cuda.synchronize()
            inf0 = time.time()
            eval_res = evaluate_slade(
                model,
                test_data,
                bs,
                n_neighbors=n_degree,
                device=device,
                only_rec_score=only_rec_score or only_recovery_loss_score,
                only_drift_score=only_drift_loss_score or only_drift_score,
                test_inference_time=test_inference_time,
            )
            if device.type == "cuda":
                torch.cuda.synchronize()
            inf1 = time.time()

            epoch_infer_times.append(inf1 - inf0)
            mean_loss = float(sum(m_loss) / len(m_loss))
            epoch_losses.append(mean_loss)
            epoch_aucs.append(eval_res["roc_auc"])
            final_eval = eval_res
            print(
                f"  [{cfg['name']}][run={run_idx} seed={run_seed}][epoch {epoch}/{n_epoch-1}] "
                f"mloss={mean_loss:.4f} roc_auc={eval_res['roc_auc']:.4f} pr_auc={eval_res['pr_auc']:.4f} "
                f"train_s={t1-t0:.2f} infer_s={inf1-inf0:.2f}",
                flush=True,
            )

        last_pred_score = final_eval["pred_score"]
        n_test = len(test_data.sources)
        mean_infer_s = float(np.mean(epoch_infer_times))
        run_records.append(
            {
                "run_idx": run_idx,
                "seed": run_seed,
                "roc_auc": final_eval["roc_auc"],
                "pr_auc": final_eval["pr_auc"],
                "recall_at_fpr_1pct": final_eval["recall_at_fpr_1pct"],
                "recall_at_fpr_01pct": final_eval["recall_at_fpr_01pct"],
                "epoch_train_time_mean_s": float(np.mean(epoch_train_times)),
                "epoch_train_time_std_s": float(np.std(epoch_train_times)),
                "inference_time_total_s": float(epoch_infer_times[-1]),
                "inference_time_mean_s": mean_infer_s,
                "inference_ms_per_edge": float((mean_infer_s * 1000.0) / n_test),
                "inference_rps": float(n_test / mean_infer_s) if mean_infer_s > 0 else 0.0,
                "epoch_losses": epoch_losses,
                "epoch_aucs": epoch_aucs,
            }
        )

    PREDS_DIR.mkdir(parents=True, exist_ok=True)
    pred_path = PREDS_DIR / f"{cfg['name']}.npz"
    np.savez_compressed(
        pred_path,
        scores=last_pred_score,
        labels=test_data.labels,
        timestamps=test_data.timestamps,
    )

    def agg(key: str):
        vals = [r[key] for r in run_records]
        return float(np.mean(vals)), float(np.std(vals))

    roc_m, roc_s = agg("roc_auc")
    pr_m, pr_s = agg("pr_auc")
    r1_m, r1_s = agg("recall_at_fpr_1pct")
    r01_m, r01_s = agg("recall_at_fpr_01pct")
    tr_m, _ = agg("epoch_train_time_mean_s")
    inf_m, inf_std = agg("inference_time_mean_s")
    ms_m, _ = agg("inference_ms_per_edge")
    rps_m, _ = agg("inference_rps")

    return {
        "name": cfg["name"],
        "group": cfg["group"],
        "dataset": dataset,
        "bs": bs,
        "srf": srf,
        "drf": drf,
        "training_ratio": training_ratio,
        "n_epoch": n_epoch,
        "n_runs": n_runs,
        "test_inference_time": test_inference_time,
        "flags": {
            "only_drift_loss_score": only_drift_loss_score,
            "only_recovery_loss_score": only_recovery_loss_score,
            "only_drift_score": only_drift_score,
            "only_rec_score": only_rec_score,
        },
        "n_train_edges": int(len(train_data.sources)),
        "n_test_edges": int(len(test_data.sources)),
        "n_test_pos": int(np.sum(test_data.labels > 0)),
        "roc_auc_mean": roc_m,
        "roc_auc_std": roc_s,
        "pr_auc_mean": pr_m,
        "pr_auc_std": pr_s,
        "recall_at_fpr_1pct_mean": r1_m,
        "recall_at_fpr_1pct_std": r1_s,
        "recall_at_fpr_01pct_mean": r01_m,
        "recall_at_fpr_01pct_std": r01_s,
        "epoch_train_time_mean_s": tr_m,
        "inference_time_mean_s": inf_m,
        "inference_time_std_s": inf_std,
        "inference_ms_per_edge": ms_m,
        "inference_rps": rps_m,
        "pred_file": str(pred_path),
        "runs": run_records,
    }


def save_outputs(results: list[dict], device_name: str) -> None:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    json_path = OUTPUTS_DIR / "slade_benchmark_results.json"
    csv_path = OUTPUTS_DIR / "slade_benchmark_summary.csv"

    payload = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "device": device_name,
        "experiments": results,
    }
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    fieldnames = [
        "name",
        "group",
        "dataset",
        "bs",
        "srf",
        "drf",
        "n_epoch",
        "n_runs",
        "test_inference_time",
        "n_train_edges",
        "n_test_edges",
        "n_test_pos",
        "roc_auc_mean",
        "roc_auc_std",
        "pr_auc_mean",
        "pr_auc_std",
        "recall_at_fpr_1pct_mean",
        "recall_at_fpr_01pct_mean",
        "epoch_train_time_mean_s",
        "inference_time_mean_s",
        "inference_ms_per_edge",
        "inference_rps",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            writer.writerow({k: r[k] for k in fieldnames})


def build_experiments(mode: str, wiki_runs: int, syn_runs: int) -> list[dict]:
    exps = [
        # Main Benchmarks
        {"name": "bitcoinalpha_slade", "group": "main", "dataset": "bitcoinalpha", "bs": 100, "srf": 0.1, "drf": 0.1, "n_runs": 3},
        {"name": "bitcoinalpha_slade_hp", "group": "main", "dataset": "bitcoinalpha", "bs": 300, "srf": 1.0, "drf": 10.0, "n_runs": 3},
        {"name": "bitcoinotc_slade", "group": "main", "dataset": "bitcoinotc", "bs": 100, "srf": 0.1, "drf": 0.1, "n_runs": 3},
        {"name": "bitcoinotc_slade_hp", "group": "main", "dataset": "bitcoinotc", "bs": 300, "srf": 10.0, "drf": 1.0, "n_runs": 3},
        {"name": "wikipedia_slade", "group": "main", "dataset": "wikipedia", "bs": 100, "srf": 0.1, "drf": 0.1, "n_runs": wiki_runs},
        {"name": "wikipedia_slade_hp", "group": "main", "dataset": "wikipedia", "bs": 300, "srf": 10.0, "drf": 10.0, "n_runs": 3},
        # Type Analysis
        {"name": "synthetic_hijack_slade", "group": "type_analysis", "dataset": "synthetic_hijack", "bs": 100, "srf": 0.1, "drf": 0.1, "n_runs": syn_runs},
        {"name": "synthetic_new_slade", "group": "type_analysis", "dataset": "synthetic_new", "bs": 100, "srf": 0.1, "drf": 0.1, "n_runs": syn_runs},
        # Ablations on bitcoinalpha (3 runs) & bitcoinotc (1 run)
        {"name": "bitcoinalpha_only_drift_loss_score", "group": "ablation", "dataset": "bitcoinalpha", "bs": 100, "srf": 0.1, "drf": 0.1, "only_drift_loss_score": True, "n_runs": 3},
        {"name": "bitcoinalpha_only_recovery_loss_score", "group": "ablation", "dataset": "bitcoinalpha", "bs": 100, "srf": 0.1, "drf": 0.1, "only_recovery_loss_score": True, "n_runs": 3},
        {"name": "bitcoinalpha_only_drift_score", "group": "ablation", "dataset": "bitcoinalpha", "bs": 100, "srf": 0.1, "drf": 0.1, "only_drift_score": True, "n_runs": 3},
        {"name": "bitcoinalpha_only_rec_score", "group": "ablation", "dataset": "bitcoinalpha", "bs": 100, "srf": 0.1, "drf": 0.1, "only_rec_score": True, "n_runs": 3},
        {"name": "bitcoinotc_only_drift_loss_score", "group": "ablation", "dataset": "bitcoinotc", "bs": 100, "srf": 0.1, "drf": 0.1, "only_drift_loss_score": True, "n_runs": 1},
        {"name": "bitcoinotc_only_recovery_loss_score", "group": "ablation", "dataset": "bitcoinotc", "bs": 100, "srf": 0.1, "drf": 0.1, "only_recovery_loss_score": True, "n_runs": 1},
        {"name": "bitcoinotc_only_drift_score", "group": "ablation", "dataset": "bitcoinotc", "bs": 100, "srf": 0.1, "drf": 0.1, "only_drift_score": True, "n_runs": 1},
        {"name": "bitcoinotc_only_rec_score", "group": "ablation", "dataset": "bitcoinotc", "bs": 100, "srf": 0.1, "drf": 0.1, "only_rec_score": True, "n_runs": 1},
        # Streaming inference time tests
        {"name": "bitcoinalpha_streaming_infer", "group": "streaming_latency", "dataset": "bitcoinalpha", "bs": 100, "srf": 0.1, "drf": 0.1, "test_inference_time": True, "n_runs": 1},
        {"name": "wikipedia_streaming_infer", "group": "streaming_latency", "dataset": "wikipedia", "bs": 100, "srf": 0.1, "drf": 0.1, "test_inference_time": True, "n_runs": 1},
    ]
    if mode == "all":
        return exps
    return [e for e in exps if e["group"] == mode or e["name"] == mode]


def main():
    parser = argparse.ArgumentParser(description="SLADE Official Benchmark Suite Runner")
    parser.add_argument("--mode", type=str, default="all", help="all | main | type_analysis | ablation | streaming_latency | <exp_name>")
    parser.add_argument("--wiki_runs", type=int, default=3)
    parser.add_argument("--syn_runs", type=int, default=1)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--resume", action="store_true", help="Skip experiments already in slade_benchmark_results.json")
    args = parser.parse_args()

    os.chdir(SLADE_DIR)
    device_str = f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_str)
    device_name = torch.cuda.get_device_name(args.gpu) if device.type == "cuda" else "cpu"
    print(f"Using device: {device_str} ({device_name})", flush=True)

    json_path = OUTPUTS_DIR / "slade_benchmark_results.json"
    results = []
    done_names = set()
    if args.resume and json_path.exists():
        existing = json.loads(json_path.read_text(encoding="utf-8"))
        results = existing.get("experiments", [])
        done_names = {r["name"] for r in results}

    exps = build_experiments(args.mode, args.wiki_runs, args.syn_runs)
    cached_datasets = {}

    for cfg in exps:
        if cfg["name"] in done_names:
            print(f"[SKIP] {cfg['name']} already completed.", flush=True)
            continue
        print(f"\n=== Running {cfg['name']} ({cfg['dataset']}, bs={cfg['bs']}, srf={cfg['srf']}, drf={cfg['drf']}, runs={cfg['n_runs']}) ===", flush=True)
        res = run_single_experiment(cfg, device, cached_datasets)
        results = [r for r in results if r["name"] != res["name"]] + [res]
        save_outputs(results, device_name)
        print(
            f"[DONE] {res['name']}: ROC-AUC={res['roc_auc_mean']:.4f}±{res['roc_auc_std']:.4f}, "
            f"PR-AUC={res['pr_auc_mean']:.4f}±{res['pr_auc_std']:.4f}, "
            f"R@1%FPR={res['recall_at_fpr_1pct_mean']:.4f}, "
            f"infer={res['inference_ms_per_edge']:.4f} ms/edge",
            flush=True,
        )


if __name__ == "__main__":
    main()
