import argparse
import csv
import json
import math
import os
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

REPRO_DIR = Path(__file__).resolve().parent
SLADE_DIR = REPRO_DIR / "SLADE"
IND_DATA_DIR = REPRO_DIR / "industrial_api_data"
OUTPUTS_DIR = REPRO_DIR / "outputs"
PREDS_DIR = OUTPUTS_DIR / "preds"

if str(SLADE_DIR) not in sys.path:
    sys.path.insert(0, str(SLADE_DIR))

from model.SLADE_TGN import SLADE_TGN  # noqa: E402
from utils.data_processing import Data  # noqa: E402
from utils.utils import get_neighbor_finder  # noqa: E402


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_recall_at_fpr(labels: np.ndarray, scores: np.ndarray, target_fpr: float) -> float:
    if len(np.unique(labels)) < 2:
        return 0.0
    fpr, tpr, _ = roc_curve(labels, scores)
    valid = np.where(fpr <= target_fpr)[0]
    if len(valid) == 0:
        return 0.0
    return float(tpr[valid[-1]])


def build_industrial_topology():
    """
    Build contiguous 1-based node IDs 1..240 for a 4-line zero-trust industrial API environment.
    - Subjects 1..120: 4 lines x 30 subjects (8 gateway, 10 operator, 6 qa_engineer, 6 contractor).
      Within each line, 1 contractor is designated as a dormant service/contractor account for R12 bursts.
    - API Objects 121..240: 4 lines x 26 line APIs (8 telemetry, 6 recipe, 4 export, 4 workorder, 4 control)
      + 16 shared auth/directory APIs (225..240).
    """
    subjects = {}
    role_counts = [("gateway", 8), ("operator", 10), ("qa_engineer", 6), ("contractor", 6)]
    line_subjects = defaultdict(lambda: defaultdict(list))
    sid = 1
    for line in range(4):
        for role, count in role_counts:
            for k in range(count):
                is_dormant = role == "contractor" and k == count - 1
                subjects[sid] = {
                    "line": line,
                    "role": role,
                    "dormant": is_dormant,
                }
                line_subjects[line][role].append(sid)
                sid += 1
    assert sid - 1 == 120

    apis = {}
    api_counts = [("telemetry", 8), ("recipe", 6), ("export", 4), ("workorder", 4), ("control", 4)]
    line_apis = defaultdict(lambda: defaultdict(list))
    aid = 121
    for line in range(4):
        for zone, count in api_counts:
            for _ in range(count):
                apis[aid] = {"line": line, "zone": zone}
                line_apis[line][zone].append(aid)
                aid += 1
    shared_auth_apis = list(range(aid, 241))
    for x in shared_auth_apis:
        apis[x] = {"line": -1, "zone": "shared_auth"}
    assert len(apis) == 120

    return subjects, apis, line_subjects, line_apis, shared_auth_apis


def generate_industrial_api_stream(seed: int = 2026, n_total: int = 30000, train_ratio: float = 0.85):
    """
    Generate a chronological synthetic industrial zero-trust API edge stream (~30,000 events).
    Train split (first 85%) contains strictly normal behavior (label=0).
    Test split (last 15%) contains normal behavior (including unseen valid same-line pairs)
    plus injected dynamic zero-trust risk episodes: R01_hijack, R04_workorder_drift,
    R12_rogue_scan, and R13_slow_exfil.
    """
    rng = np.random.default_rng(seed)
    subjects, apis, line_subjects, line_apis, shared_auth_apis = build_industrial_topology()

    n_train = int(round(n_total * train_ratio))
    n_test = n_total - n_train

    role_probs = {
        "gateway": 0.34,
        "operator": 0.36,
        "qa_engineer": 0.18,
        "contractor": 0.12,
    }
    role_zone_weights = {
        "gateway": [("telemetry", 0.88), ("shared_auth", 0.12)],
        "operator": [("telemetry", 0.44), ("workorder", 0.24), ("control", 0.18), ("shared_auth", 0.14)],
        "qa_engineer": [("telemetry", 0.36), ("recipe", 0.36), ("export", 0.18), ("shared_auth", 0.10)],
        "contractor": [("workorder", 0.56), ("telemetry", 0.26), ("shared_auth", 0.18)],
    }

    # For each non-dormant subject, hold out 2 valid same-line APIs in train so that test
    # includes legitimate unseen (u, i) pairs inside the subject's authorized zone.
    heldout_valid_apis = defaultdict(list)
    allowed_train_apis = {}
    for sid, sinfo in subjects.items():
        line = sinfo["line"]
        role = sinfo["role"]
        if sinfo["dormant"]:
            allowed_train_apis[sid] = {"shared_auth": shared_auth_apis[:4]}
            continue
        per_zone = {}
        for zone, _ in role_zone_weights[role]:
            if zone == "shared_auth":
                per_zone[zone] = list(shared_auth_apis)
            else:
                pool = list(line_apis[line][zone])
                if len(pool) >= 4:
                    hold_idx = int(rng.integers(0, len(pool)))
                    held = pool.pop(hold_idx)
                    heldout_valid_apis[sid].append(held)
                per_zone[zone] = pool
        allowed_train_apis[sid] = per_zone

    def sample_normal_edge(is_test: bool):
        line = int(rng.integers(0, 4))
        roles = list(role_probs.keys())
        probs = [role_probs[r] for r in roles]
        role = str(rng.choice(roles, p=probs))
        candidates = [s for s in line_subjects[line][role] if not subjects[s]["dormant"]]
        u = int(rng.choice(candidates))

        if is_test and heldout_valid_apis[u] and rng.random() < 0.15:
            i = int(rng.choice(heldout_valid_apis[u]))
        else:
            zw = role_zone_weights[role]
            zones = [z for z, _ in zw]
            weights = [w for _, w in zw]
            zone = str(rng.choice(zones, p=weights))
            i = int(rng.choice(allowed_train_apis[u][zone]))
        return u, i, "normal"

    events = []
    # Guarantee every node 1..240 appears early in train with normal role-consistent interactions
    for sid, sinfo in subjects.items():
        if sinfo["dormant"]:
            i = int(rng.choice(shared_auth_apis[:4]))
        else:
            first_zone = role_zone_weights[sinfo["role"]][0][0]
            i = int(rng.choice(allowed_train_apis[sid][first_zone]))
        events.append((sid, i, 0, "normal"))

    for aid, ainfo in apis.items():
        if ainfo["line"] == -1:
            u = int(rng.choice(line_subjects[int(rng.integers(0, 4))]["operator"]))
        else:
            line = ainfo["line"]
            zone = ainfo["zone"]
            if zone in ("recipe", "export"):
                u = int(rng.choice(line_subjects[line]["qa_engineer"]))
            elif zone == "workorder":
                u = int(rng.choice([s for s in line_subjects[line]["contractor"] if not subjects[s]["dormant"]]))
            elif zone == "control":
                u = int(rng.choice(line_subjects[line]["operator"]))
            else:
                u = int(rng.choice(line_subjects[line]["gateway"]))
        events.append((u, aid, 0, "normal"))

    while len(events) < n_train:
        u, i, rtype = sample_normal_edge(is_test=False)
        events.append((u, i, 0, rtype))

    # Build test stream with 4 distinct dynamic risk episodes interleaved chronologically
    test_events = [(u, i, 0, rtype) for (u, i, rtype) in (sample_normal_edge(is_test=True) for _ in range(n_test))]

    # Pick specific victim/actor subjects for each risk episode
    r01_actors = [line_subjects[0]["operator"][0], line_subjects[1]["gateway"][0], line_subjects[2]["operator"][1]]
    r04_actors = [line_subjects[1]["contractor"][0], line_subjects[3]["contractor"][1]]
    r12_actors = [s for s, info in subjects.items() if info["dormant"]]  # 4 dormant contractor accounts
    r13_actors = [line_subjects[0]["qa_engineer"][0], line_subjects[2]["qa_engineer"][1]]

    def inject_episode(start_pos: int, end_pos: int, count: int, fn):
        positions = sorted(rng.choice(np.arange(start_pos, end_pos), size=count, replace=False))
        for p in positions:
            u, i, rtype = fn()
            test_events[int(p)] = (u, i, 1, rtype)

    # 1) R01_hijack (~90 events): existing operator/gateway abruptly calls cross-line recipe/control/export
    def gen_r01():
        u = int(rng.choice(r01_actors))
        own_line = subjects[u]["line"]
        target_line = int(rng.choice([l for l in range(4) if l != own_line]))
        zone = str(rng.choice(["recipe", "control", "export"]))
        i = int(rng.choice(line_apis[target_line][zone]))
        return u, i, "R01_hijack"

    inject_episode(180, 1200, 90, gen_r01)

    # 2) R04_workorder_drift (~80 events): maintenance contractor steps outside assigned line & zone
    def gen_r04():
        u = int(rng.choice(r04_actors))
        own_line = subjects[u]["line"]
        target_line = int(rng.choice([l for l in range(4) if l != own_line]))
        zone = str(rng.choice(["control", "recipe", "export"]))
        i = int(rng.choice(line_apis[target_line][zone]))
        return u, i, "R04_workorder_drift"

    inject_episode(1350, 2350, 80, gen_r04)

    # 3) R12_rogue_scan (~90 events): dormant accounts burst-scan diverse APIs across all 4 lines
    scan_pool = [aid for aid, ainfo in apis.items() if ainfo["line"] != -1]

    def gen_r12():
        u = int(rng.choice(r12_actors))
        i = int(rng.choice(scan_pool))
        return u, i, "R12_rogue_scan"

    # Dense burst windows interleaved with concurrent background traffic (crossing multiple batches)
    burst_positions = []
    for start in (2420, 2540, 2660):
        burst_positions.extend(range(start, start + 60, 2))
    for idx_b, p in enumerate(burst_positions):
        u = int(r12_actors[idx_b % len(r12_actors)])
        i = int(scan_pool[(idx_b * 7 + int(rng.integers(0, 5))) % len(scan_pool)])
        test_events[p] = (u, i, 1, "R12_rogue_scan")

    # 4) R13_slow_exfil (~70 events): legitimate QA engineer intermittently pulls cross-line batch exports
    def gen_r13():
        u = int(rng.choice(r13_actors))
        own_line = subjects[u]["line"]
        target_line = int(rng.choice([l for l in range(4) if l != own_line]))
        i = int(rng.choice(line_apis[target_line]["export"]))
        return u, i, "R13_slow_exfil"

    inject_episode(2800, n_test - 40, 70, gen_r13)

    all_events = events + test_events
    assert len(all_events) == n_total

    # Strictly increasing timestamps (in seconds)
    ts = 0.0
    rows = []
    for edge_idx, (u, i, label, rtype) in enumerate(all_events, start=1):
        if rtype == "R12_rogue_scan":
            dt = float(rng.uniform(0.2, 1.5))
        else:
            dt = float(rng.uniform(1.0, 9.0))
        ts += dt
        rows.append(
            {
                "row_id": edge_idx - 1,
                "u": u,
                "i": i,
                "ts": round(ts, 3),
                "label": float(label),
                "idx": edge_idx,
                "risk_type": rtype,
                "subject_line": subjects[u]["line"],
                "subject_role": subjects[u]["role"],
                "api_line": apis[i]["line"],
                "api_zone": apis[i]["zone"],
            }
        )

    IND_DATA_DIR.mkdir(parents=True, exist_ok=True)
    slade_csv = IND_DATA_DIR / "ml_industrial_api_zt.csv"
    details_csv = IND_DATA_DIR / "industrial_api_zt_details.csv"

    with open(slade_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["", "u", "i", "ts", "label", "idx"])
        for r in rows:
            writer.writerow([r["row_id"], r["u"], r["i"], r["ts"], r["label"], r["idx"]])

    with open(details_csv, "w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "idx",
            "u",
            "i",
            "ts",
            "label",
            "risk_type",
            "subject_line",
            "subject_role",
            "api_line",
            "api_zone",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r[k] for k in fieldnames})

    return slade_csv, details_csv, rows


def load_industrial_data(rows, training_ratio: float = 0.85):
    sources = np.array([r["u"] for r in rows], dtype=np.int64)
    destinations = np.array([r["i"] for r in rows], dtype=np.int64)
    timestamps = np.array([r["ts"] for r in rows], dtype=np.float64)
    edge_idxs = np.array([r["idx"] for r in rows], dtype=np.int64)
    labels = np.array([r["label"] for r in rows], dtype=np.float64)
    risk_types = np.array([r["risk_type"] for r in rows], dtype=object)

    test_time = np.quantile(timestamps, training_ratio)
    train_mask = timestamps <= test_time
    test_mask = timestamps > test_time

    full_data = Data(sources, destinations, timestamps, edge_idxs, labels)
    train_data = Data(
        sources[train_mask],
        destinations[train_mask],
        timestamps[train_mask],
        edge_idxs[train_mask],
        labels[train_mask],
    )
    test_data = Data(
        sources[test_mask],
        destinations[test_mask],
        timestamps[test_mask],
        edge_idxs[test_mask],
        labels[test_mask],
    )
    return full_data, train_data, test_data, risk_types[test_mask]


def compute_static_freq_baseline(train_data: Data, test_data: Data) -> np.ndarray:
    """
    Unsupervised static pair-frequency baseline fit strictly on train_data:
    scores each test edge (u, i) by smoothed negative log conditional probability
    -log((count(u, i) + 0.5) / (count(u) + 0.5 * N_apis)), normalized to [0, 1].
    """
    pair_counts = Counter(zip(train_data.sources.tolist(), train_data.destinations.tolist()))
    subj_counts = Counter(train_data.sources.tolist())
    n_unique_dst = max(1, len(set(train_data.destinations.tolist())))

    raw_scores = np.zeros(len(test_data.sources), dtype=np.float64)
    for idx, (u, i) in enumerate(zip(test_data.sources.tolist(), test_data.destinations.tolist())):
        c_ui = pair_counts.get((u, i), 0)
        c_u = subj_counts.get(u, 0)
        prob = (c_ui + 0.5) / (c_u + 0.5 * n_unique_dst)
        raw_scores[idx] = -math.log(prob)

    s_min = float(raw_scores.min())
    s_max = float(raw_scores.max())
    if s_max > s_min:
        return (raw_scores - s_min) / (s_max - s_min)
    return np.zeros_like(raw_scores)


def evaluate_slade_detailed(model: SLADE_TGN, data: Data, batch_size: int, n_neighbors: int, device: torch.device):
    num_instance = len(data.sources)
    comb_scores = np.zeros(num_instance, dtype=np.float64)
    drift_scores = np.zeros(num_instance, dtype=np.float64)
    rec_scores = np.zeros(num_instance, dtype=np.float64)
    num_batch = math.ceil(num_instance / batch_size)

    with torch.no_grad():
        model.eval()
        for k in range(num_batch):
            s_idx = k * batch_size
            e_idx = min(num_instance, s_idx + batch_size)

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

            pos_rec, pos_drift, _, _ = model.compute_anomaly_score(
                sources_batch,
                destinations_batch,
                timestamps_batch,
                src_neighbors_batch,
                dst_neighbors_batch,
                src_neighbors_time_batch,
                dst_neighbors_time_batch,
                n_neighbors,
            )

            rec_np = pos_rec.reshape(-1).cpu().numpy()
            drift_np = pos_drift.reshape(-1).cpu().numpy()
            if np.isnan(rec_np).any() or np.isnan(drift_np).any():
                raise ValueError("NaN detected in SLADE anomaly scores.")

            rec_scores[s_idx:e_idx] = (-rec_np + 1.0) / 2.0
            drift_scores[s_idx:e_idx] = (-drift_np + 1.0) / 2.0
            comb_scores[s_idx:e_idx] = (-drift_np - rec_np + 2.0) / 4.0

    return comb_scores, drift_scores, rec_scores


def score_metrics(labels: np.ndarray, scores: np.ndarray) -> dict:
    return {
        "roc_auc": float(roc_auc_score(labels, scores)),
        "pr_auc": float(average_precision_score(labels, scores)),
        "recall_at_fpr_1pct": compute_recall_at_fpr(labels, scores, 0.01),
        "recall_at_fpr_5pct": compute_recall_at_fpr(labels, scores, 0.05),
    }


def compute_risk_breakdown(labels: np.ndarray, risk_types: np.ndarray, method_scores: dict) -> dict:
    breakdown = {}
    unique_risks = sorted(r for r in set(risk_types.tolist()) if r != "normal")
    for rtype in unique_risks:
        mask = (risk_types == "normal") | (risk_types == rtype)
        sub_labels = (risk_types[mask] == rtype).astype(np.float64)
        entry = {"n_pos": int(sub_labels.sum()), "n_neg": int((sub_labels == 0).sum())}
        for mname, mscores in method_scores.items():
            entry[mname] = score_metrics(sub_labels, mscores[mask])
        breakdown[rtype] = entry
    return breakdown


def main():
    parser = argparse.ArgumentParser(description="Industrial Zero-Trust API Dynamic Edge-Stream SLADE Validation")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--n_runs", type=int, default=3)
    parser.add_argument("--n_epoch", type=int, default=10)
    parser.add_argument("--bs", type=int, default=100)
    parser.add_argument("--n_degree", type=int, default=20)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--srf", type=float, default=1.0)
    parser.add_argument("--drf", type=float, default=1.0)
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()

    slade_csv, details_csv, rows = generate_industrial_api_stream(seed=args.seed)
    full_data, train_data, test_data, test_risk_types = load_industrial_data(rows, training_ratio=0.85)

    max_idx = int(max(full_data.unique_nodes))
    assert max_idx == full_data.n_unique_nodes == 240, (
        f"Expected contiguous 1..240 nodes, got max_idx={max_idx}, unique={full_data.n_unique_nodes}"
    )

    device_str = f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_str)
    device_name = torch.cuda.get_device_name(args.gpu) if device.type == "cuda" else "cpu"
    print(f"Using device: {device_str} ({device_name})", flush=True)
    print(
        f"Dataset generated: {slade_csv} | edges={full_data.n_interactions}, "
        f"nodes={full_data.n_unique_nodes}, train={len(train_data.sources)} (pos={int(train_data.labels.sum())}), "
        f"test={len(test_data.sources)} (pos={int(test_data.labels.sum())})",
        flush=True,
    )

    train_ngh_finder = get_neighbor_finder(train_data, uniform=False, max_node_idx=max_idx)
    full_ngh_finder = get_neighbor_finder(full_data, uniform=False, max_node_idx=max_idx)
    src_neighbors, _, src_neighbors_time = train_ngh_finder.get_temporal_neighbor_tqdm(
        train_data.sources, train_data.timestamps, args.n_degree
    )
    dst_neighbors, _, dst_neighbors_time = train_ngh_finder.get_temporal_neighbor_tqdm(
        train_data.destinations, train_data.timestamps, args.n_degree
    )

    train_data_sources = torch.from_numpy(train_data.sources).long().to(device)
    train_data_destinations = torch.from_numpy(train_data.destinations).long().to(device)
    train_data_timestamps = torch.from_numpy(train_data.timestamps).float().to(device)
    train_data_src_neighbors = torch.from_numpy(src_neighbors).long().to(device)
    train_data_dst_neighbors = torch.from_numpy(dst_neighbors).long().to(device)
    train_data_src_neighbors_time = torch.from_numpy(src_neighbors_time).long().to(device)
    train_data_dst_neighbors_time = torch.from_numpy(dst_neighbors_time).long().to(device)
    negative_train_nodes = (
        torch.from_numpy(np.array(list(set(train_data.destinations) | set(train_data.sources)))).long().to(device)
    )

    static_scores = compute_static_freq_baseline(train_data, test_data)
    static_overall = score_metrics(test_data.labels, static_scores)

    run_records = []
    run_comb_scores = []
    run_drift_scores = []
    run_rec_scores = []

    num_instance = len(train_data.sources)
    num_batch = math.ceil(num_instance / args.bs)
    n_test = len(test_data.sources)

    for run_idx in range(args.n_runs):
        run_seed = args.seed + run_idx
        set_seed(run_seed)

        model = SLADE_TGN(
            neighbor_finder=train_ngh_finder,
            n_nodes=full_data.n_unique_nodes,
            n_edges=full_data.n_interactions,
            device=device,
            n_layers=1,
            n_heads=2,
            dropout=0.1,
            message_dimension=128,
            memory_dimension=256,
            n_neighbors=args.n_degree,
            memory_agg_type="TGAT",
            negative_memory_type="train",
            message_updater="mlp",
            memory_updater="gru",
            src_reg_factor=args.srf,
            dst_reg_factor=args.drf,
        ).to(device)

        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=0.0001)
        scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.8)

        epoch_train_times = []
        epoch_infer_times = []
        comb_scores = drift_scores = rec_scores = None
        intra_line_cos_sim = 0.0
        inter_line_cos_sim = 0.0

        for epoch in range(args.n_epoch):
            model.memory.__init_memory__()
            model.set_neighbor_finder(train_ngh_finder)
            m_loss = []
            t0 = time.time()
            for k in range(num_batch):
                optimizer.zero_grad()
                s_idx = k * args.bs
                e_idx = min(num_instance, s_idx + args.bs)
                model.train()
                _, _, _, _, contrastive_loss = model.compute_node_diff_score(
                    train_data_sources[s_idx:e_idx],
                    train_data_destinations[s_idx:e_idx],
                    train_data_timestamps[s_idx:e_idx],
                    train_data_src_neighbors[s_idx:e_idx],
                    train_data_dst_neighbors[s_idx:e_idx],
                    train_data_src_neighbors_time[s_idx:e_idx],
                    train_data_dst_neighbors_time[s_idx:e_idx],
                    args.n_degree,
                    negative_train_nodes,
                )
                contrastive_loss.backward()
                optimizer.step()
                m_loss.append(float(contrastive_loss.item()))
                model.memory.detach_memory()
            t1 = time.time()
            epoch_train_times.append(t1 - t0)
            scheduler.step()

            if epoch == args.n_epoch - 1:
                with torch.no_grad():
                    subj_mem = torch.nn.functional.normalize(model.memory.memory[1:121], dim=1)
                    sim_mat = (subj_mem @ subj_mem.T).cpu().numpy()
                    intra_line_cos_sim = float(
                        np.mean([sim_mat[l * 30 : (l + 1) * 30, l * 30 : (l + 1) * 30].mean() for l in range(4)])
                    )
                    inter_line_cos_sim = float(
                        np.mean(
                            [
                                sim_mat[l1 * 30 : (l1 + 1) * 30, l2 * 30 : (l2 + 1) * 30].mean()
                                for l1 in range(4)
                                for l2 in range(4)
                                if l1 != l2
                            ]
                        )
                    )

            model.set_neighbor_finder(full_ngh_finder)
            if device.type == "cuda":
                torch.cuda.synchronize()
            inf0 = time.time()
            comb_scores, drift_scores, rec_scores = evaluate_slade_detailed(
                model, test_data, args.bs, args.n_degree, device
            )
            if device.type == "cuda":
                torch.cuda.synchronize()
            inf1 = time.time()
            epoch_infer_times.append(inf1 - inf0)

            ep_m = score_metrics(test_data.labels, comb_scores)
            print(
                f"  [industrial_api_zt][run={run_idx} seed={run_seed}][epoch {epoch}/{args.n_epoch-1}] "
                f"mloss={sum(m_loss)/len(m_loss):.4f} roc_auc={ep_m['roc_auc']:.4f} "
                f"pr_auc={ep_m['pr_auc']:.4f} r@1%fpr={ep_m['recall_at_fpr_1pct']:.4f}",
                flush=True,
            )

        run_comb_scores.append(comb_scores)
        run_drift_scores.append(drift_scores)
        run_rec_scores.append(rec_scores)

        slade_m = score_metrics(test_data.labels, comb_scores)
        drift_m = score_metrics(test_data.labels, drift_scores)
        rec_m = score_metrics(test_data.labels, rec_scores)
        mean_infer = float(np.mean(epoch_infer_times))

        run_records.append(
            {
                "run_idx": run_idx,
                "seed": run_seed,
                "intra_line_cos_sim": intra_line_cos_sim,
                "inter_line_cos_sim": inter_line_cos_sim,
                "slade": slade_m,
                "drift_only": drift_m,
                "rec_only": rec_m,
                "epoch_train_time_mean_s": float(np.mean(epoch_train_times)),
                "inference_time_mean_s": mean_infer,
                "inference_ms_per_edge": float((mean_infer * 1000.0) / n_test),
                "inference_rps": float(n_test / mean_infer) if mean_infer > 0 else 0.0,
                "per_risk": compute_risk_breakdown(
                    test_data.labels,
                    test_risk_types,
                    {
                        "slade": comb_scores,
                        "drift_only": drift_scores,
                        "rec_only": rec_scores,
                        "static_freq": static_scores,
                    },
                ),
            }
        )

    def agg_method(method_key: str) -> dict:
        out = {}
        for metric in ["roc_auc", "pr_auc", "recall_at_fpr_1pct", "recall_at_fpr_5pct"]:
            vals = [r[method_key][metric] for r in run_records]
            out[f"{metric}_mean"] = float(np.mean(vals))
            out[f"{metric}_std"] = float(np.std(vals))
        return out

    risk_names = sorted(r for r in set(test_risk_types.tolist()) if r != "normal")
    per_risk_summary = {}
    for rtype in risk_names:
        per_risk_summary[rtype] = {
            "n_pos": run_records[0]["per_risk"][rtype]["n_pos"],
            "n_neg": run_records[0]["per_risk"][rtype]["n_neg"],
        }
        for mname in ["slade", "drift_only", "rec_only", "static_freq"]:
            m_agg = {}
            for metric in ["roc_auc", "pr_auc", "recall_at_fpr_1pct", "recall_at_fpr_5pct"]:
                vals = [r["per_risk"][rtype][mname][metric] for r in run_records]
                m_agg[f"{metric}_mean"] = float(np.mean(vals))
                m_agg[f"{metric}_std"] = float(np.std(vals))
            per_risk_summary[rtype][mname] = m_agg

    PREDS_DIR.mkdir(parents=True, exist_ok=True)
    pred_path = PREDS_DIR / "industrial_api_zt_slade.npz"
    np.savez_compressed(
        pred_path,
        scores=run_comb_scores[-1],
        drift_scores=run_drift_scores[-1],
        rec_scores=run_rec_scores[-1],
        static_scores=static_scores,
        labels=test_data.labels,
        risk_types=test_risk_types.astype(str),
        timestamps=test_data.timestamps,
    )

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    result_path = OUTPUTS_DIR / "industrial_api_slade_results.json"
    summary_payload = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "note": "Deterministic synthetic simulation of a 4-line zero-trust industrial API edge stream (seed=2026). No anomaly labels used during SLADE training.",
        "device": device_name,
        "hyperparams": {
            "lr": args.lr,
            "srf": args.srf,
            "drf": args.drf,
            "bs": args.bs,
            "n_epoch": args.n_epoch,
        },
        "memory_manifold": {
            "intra_line_cos_sim_mean": float(np.mean([r["intra_line_cos_sim"] for r in run_records])),
            "inter_line_cos_sim_mean": float(np.mean([r["inter_line_cos_sim"] for r in run_records])),
        },
        "dataset": {
            "name": "industrial_api_zt (synthetic)",
            "slade_csv": str(slade_csv),
            "details_csv": str(details_csv),
            "n_nodes": int(full_data.n_unique_nodes),
            "max_node_idx": max_idx,
            "n_edges": int(full_data.n_interactions),
            "n_train_edges": int(len(train_data.sources)),
            "n_train_pos": int(train_data.labels.sum()),
            "n_test_edges": int(len(test_data.sources)),
            "n_test_pos": int(test_data.labels.sum()),
            "risk_counts_test": {r: int((test_risk_types == r).sum()) for r in sorted(set(test_risk_types.tolist()))},
        },
        "overall": {
            "slade": agg_method("slade"),
            "drift_only": agg_method("drift_only"),
            "rec_only": agg_method("rec_only"),
            "static_freq": {f"{k}_mean": v for k, v in static_overall.items()},
        },
        "latency": {
            "epoch_train_time_mean_s": float(np.mean([r["epoch_train_time_mean_s"] for r in run_records])),
            "inference_time_mean_s": float(np.mean([r["inference_time_mean_s"] for r in run_records])),
            "inference_ms_per_edge": float(np.mean([r["inference_ms_per_edge"] for r in run_records])),
            "inference_rps": float(np.mean([r["inference_rps"] for r in run_records])),
        },
        "per_risk_type": per_risk_summary,
        "pred_file": str(pred_path),
        "runs": run_records,
    }
    result_path.write_text(json.dumps(summary_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== Industrial Zero-Trust API Dynamic Edge-Stream Summary ===", flush=True)
    for m in ["slade", "drift_only", "rec_only", "static_freq"]:
        om = summary_payload["overall"][m]
        print(
            f"  {m:12s} | ROC-AUC={om['roc_auc_mean']:.4f} | PR-AUC={om['pr_auc_mean']:.4f} | "
            f"R@1%FPR={om['recall_at_fpr_1pct_mean']:.4f} | R@5%FPR={om['recall_at_fpr_5pct_mean']:.4f}",
            flush=True,
        )
    print("\n--- Per-Risk Breakdown (ROC-AUC / PR-AUC) ---", flush=True)
    for rtype, rdata in per_risk_summary.items():
        print(
            f"  {rtype:20s} (n={rdata['n_pos']:3d}): "
            f"SLADE={rdata['slade']['roc_auc_mean']:.4f}/{rdata['slade']['pr_auc_mean']:.4f} | "
            f"Drift={rdata['drift_only']['roc_auc_mean']:.4f}/{rdata['drift_only']['pr_auc_mean']:.4f} | "
            f"Rec={rdata['rec_only']['roc_auc_mean']:.4f}/{rdata['rec_only']['pr_auc_mean']:.4f} | "
            f"Static={rdata['static_freq']['roc_auc_mean']:.4f}/{rdata['static_freq']['pr_auc_mean']:.4f}",
            flush=True,
        )
    print(f"\nSaved results to {result_path}", flush=True)


if __name__ == "__main__":
    main()
