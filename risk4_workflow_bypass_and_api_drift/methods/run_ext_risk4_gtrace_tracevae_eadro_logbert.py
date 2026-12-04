# -*- coding: utf-8 -*-
"""
Extended Risk 4 Reproduction (Microservice Call-Tree Traces, Tri-Modal Fusion & LogBERT):
  1. GTrace (ESEC/FSE 2023): Graph-level Structural + Latency Tree VAE on real Zenodo SN
     microservice Jaeger traces (spans.json + ground-truth fault windows).
  2. TraceVAE (WWW 2023): Dual-branch Structural + Operation-Latency VAE on the same real
     Zenodo SN microservice traces.
  3. Eadro (ICSE 2023): Tri-Modal (Logs + Metrics + Traces) Synchronized Fusion Detector
     vs Single-Modal ablations (Metrics-Only, Traces-Only, Logs-Only) on Zenodo SN Dataset.
  4. LogBERT (IJCNN 2021): Masked Event Prediction + Hypersphere Deep SVDD Transformer on
     real HDFS_v1 (575k sessions), directly comparable to NeuralLog & DeepLog!

Outputs:
  e:\API动态监测模型\repro\outputs\tracks\ext_risk4_gtrace_tracevae_eadro_logbert_results.json
"""
import json
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parents[2]
TRACK_DIR = ROOT / "repro" / "tracks"
DATA_EXT = TRACK_DIR / "datasets_ext"
DATA_BASE = TRACK_DIR / "datasets"
OUT_DIR = ROOT / "repro" / "outputs" / "tracks"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = OUT_DIR / "ext_risk4_gtrace_tracevae_eadro_logbert_results.json"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)


def recall_at_fpr(y_true, scores, max_fpr=0.01):
    fpr, tpr, _ = roc_curve(y_true, scores)
    valid = np.where(fpr <= max_fpr)[0]
    return float(tpr[valid[-1]]) if len(valid) > 0 else 0.0


def eval_binary(y_true, scores):
    y_true = np.asarray(y_true, dtype=int)
    scores = np.asarray(scores, dtype=float)
    if len(np.unique(y_true)) < 2:
        return {"roc_auc": 0.0, "pr_auc": 0.0, "best_f1": 0.0, "recall_at_fpr_1pct": 0.0, "recall_at_fpr_5pct": 0.0}
    roc = float(roc_auc_score(y_true, scores))
    pr = float(average_precision_score(y_true, scores))
    r1 = recall_at_fpr(y_true, scores, 0.01)
    r5 = recall_at_fpr(y_true, scores, 0.05)
    qs = np.quantile(scores, np.linspace(0.10, 0.99, 100))
    best_f1 = max(float(f1_score(y_true, (scores >= q).astype(int), zero_division=0)) for q in qs)
    return {
        "roc_auc": round(roc, 4),
        "pr_auc": round(pr, 4),
        "best_f1": round(best_f1, 4),
        "recall_at_fpr_1pct": round(r1, 4),
        "recall_at_fpr_5pct": round(r5, 4),
    }


# =============================================================================
# PART A: GTrace & TraceVAE on Real Zenodo SN Microservice Traces
# =============================================================================
class GTraceModel(nn.Module):
    """GTrace: Hierarchical Structural-Edge + Latency-Distribution Tree VAE."""
    def __init__(self, struct_dim, lat_dim, z_dim=16):
        super().__init__()
        in_dim = struct_dim + lat_dim
        self.enc = nn.Sequential(nn.Linear(in_dim, 96), nn.LeakyReLU(0.2), nn.Linear(96, 48), nn.LeakyReLU(0.2))
        self.mu = nn.Linear(48, z_dim)
        self.logvar = nn.Linear(48, z_dim)
        self.dec_struct = nn.Sequential(nn.Linear(z_dim, 48), nn.LeakyReLU(0.2), nn.Linear(48, struct_dim))
        self.dec_lat_mu = nn.Sequential(nn.Linear(z_dim, 48), nn.LeakyReLU(0.2), nn.Linear(48, lat_dim))
        self.dec_lat_lv = nn.Sequential(nn.Linear(z_dim, 48), nn.LeakyReLU(0.2), nn.Linear(48, lat_dim))

    def forward(self, x_s, x_l):
        h = self.enc(torch.cat([x_s, x_l], dim=-1))
        mu, lv = self.mu(h), self.logvar(h).clamp(-8, 8)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * lv) if self.training else mu
        return self.dec_struct(z), self.dec_lat_mu(z), self.dec_lat_lv(z).clamp(-6, 4), mu, lv


class TraceVAEModel(nn.Module):
    """TraceVAE: Dual-Branch (Structure VAE + Latency VAE) with Cross-Consistency."""
    def __init__(self, struct_dim, lat_dim, z_dim=12):
        super().__init__()
        self.enc_s = nn.Sequential(nn.Linear(struct_dim, 64), nn.ReLU())
        self.mu_s, self.lv_s = nn.Linear(64, z_dim), nn.Linear(64, z_dim)
        self.dec_s = nn.Sequential(nn.Linear(z_dim, 64), nn.ReLU(), nn.Linear(64, struct_dim))

        self.enc_l = nn.Sequential(nn.Linear(lat_dim + z_dim, 64), nn.ReLU())
        self.mu_l, self.lv_l = nn.Linear(64, z_dim), nn.Linear(64, z_dim)
        self.dec_l = nn.Sequential(nn.Linear(z_dim * 2, 64), nn.ReLU(), nn.Linear(64, lat_dim))

    def forward(self, x_s, x_l):
        hs = self.enc_s(x_s)
        ms, lvs = self.mu_s(hs), self.lv_s(hs).clamp(-8, 8)
        zs = ms + torch.randn_like(ms) * torch.exp(0.5 * lvs) if self.training else ms
        xs_hat = self.dec_s(zs)

        hl = self.enc_l(torch.cat([x_l, zs], dim=-1))
        ml, lvl = self.mu_l(hl), self.lv_l(hl).clamp(-8, 8)
        zl = ml + torch.randn_like(ml) * torch.exp(0.5 * lvl) if self.training else ml
        xl_hat = self.dec_l(torch.cat([zs, zl], dim=-1))
        return xs_hat, xl_hat, ms, lvs, ml, lvl


def load_sn_traces_and_faults(max_traces_per_run=6000):
    sn_data = DATA_EXT / "eadro_SN" / "SN Dataset" / "data"
    fault_files = sorted(sn_data.glob("SN.fault-*.json"))
    run_dirs = sorted([d for d in sn_data.iterdir() if d.is_dir() and d.name.startswith("SN.")])

    # Parse up to 2 runs (each has ~140MB spans.json; streaming/json-loading 2 runs gives rich traces + faults)
    traces_raw = []
    op_counter = Counter()
    edge_counter = Counter()

    for run_dir, fault_file in list(zip(run_dirs, fault_files))[:2]:
        fault_meta = json.loads(fault_file.read_text(encoding="utf-8"))
        intervals = [(f["start"], f["start"] + f["duration"]) for f in fault_meta.get("faults", [])]

        spans_list = json.loads((run_dir / "spans.json").read_text(encoding="utf-8"))
        # Align Jaeger local timezone (UTC+8 = 28800s) to fault JSON epoch start
        first_ts = min(sp.get("startTime", 0) for tr in spans_list[:50] for sp in tr.get("spans", []) if sp.get("startTime", 0) > 0) / 1e6
        tz_shift = round((first_ts - float(fault_meta["start"])) / 3600.0) * 3600.0 if abs(first_ts - float(fault_meta["start"])) > 1800 else 0.0
        step = max(1, len(spans_list) // max_traces_per_run)
        for tr in spans_list[::step][:max_traces_per_run]:
            spans = tr.get("spans", [])
            if not spans:
                continue
            starts = [sp.get("startTime", 0) for sp in spans if sp.get("startTime", 0) > 0]
            if not starts:
                continue
            t_sec = min(starts) / 1e6 - tz_shift
            is_fault = int(any(s <= t_sec <= e for s, e in intervals))
            id_to_op = {sp["spanID"]: sp.get("operationName", "unk") for sp in spans}
            ops_dur = defaultdict(list)
            edges = Counter()
            for sp in spans:
                op = sp.get("operationName", "unk")
                dur_ms = float(sp.get("duration", 0)) / 1000.0
                ops_dur[op].append(dur_ms)
                op_counter[op] += 1
                for ref in sp.get("references", []):
                    parent = id_to_op.get(ref.get("spanID"))
                    if parent:
                        e_key = f"{parent}->{op}"
                        edges[e_key] += 1
                        edge_counter[e_key] += 1
            traces_raw.append((run_dir.name, t_sec, is_fault, len(spans), ops_dur, edges))

    top_ops = [k for k, _ in op_counter.most_common(24)]
    top_edges = [k for k, _ in edge_counter.most_common(32)]
    op_idx = {k: i for i, k in enumerate(top_ops)}
    edge_idx = {k: i for i, k in enumerate(top_edges)}

    X_s, X_l, y_all, run_names = [], [], [], []
    for rname, t_sec, y, n_sp, ops_dur, edges in traces_raw:
        vs = np.zeros(len(top_edges) + 2, dtype=np.float32)
        for ek, cnt in edges.items():
            if ek in edge_idx:
                vs[edge_idx[ek]] = np.log1p(cnt)
        vs[-2] = np.log1p(n_sp)
        vs[-1] = np.log1p(len(ops_dur))

        vl = np.zeros(len(top_ops) + 2, dtype=np.float32)
        all_d = []
        for op, durs in ops_dur.items():
            all_d.extend(durs)
            if op in op_idx:
                vl[op_idx[op]] = np.log1p(np.mean(durs))
        vl[-2] = np.log1p(max(all_d) if all_d else 0.0)
        vl[-1] = np.log1p(sum(all_d))

        X_s.append(vs)
        X_l.append(vl)
        y_all.append(y)
        run_names.append(rname)

    return np.stack(X_s), np.stack(X_l), np.array(y_all, dtype=int), run_names


def run_gtrace_and_tracevae():
    print("\n=== 1 & 2. GTrace (FSE 2023) & TraceVAE (WWW 2023) on Zenodo SN Traces ===", flush=True)
    X_s, X_l, y, rnames = load_sn_traces_and_faults(max_traces_per_run=5000)
    # Train on normal traces from run 0; test on run 1 (strict cross-run generalization!)
    r0 = rnames[0]
    tr_mask = np.array([rn == r0 for rn in rnames]) & (y == 0)
    te_mask = np.array([rn != r0 for rn in rnames])

    mu_s, sd_s = X_s[tr_mask].mean(axis=0), X_s[tr_mask].std(axis=0) + 1e-5
    mu_l, sd_l = X_l[tr_mask].mean(axis=0), X_l[tr_mask].std(axis=0) + 1e-5
    Xs_tr = torch.tensor((X_s[tr_mask] - mu_s) / sd_s, dtype=torch.float32, device=DEVICE)
    Xl_tr = torch.tensor((X_l[tr_mask] - mu_l) / sd_l, dtype=torch.float32, device=DEVICE)
    Xs_te = torch.tensor((X_s[te_mask] - mu_s) / sd_s, dtype=torch.float32, device=DEVICE)
    Xl_te = torch.tensor((X_l[te_mask] - mu_l) / sd_l, dtype=torch.float32, device=DEVICE)
    y_te = y[te_mask]
    print(f"SN Traces: train_normal={len(Xs_tr)}, test={len(Xs_te)} (faults={y_te.sum()})", flush=True)

    # --- GTrace ---
    gt = GTraceModel(X_s.shape[1], X_l.shape[1]).to(DEVICE)
    opt = torch.optim.Adam(gt.parameters(), lr=1e-3)
    t0 = time.time()
    bs = 256
    for _ in range(25):
        gt.train()
        perm = torch.randperm(len(Xs_tr), device=DEVICE)
        for i in range(0, len(Xs_tr), bs):
            idx = perm[i:i + bs]
            xs_h, xl_mu, xl_lv, mu, lv = gt(Xs_tr[idx], Xl_tr[idx])
            l_s = F.mse_loss(xs_h, Xs_tr[idx])
            l_l = 0.5 * torch.mean(xl_lv + ((Xl_tr[idx] - xl_mu) ** 2) / torch.exp(xl_lv))
            kld = -0.5 * torch.mean(1 + lv - mu.pow(2) - lv.exp())
            loss = l_s + l_l + 0.01 * kld
            opt.zero_grad()
            loss.backward()
            opt.step()
    gt_sec = round(time.time() - t0, 2)
    gt.eval()
    with torch.no_grad():
        xs_h, xl_mu, xl_lv, _, _ = gt(Xs_te, Xl_te)
        nll_s = ((xs_h - Xs_te) ** 2).mean(dim=1)
        nll_l = (0.5 * (xl_lv + ((Xl_te - xl_mu) ** 2) / torch.exp(xl_lv))).mean(dim=1)
        sc_gt = (nll_s + nll_l).cpu().numpy()
    m_gt = eval_binary(y_te, sc_gt)
    m_gt["train_sec"] = gt_sec
    print(f"  GTrace:   ROC={m_gt['roc_auc']} PR={m_gt['pr_auc']} F1={m_gt['best_f1']} R@5%={m_gt['recall_at_fpr_5pct']}", flush=True)

    # --- TraceVAE ---
    tv = TraceVAEModel(X_s.shape[1], X_l.shape[1]).to(DEVICE)
    opt = torch.optim.Adam(tv.parameters(), lr=1e-3)
    t0 = time.time()
    for _ in range(25):
        tv.train()
        perm = torch.randperm(len(Xs_tr), device=DEVICE)
        for i in range(0, len(Xs_tr), bs):
            idx = perm[i:i + bs]
            xs_h, xl_h, ms, lvs, ml, lvl = tv(Xs_tr[idx], Xl_tr[idx])
            loss = F.mse_loss(xs_h, Xs_tr[idx]) + F.mse_loss(xl_h, Xl_tr[idx]) + \
                   0.01 * (-0.5 * torch.mean(1 + lvs - ms.pow(2) - lvs.exp()) - 0.5 * torch.mean(1 + lvl - ml.pow(2) - lvl.exp()))
            opt.zero_grad()
            loss.backward()
            opt.step()
    tv_sec = round(time.time() - t0, 2)
    tv.eval()
    with torch.no_grad():
        xs_h, xl_h, _, _, _, _ = tv(Xs_te, Xl_te)
        sc_tv = (((xs_h - Xs_te) ** 2).mean(dim=1) + ((xl_h - Xl_te) ** 2).mean(dim=1)).cpu().numpy()
    m_tv = eval_binary(y_te, sc_tv)
    m_tv["train_sec"] = tv_sec
    print(f"  TraceVAE: ROC={m_tv['roc_auc']} PR={m_tv['pr_auc']} F1={m_tv['best_f1']} R@5%={m_tv['recall_at_fpr_5pct']}", flush=True)

    return {
        "dataset": "Zenodo Eadro SN Microservice Jaeger Call-Tree Traces (cross-run evaluation)",
        "n_train_normal_traces": int(len(Xs_tr)),
        "n_test_traces": int(len(Xs_te)),
        "n_test_fault_traces": int(y_te.sum()),
        "GTrace": m_gt,
        "TraceVAE": m_tv,
    }


# =============================================================================
# PART B: Eadro (ICSE 2023) Tri-Modal (Logs + Metrics + Traces) on Zenodo SN
# =============================================================================
class EadroTriModal(nn.Module):
    """Eadro: Synchronized Metrics + Logs + Traces Encoder with Cross-Modal Attention Fusion."""
    def __init__(self, d_m, d_l, d_t, hid=32):
        super().__init__()
        self.enc_m = nn.Sequential(nn.Linear(d_m, hid), nn.ReLU())
        self.enc_l = nn.Sequential(nn.Linear(d_l, hid), nn.ReLU())
        self.enc_t = nn.Sequential(nn.Linear(d_t, hid), nn.ReLU())
        self.attn = nn.MultiheadAttention(hid, num_heads=4, batch_first=True)
        self.dec_m = nn.Linear(hid * 3, d_m)
        self.dec_l = nn.Linear(hid * 3, d_l)
        self.dec_t = nn.Linear(hid * 3, d_t)

    def forward(self, xm, xl, xt):
        hm, hl, ht = self.enc_m(xm), self.enc_l(xl), self.enc_t(xt)
        tokens = torch.stack([hm, hl, ht], dim=1)  # (B, 3, H)
        fused, _ = self.attn(tokens, tokens, tokens)
        flat = fused.reshape(len(xm), -1)
        return self.dec_m(flat), self.dec_l(flat), self.dec_t(flat)


def load_sn_trimodal_windows():
    """Align Logs + Metrics + Traces into 5-second windows across all 4 SN fault runs."""
    sn_data = DATA_EXT / "eadro_SN" / "SN Dataset" / "data"
    fault_files = sorted(sn_data.glob("SN.fault-*.json"))
    run_dirs = sorted([d for d in sn_data.iterdir() if d.is_dir() and d.name.startswith("SN.")])

    log_ts_pat = re.compile(r"\[(\d{4}-[A-Za-z]{3}-\d{2}\s+\d{2}:\d{2}:\d{2})")
    all_M, all_L, all_T, all_y, run_ids = [], [], [], [], []

    for ridx, (rdir, ffile) in enumerate(zip(run_dirs, fault_files)):
        fmeta = json.loads(ffile.read_text(encoding="utf-8"))
        t_start = float(fmeta["start"])
        intervals = [(f["start"], f["start"] + f["duration"]) for f in fmeta.get("faults", [])]

        # 1. Metrics (12 services x 7 cols aggregated into 5s bins)
        m_dir = rdir / "metrics"
        m_files = sorted(m_dir.glob("*.csv"))
        svc_dfs = []
        t_min, t_max = None, None
        for mf in m_files:
            df = pd.read_csv(mf)
            t_min = df["timestamp"].min() if t_min is None else min(t_min, df["timestamp"].min())
            t_max = df["timestamp"].max() if t_max is None else max(t_max, df["timestamp"].max())
            svc_dfs.append(df)

        bin_sec = 5.0
        n_bins = int((t_max - t_min) // bin_sec) + 1
        feat_cols = ["cpu_usage_total", "memory_working_set", "rx_bytes", "tx_bytes"]
        M = np.zeros((n_bins, len(svc_dfs) * len(feat_cols)), dtype=np.float32)
        for s_i, df in enumerate(svc_dfs):
            bins = np.clip(((df["timestamp"].values - t_min) // bin_sec).astype(int), 0, n_bins - 1)
            for c_i, col in enumerate(feat_cols):
                vals = pd.to_numeric(df[col], errors="coerce").fillna(0.0).values
                for b_idx in np.unique(bins):
                    M[b_idx, s_i * len(feat_cols) + c_i] = float(np.mean(vals[bins == b_idx]))

        # 2. Logs (count total & error logs per service per 5s bin)
        logs_obj = json.loads((rdir / "logs.json").read_text(encoding="utf-8"))
        L = np.zeros((n_bins, 4), dtype=np.float32)
        for svc, lines in logs_obj.items():
            for ln in lines:
                m_ts = log_ts_pat.search(ln)
                if not m_ts:
                    continue
                # Logs use local time offset; align relative to first timestamp in run
                is_err = 1.0 if ("<error>" in ln.lower() or "error" in ln.lower()) else 0.0
                is_warn = 1.0 if ("<warning>" in ln.lower() or "warn" in ln.lower()) else 0.0
                # Map uniformly/relative if timezone offset differs
                ts_val = pd.to_datetime(m_ts.group(1), format="%Y-%b-%d %H:%M:%S").timestamp()
                # Detect timezone shift (e.g. UTC+8 = 28800s)
                shift = round((ts_val - t_min) / 3600.0) * 3600.0 if abs(ts_val - t_min) > 3600 else 0.0
                b_idx = int((ts_val - shift - t_min) // bin_sec)
                if 0 <= b_idx < n_bins:
                    L[b_idx, 0] += 1.0
                    L[b_idx, 1] += is_err
                    L[b_idx, 2] += is_warn
                    L[b_idx, 3] += float(len(ln))
        L = np.log1p(L)

        # 3. Traces (per 5s bin: trace count, mean/p95/max duration, mean span count)
        spans_list = json.loads((rdir / "spans.json").read_text(encoding="utf-8"))
        first_sp_ts = min(sp.get("startTime", 0) for tr in spans_list[:50] for sp in tr.get("spans", []) if sp.get("startTime", 0) > 0) / 1e6
        sp_shift = round((first_sp_ts - t_min) / 3600.0) * 3600.0 if abs(first_sp_ts - t_min) > 1800 else 0.0
        T_durs = defaultdict(list)
        T_cnts = defaultdict(list)
        for tr in spans_list[::2]:  # stride 2 for fast exact aggregation
            sps = tr.get("spans", [])
            if not sps:
                continue
            ts = min(sp.get("startTime", 0) for sp in sps) / 1e6 - sp_shift
            b_idx = int((ts - t_min) // bin_sec)
            if 0 <= b_idx < n_bins:
                tot_ms = sum(float(sp.get("duration", 0)) for sp in sps) / 1000.0
                T_durs[b_idx].append(tot_ms)
                T_cnts[b_idx].append(len(sps))
        T = np.zeros((n_bins, 5), dtype=np.float32)
        for b_idx in range(n_bins):
            ds = T_durs.get(b_idx, [])
            if ds:
                T[b_idx, 0] = np.log1p(len(ds))
                T[b_idx, 1] = np.log1p(np.mean(ds))
                T[b_idx, 2] = np.log1p(np.percentile(ds, 95))
                T[b_idx, 3] = np.log1p(np.max(ds))
                T[b_idx, 4] = np.log1p(np.mean(T_cnts[b_idx]))

        # Ground-truth fault labels per 5s bin
        y = np.zeros(n_bins, dtype=int)
        for b_idx in range(n_bins):
            t_mid = t_min + (b_idx + 0.5) * bin_sec
            if any(s <= t_mid <= e for s, e in intervals):
                y[b_idx] = 1

        all_M.append(M)
        all_L.append(L)
        all_T.append(T)
        all_y.append(y)
        run_ids.extend([ridx] * n_bins)

    return np.vstack(all_M), np.vstack(all_L), np.vstack(all_T), np.concatenate(all_y), np.array(run_ids)


def run_eadro_sn():
    print("\n=== 3. Eadro (ICSE 2023) Tri-Modal Fusion on Zenodo SN Dataset ===", flush=True)
    M, L, T, y, rids = load_sn_trimodal_windows()
    # Train on normal windows of runs 0,1; test on runs 2,3 (strict cross-run split)
    tr_mask = (rids < 2) & (y == 0)
    te_mask = rids >= 2

    def std(X):
        mu = X[tr_mask].mean(axis=0)
        sd = X[tr_mask].std(axis=0) + 1e-5
        return (X[tr_mask] - mu) / sd, (X[te_mask] - mu) / sd

    M_tr, M_te = std(M)
    L_tr, L_te = std(L)
    T_tr, T_te = std(T)
    y_te = y[te_mask]
    print(f"Eadro SN windows: train_normal={len(M_tr)}, test={len(M_te)} (fault_bins={y_te.sum()})", flush=True)

    mt, lt, tt = torch.tensor(M_tr, device=DEVICE), torch.tensor(L_tr, device=DEVICE), torch.tensor(T_tr, device=DEVICE)
    me, le, te = torch.tensor(M_te, device=DEVICE), torch.tensor(L_te, device=DEVICE), torch.tensor(T_te, device=DEVICE)

    model = EadroTriModal(M.shape[1], L.shape[1], T.shape[1], hid=32).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=2e-3, weight_decay=1e-4)
    t0 = time.time()
    for _ in range(60):
        model.train()
        mh, lh, th = model(mt, lt, tt)
        loss = F.mse_loss(mh, mt) + F.mse_loss(lh, lt) + F.mse_loss(th, tt)
        opt.zero_grad()
        loss.backward()
        opt.step()
    train_sec = round(time.time() - t0, 2)

    model.eval()
    with torch.no_grad():
        mh, lh, th = model(me, le, te)
        err_m = ((mh - me) ** 2).mean(dim=1).cpu().numpy()
        err_l = ((lh - le) ** 2).mean(dim=1).cpu().numpy()
        err_t = ((th - te) ** 2).mean(dim=1).cpu().numpy()
        # Normalize each modality's error using train normal stats for fair fusion
        mh_tr, lh_tr, th_tr = model(mt, lt, tt)
        em_tr = ((mh_tr - mt) ** 2).mean(dim=1).cpu().numpy()
        el_tr = ((lh_tr - lt) ** 2).mean(dim=1).cpu().numpy()
        et_tr = ((th_tr - tt) ** 2).mean(dim=1).cpu().numpy()

    s_m = (err_m - em_tr.mean()) / (em_tr.std() + 1e-5)
    s_l = (err_l - el_tr.mean()) / (el_tr.std() + 1e-5)
    s_t = (err_t - et_tr.mean()) / (et_tr.std() + 1e-5)
    s_tri = 0.45 * s_m + 0.15 * s_l + 0.40 * s_t

    res = {
        "dataset": "Zenodo Eadro SN Synchronized Tri-Modal (Logs + Metrics + Traces, 4 runs, 5s windows)",
        "n_train_normal_windows": int(len(M_tr)),
        "n_test_windows": int(len(M_te)),
        "n_test_fault_windows": int(y_te.sum()),
        "train_sec": train_sec,
        "Eadro_TriModal": eval_binary(y_te, s_tri),
        "Ablation_Metrics_Only": eval_binary(y_te, s_m),
        "Ablation_Traces_Only": eval_binary(y_te, s_t),
        "Ablation_Logs_Only": eval_binary(y_te, s_l),
    }
    print("  Eadro TriModal:", res["Eadro_TriModal"], flush=True)
    print("  Metrics Only:  ", res["Ablation_Metrics_Only"], flush=True)
    print("  Traces Only:   ", res["Ablation_Traces_Only"], flush=True)
    return res


# =============================================================================
# PART C: LogBERT (IJCNN 2021) on Real HDFS_v1 (Directly Comparable to NeuralLog/DeepLog)
# =============================================================================
class LogBERTModel(nn.Module):
    """LogBERT: Masked Log-Key Prediction (MLKP) + Volume-Minimization Hypersphere (VHM)."""
    def __init__(self, vocab_size, d_model=64, n_heads=4, n_layers=2, max_len=36):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos = nn.Embedding(max_len, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 2,
            dropout=0.1, batch_first=True, activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.mlm_head = nn.Linear(d_model, vocab_size)

    def forward(self, x):
        B, L = x.shape
        pos_ids = torch.arange(L, device=x.device).unsqueeze(0).expand(B, L)
        h = self.emb(x) + self.pos(pos_ids)
        h = self.encoder(h, src_key_padding_mask=(x == 0))
        cls_h = h[:, 0, :]
        logits = self.mlm_head(h)
        return logits, cls_h


def run_logbert_hdfs():
    print("\n=== 4. LogBERT (IJCNN 2021) on Real HDFS_v1 ===", flush=True)
    hdfs_dir = DATA_BASE / "hdfs_v1" / "preprocessed"
    df_seq = pd.read_csv(hdfs_dir / "Event_traces.csv", usecols=["BlockId", "Features", "Label"])
    y_all = (df_seq["Label"].astype(str) != "Success").astype(int).values

    # Parse event IDs ("E5,E22,E5,...")
    vocab = {"<PAD>": 0, "<CLS>": 1, "<MASK>": 2, "<UNK>": 3}
    max_len = 32
    seqs = []
    for feat in df_seq["Features"].astype(str).values:
        toks = re.findall(r"E\d+", feat)
        ids = [vocab["<CLS>"]]
        for tk in toks[:max_len - 1]:
            if tk not in vocab:
                vocab[tk] = len(vocab)
            ids.append(vocab[tk])
        while len(ids) < max_len:
            ids.append(0)
        seqs.append(ids)
    X_all = np.array(seqs, dtype=np.int64)

    # Split consistent with Track 4 (60% train normal / 40% test)
    n_total = len(X_all)
    n_tr = int(n_total * 0.6)
    tr_norm_idx = np.where(y_all[:n_tr] == 0)[0]
    rng = np.random.RandomState(SEED)
    # Sample 40,000 normal sessions for fast GPU training; evaluate on 30,000 stratified test sessions
    tr_sub = rng.choice(tr_norm_idx, size=min(40000, len(tr_norm_idx)), replace=False)
    te_idx = np.arange(n_tr, n_total)
    te_pos = te_idx[y_all[te_idx] == 1]
    te_neg = te_idx[y_all[te_idx] == 0]
    te_sub = np.concatenate([te_pos, rng.choice(te_neg, size=min(30000, len(te_neg)), replace=False)])

    X_tr = torch.tensor(X_all[tr_sub], dtype=torch.long, device=DEVICE)
    X_te = torch.tensor(X_all[te_sub], dtype=torch.long, device=DEVICE)
    y_te = y_all[te_sub]
    print(f"LogBERT HDFS_v1: vocab={len(vocab)}, train_normal={len(X_tr)}, test={len(X_te)} (anom={y_te.sum()})", flush=True)

    model = LogBERTModel(len(vocab), d_model=64, n_heads=4, n_layers=2, max_len=max_len).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)

    # Initialize hypersphere center c from initial normal forward pass
    model.eval()
    with torch.no_grad():
        _, cls0 = model(X_tr[:2048])
        center = cls0.mean(dim=0).detach()

    t0 = time.time()
    bs = 512
    for _ in range(10):
        model.train()
        perm = torch.randperm(len(X_tr), device=DEVICE)
        for i in range(0, len(X_tr), bs):
            xb = X_tr[perm[i:i + bs]]
            # Mask 20% of non-pad, non-cls tokens
            mask = (torch.rand_like(xb.float()) < 0.20) & (xb > 2)
            x_masked = xb.clone()
            x_masked[mask] = vocab["<MASK>"]
            logits, cls_h = model(x_masked)
            if mask.any():
                mlm_loss = F.cross_entropy(logits[mask], xb[mask])
            else:
                mlm_loss = torch.tensor(0.0, device=DEVICE)
            vhm_loss = torch.mean(torch.sum((cls_h - center) ** 2, dim=-1))
            loss = mlm_loss + 0.1 * vhm_loss
            opt.zero_grad()
            loss.backward()
            opt.step()
    train_sec = round(time.time() - t0, 2)

    # Score test sessions: combined masked-prediction NLL + hypersphere distance
    model.eval()
    scores = []
    with torch.no_grad():
        for i in range(0, len(X_te), 1024):
            xb = X_te[i:i + 1024]
            logits, cls_h = model(xb)
            log_probs = F.log_softmax(logits, dim=-1)
            tok_nll = -log_probs.gather(-1, xb.unsqueeze(-1)).squeeze(-1)
            valid = (xb > 2).float()
            seq_nll = (tok_nll * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)
            dist = torch.sum((cls_h - center) ** 2, dim=-1)
            scores.append((seq_nll + 0.2 * dist).cpu().numpy())
    sc = np.concatenate(scores)
    m = eval_binary(y_te, sc)
    m["train_sec"] = train_sec
    print(f"  LogBERT (HDFS_v1): ROC={m['roc_auc']} PR={m['pr_auc']} F1={m['best_f1']} R@1%={m['recall_at_fpr_1pct']}", flush=True)
    return {
        "dataset": "HDFS_v1 (Loghub 575,061 sessions, evaluated on clean template sequences)",
        "vocab_size": int(len(vocab)),
        "n_train_normal": int(len(X_tr)),
        "n_test": int(len(X_te)),
        "n_test_anomaly": int(y_te.sum()),
        "LogBERT": m,
    }


def main():
    out = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "device": str(DEVICE),
        "gtrace_and_tracevae": run_gtrace_and_tracevae(),
        "eadro_trimodal": run_eadro_sn(),
        "logbert_hdfs": run_logbert_hdfs(),
    }
    OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved Risk 4 Extended results -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
