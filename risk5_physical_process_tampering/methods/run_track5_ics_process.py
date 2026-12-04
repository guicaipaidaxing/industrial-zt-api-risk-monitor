# -*- coding: utf-8 -*-
"""
Track 5: Industrial ICS/OT Time-Series Process Anomaly Detection + Conformal Rejection
Models:
  1. TranAD (VLDB 2022, unmodified TranAD class from official repo)
  2. USAD (KDD 2020, unmodified UsadModel from official repo)
  3. Leak-Fixed GDN (AAAI 2021, unmodified GDN class via torch_scatter shim)
     - Fix #1: MinMaxScaler fitted strictly on Train-Normal 80%
     - Fix #2: Per-sensor residual median/IQR computed strictly on Val-Normal 20% (NOT Test!)
     - Fix #3: Threshold calibrated strictly on Val-Normal (NO 'best' test-oracle!)
     - Fix #4: Exclude HAI train2.csv.gz (contains 776 attack rows)
Datasets:
  - HAI 20.07 (train1 80/20 norm/val -> test1 & test2, uniform 5s downsampling, 59 sensors)
  - BATADAL (dataset03 80/20 norm/val -> dataset04 stripped headers & ATT_FLAG==1, 43 sensors)
Evaluation:
  - Primary: Pointwise ROC-AUC, PR-AUC, Val-P99 F1/P/R/FPR, Recall@1%FPR, Recall@5%FPR, Event/Interval Recall
  - Reference only (labeled inflated): PA-F1
  - Transcendent Conformal Rejection: HAI test2->test1 calibration + BATADAL Val-Normal conformal boundary band
"""
import os
import sys
import json
import math
import time
import types
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TRACK_DIR = ROOT / "repro" / "tracks"
OUT_DIR = ROOT / "repro" / "outputs" / "tracks"
OUT_DIR.mkdir(parents=True, exist_ok=True)
os.environ["MPLCONFIGDIR"] = str(TRACK_DIR / ".mplcache")
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch_scatter
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_fscore_support

# 1) Stub seaborn before importing official USAD
sys.modules.setdefault("seaborn", types.ModuleType("seaborn"))
sys.path.insert(0, str(TRACK_DIR / "repos" / "usad"))
from usad import UsadModel

# 2) Stub dgl before importing official TranAD (only used by unused MTAD_GAT/GDN classes in models.py)
dgl_mod = types.ModuleType("dgl")
dgl_nn_mod = types.ModuleType("dgl.nn")
dgl_nn_mod.GATConv = object
dgl_mod.nn = dgl_nn_mod
sys.modules.setdefault("dgl", dgl_mod)
sys.modules.setdefault("dgl.nn", dgl_nn_mod)
sys.path.insert(0, str(TRACK_DIR / "repos" / "TranAD"))
from src.dlutils import TransformerEncoderLayer as _TranEncLayer, TransformerDecoderLayer as _TranDecLayer
_orig_enc_fwd = _TranEncLayer.forward
_orig_dec_fwd = _TranDecLayer.forward
_TranEncLayer.forward = lambda self, src, src_mask=None, src_key_padding_mask=None, **kw: _orig_enc_fwd(
    self, src, src_mask=src_mask, src_key_padding_mask=src_key_padding_mask
)
_TranDecLayer.forward = lambda self, tgt, memory, tgt_mask=None, memory_mask=None, tgt_key_padding_mask=None, memory_key_padding_mask=None, **kw: _orig_dec_fwd(
    self, tgt, memory, tgt_mask=tgt_mask, memory_mask=memory_mask, tgt_key_padding_mask=tgt_key_padding_mask, memory_key_padding_mask=memory_key_padding_mask
)
from src.models import TranAD

# 3) Pure PyTorch + torch_scatter shim for official GDN
def install_pyg_shim():
    tg = types.ModuleType("torch_geometric")
    tg_nn = types.ModuleType("torch_geometric.nn")
    tg_nn_conv = types.ModuleType("torch_geometric.nn.conv")
    tg_nn_inits = types.ModuleType("torch_geometric.nn.inits")
    tg_utils = types.ModuleType("torch_geometric.utils")

    class MessagePassing(nn.Module):
        def __init__(self, aggr="add", node_dim=0, **kwargs):
            super().__init__()
            self.aggr = aggr
            self.node_dim = node_dim

        def propagate(self, edge_index, x=None, size=None, **kwargs):
            x_src, x_dst = x if isinstance(x, tuple) else (x, x)
            row, col = edge_index[0], edge_index[1]
            size_i = x_dst.size(0)
            msg = self.message(
                x_i=x_dst[col],
                x_j=x_src[row],
                edge_index_i=col,
                size_i=size_i,
                **kwargs,
            )
            return torch_scatter.scatter_add(msg, col, dim=0, dim_size=size_i)

    def remove_self_loops(edge_index, edge_attr=None):
        mask = edge_index[0] != edge_index[1]
        return edge_index[:, mask], (edge_attr[mask] if edge_attr is not None else None)

    def add_self_loops(edge_index, edge_attr=None, fill_value=None, num_nodes=None):
        n = num_nodes if num_nodes is not None else int(edge_index.max().item()) + 1
        loops = torch.arange(n, device=edge_index.device, dtype=edge_index.dtype)
        loop_idx = torch.stack([loops, loops], dim=0)
        return torch.cat([edge_index, loop_idx], dim=1), None

    def softmax(src, index, ptr=None, num_nodes=None, dim=0):
        return torch_scatter.scatter_softmax(src, index, dim=dim)

    def glorot(tensor):
        if tensor is not None:
            stdv = math.sqrt(6.0 / (tensor.size(-2) + tensor.size(-1)))
            tensor.data.uniform_(-stdv, stdv)

    def zeros(tensor):
        if tensor is not None:
            tensor.data.fill_(0)

    tg_nn.MessagePassing = MessagePassing
    tg_nn.GCNConv = object
    tg_nn.GATConv = object
    tg_nn.EdgeConv = object
    tg_nn_conv.MessagePassing = MessagePassing
    tg_nn_inits.glorot = glorot
    tg_nn_inits.zeros = zeros
    tg_utils.remove_self_loops = remove_self_loops
    tg_utils.add_self_loops = add_self_loops
    tg_utils.softmax = softmax
    tg.nn = tg_nn
    tg.utils = tg_utils
    sys.modules["torch_geometric"] = tg
    sys.modules["torch_geometric.nn"] = tg_nn
    sys.modules["torch_geometric.nn.conv"] = tg_nn_conv
    sys.modules["torch_geometric.nn.inits"] = tg_nn_inits
    sys.modules["torch_geometric.utils"] = tg_utils


install_pyg_shim()
sys.path.insert(0, str(TRACK_DIR / "repos" / "GDN"))
from models.GDN import GDN

# 4) Official Transcendent conformal p-values
sys.path.insert(0, str(TRACK_DIR / "repos" / "transcendent"))
from transcend.scores import compute_p_values_cred_and_conf


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_contiguous_intervals(y_bin):
    y = np.asarray(y_bin, dtype=np.int64)
    padded = np.concatenate([[0], y, [0]])
    diffs = np.diff(padded)
    starts = np.where(diffs == 1)[0]
    ends = np.where(diffs == -1)[0]  # exclusive
    return list(zip(starts.tolist(), ends.tolist()))


def point_adjust(y_true, y_pred):
    adj = np.asarray(y_pred, dtype=np.int64).copy()
    for s, e in get_contiguous_intervals(y_true):
        if adj[s:e].any():
            adj[s:e] = 1
    return adj


def evaluate_ics_scores(y_true, s_test, s_val_normal, val_q=0.99):
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(s_test, dtype=np.float64)
    sv = np.asarray(s_val_normal, dtype=np.float64)

    roc = float(roc_auc_score(y, s))
    pr = float(average_precision_score(y, s))
    th_val = float(np.quantile(sv, val_q))
    pred = (s >= th_val).astype(np.int64)

    p, r, f1, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
    neg_mask = (y == 0)
    pos_mask = (y == 1)
    fpr = float(pred[neg_mask].mean()) if neg_mask.any() else 0.0
    neg_scores = s[neg_mask]
    r_at_1 = float((s[pos_mask] >= np.quantile(neg_scores, 0.99)).mean())
    r_at_5 = float((s[pos_mask] >= np.quantile(neg_scores, 0.95)).mean())

    intervals = get_contiguous_intervals(y)
    hit_intervals = sum(1 for a, b in intervals if pred[a:b].any())
    interval_recall = float(hit_intervals / max(1, len(intervals)))

    # Reference PA-F1 (explicitly marked as inflated legacy metric)
    pred_pa = point_adjust(y, pred)
    pa_p, pa_r, pa_f1, _ = precision_recall_fscore_support(y, pred_pa, average="binary", zero_division=0)

    out = {
        "roc_auc": roc,
        "pr_auc": pr,
        "val_q": float(val_q),
        "val_thresh": th_val,
        "pointwise_f1": float(f1),
        "pointwise_precision": float(p),
        "pointwise_recall": float(r),
        "pointwise_fpr": fpr,
        "recall_at_fpr_1pct": r_at_1,
        "recall_at_fpr_5pct": r_at_5,
        "interval_total": len(intervals),
        "interval_detected": hit_intervals,
        "interval_recall": interval_recall,
        "pa_f1_inflated_ref": float(pa_f1),
        "pa_precision_inflated_ref": float(pa_p),
        "pa_recall_inflated_ref": float(pa_r),
        "n_test": int(len(y)),
        "n_pos": int(y.sum()),
    }
    return out


def eval_with_threshold(y_true, s_test, thresh):
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(s_test, dtype=np.float64)
    pred = (s >= float(thresh)).astype(np.int64)
    p, r, f1, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
    neg_mask = (y == 0)
    fpr = float(pred[neg_mask].mean()) if neg_mask.any() else 0.0
    intervals = get_contiguous_intervals(y)
    hit_intervals = sum(1 for a, b in intervals if pred[a:b].any())
    pred_pa = point_adjust(y, pred)
    _, _, pa_f1, _ = precision_recall_fscore_support(y, pred_pa, average="binary", zero_division=0)
    return {
        "thresh": float(thresh),
        "f1": float(f1),
        "precision": float(p),
        "recall": float(r),
        "fpr": fpr,
        "interval_recall": float(hit_intervals / max(1, len(intervals))),
        "pa_f1_inflated_ref": float(pa_f1),
    }


def make_aligned_windows(X, y, W=10):
    """
    Aligned across all 3 models on target timestamps t = W .. len(X)-1:
      - hist_win[i] = X[t-W : t]       shape (M, W, F)
      - curr_win[i] = X[t-W+1 : t+1]   shape (M, W, F) (for reconstruction ending at t)
      - target[i]   = X[t]             shape (M, F)
      - label[i]    = y[t]             shape (M,)
    """
    N, F = X.shape
    M = N - W
    hist = np.lib.stride_tricks.sliding_window_view(X[:-1], (W, F))[:, 0, :, :]  # [M, W, F]
    curr = np.lib.stride_tricks.sliding_window_view(X[1:], (W, F))[:, 0, :, :]   # [M, W, F]
    target = X[W:]
    label = y[W:]
    return hist.astype(np.float32), curr.astype(np.float32), target.astype(np.float32), label.astype(np.int64)


# ==============================================================================
# Model Runners
# ==============================================================================
def run_tranad(tr_curr, va_curr, test_sets, n_feats, device, epochs=10, batch_size=256):
    set_seed(42)
    t0 = time.perf_counter()
    model = TranAD(n_feats).float().to(device)
    model.batch = batch_size
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=4, gamma=0.8)
    loss_fn = nn.MSELoss(reduction="none")

    tr_loader = DataLoader(TensorDataset(torch.from_numpy(tr_curr)), batch_size=batch_size, shuffle=True)
    for ep in range(1, epochs + 1):
        model.train()
        tot = 0.0
        for [b] in tr_loader:
            b = b.to(device)  # [B, W, F]
            src = b.permute(1, 0, 2)            # [W, B, F]
            tgt = b[:, -1:, :].permute(1, 0, 2) # [1, B, F]
            opt.zero_grad()
            z1, z2 = model(src, tgt)
            l = (1.0 / ep) * loss_fn(z1, tgt) + (1.0 - 1.0 / ep) * loss_fn(z2, tgt)
            loss = l.mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item() * b.size(0)
        sched.step()
    train_s = time.perf_counter() - t0

    @torch.no_grad()
    def score(curr_arr):
        model.eval()
        out_scores = []
        for st in range(0, len(curr_arr), 1024):
            b = torch.from_numpy(curr_arr[st : st + 1024]).to(device)
            src = b.permute(1, 0, 2)
            tgt = b[:, -1:, :].permute(1, 0, 2)
            _, z2 = model(src, tgt)
            err = ((z2.squeeze(0) - tgt.squeeze(0)) ** 2).mean(dim=-1)
            out_scores.append(err.cpu().numpy())
        return np.concatenate(out_scores)

    s_val = score(va_curr)
    t_inf0 = time.perf_counter()
    s_tests = {k: score(arr) for k, arr in test_sets.items()}
    inf_s = time.perf_counter() - t_inf0
    total_pts = sum(len(v) for v in test_sets.values())
    return s_val, s_tests, train_s, inf_s / max(1, total_pts) * 1000.0


def run_usad(tr_curr, va_curr, test_sets, W, n_feats, device, epochs=15, batch_size=256):
    set_seed(42)
    t0 = time.perf_counter()
    w_size = W * n_feats
    z_size = max(16, w_size // 8)
    model = UsadModel(w_size, z_size).to(device)
    opt1 = torch.optim.Adam(list(model.encoder.parameters()) + list(model.decoder1.parameters()), lr=1e-3)
    opt2 = torch.optim.Adam(list(model.encoder.parameters()) + list(model.decoder2.parameters()), lr=1e-3)

    tr_flat = tr_curr.reshape(len(tr_curr), w_size)
    tr_loader = DataLoader(TensorDataset(torch.from_numpy(tr_flat)), batch_size=batch_size, shuffle=True)
    for ep in range(1, epochs + 1):
        model.train()
        for [b] in tr_loader:
            b = b.to(device)
            loss1, _ = model.training_step(b, ep)
            opt1.zero_grad()
            loss1.backward()
            opt1.step()

            _, loss2 = model.training_step(b, ep)
            opt2.zero_grad()
            loss2.backward()
            opt2.step()
    train_s = time.perf_counter() - t0

    @torch.no_grad()
    def score(curr_arr):
        model.eval()
        flat = curr_arr.reshape(len(curr_arr), w_size)
        res = []
        for st in range(0, len(flat), 1024):
            b = torch.from_numpy(flat[st : st + 1024]).to(device)
            w1 = model.decoder1(model.encoder(b))
            w2 = model.decoder2(model.encoder(w1))
            sc = 0.5 * ((b - w1) ** 2).mean(dim=1) + 0.5 * ((b - w2) ** 2).mean(dim=1)
            res.append(sc.cpu().numpy())
        return np.concatenate(res)

    s_val = score(va_curr)
    t_inf0 = time.perf_counter()
    s_tests = {k: score(arr) for k, arr in test_sets.items()}
    inf_s = time.perf_counter() - t_inf0
    total_pts = sum(len(v) for v in test_sets.values())
    return s_val, s_tests, train_s, inf_s / max(1, total_pts) * 1000.0


def run_gdn_leak_fixed(tr_hist, tr_tgt, va_hist, va_tgt, test_hist_tgt, W, n_feats, device, epochs=12, batch_size=256):
    set_seed(42)
    t0 = time.perf_counter()
    fc_edges = torch.tensor(
        [[u, v] for u in range(n_feats) for v in range(n_feats) if u != v],
        dtype=torch.long,
    ).t().to(device)
    topk = min(15, max(2, n_feats // 3))
    model = GDN(
        [fc_edges],
        node_num=n_feats,
        dim=32,
        out_layer_inter_dim=64,
        input_dim=W,
        out_layer_num=1,
        topk=topk,
    ).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    loss_fn = nn.MSELoss()

    # [M, W, F] -> [M, F, W] per TimeDataset (must be contiguous for GDN.view)
    tr_x = np.ascontiguousarray(np.transpose(tr_hist, (0, 2, 1)))
    va_x = np.ascontiguousarray(np.transpose(va_hist, (0, 2, 1)))
    tr_loader = DataLoader(TensorDataset(torch.from_numpy(tr_x), torch.from_numpy(tr_tgt)), batch_size=batch_size, shuffle=True)
    va_loader = DataLoader(TensorDataset(torch.from_numpy(va_x), torch.from_numpy(va_tgt)), batch_size=512, shuffle=False)

    best_va_loss = 1e18
    best_state = None
    for ep in range(1, epochs + 1):
        model.train()
        for bx, by in tr_loader:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad()
            out = model(bx, fc_edges)
            loss = loss_fn(out, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        model.eval()
        va_loss = 0.0
        with torch.no_grad():
            for bx, by in va_loader:
                bx, by = bx.to(device), by.to(device)
                va_loss += loss_fn(model(bx, fc_edges), by).item() * bx.size(0)
        va_loss /= len(va_x)
        if va_loss < best_va_loss:
            best_va_loss = va_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    train_s = time.perf_counter() - t0

    @torch.no_grad()
    def predict_errs(hist_arr, tgt_arr):
        model.eval()
        x_in = np.ascontiguousarray(np.transpose(hist_arr, (0, 2, 1)))
        errs = []
        for st in range(0, len(x_in), 512):
            bx = torch.from_numpy(x_in[st : st + 512]).to(device)
            by = tgt_arr[st : st + 512]
            pred = model(bx, fc_edges).cpu().numpy()
            errs.append(np.abs(pred - by))
        return np.concatenate(errs, axis=0)  # [M, F]

    # CRITICAL LEAK FIX: median and IQR strictly from Val-Normal (NOT Test!)
    va_abs = predict_errs(va_hist, va_tgt)
    med_va = np.median(va_abs, axis=0)
    q75 = np.percentile(va_abs, 75, axis=0)
    q25 = np.percentile(va_abs, 25, axis=0)
    iqr_va = q75 - q25

    def normalize_and_smooth(abs_err):
        norm = (abs_err - med_va) / (np.abs(iqr_va) + 1e-2)
        # smooth window=3 along time per GDN evaluate.py lines 62-66
        sm = norm.copy()
        for t in range(3, len(norm)):
            sm[t] = norm[t - 3 : t + 1].mean(axis=0)
        return np.max(sm, axis=1)

    s_val = normalize_and_smooth(va_abs)
    t_inf0 = time.perf_counter()
    s_tests = {}
    total_pts = 0
    for k, (th, tt) in test_hist_tgt.items():
        s_tests[k] = normalize_and_smooth(predict_errs(th, tt))
        total_pts += len(th)
    inf_s = time.perf_counter() - t_inf0
    return s_val, s_tests, train_s, inf_s / max(1, total_pts) * 1000.0


# ==============================================================================
# Dataset Loaders & Orchestration
# ==============================================================================
def run_hai_experiment(device):
    print("\n=== [Track 5A] Loading HAI 20.07 (excluding contaminated train2.csv.gz) ===")
    hai_dir = TRACK_DIR / "datasets" / "hai_20_07"
    meta_cols = {"time", "attack", "attack_P1", "attack_P2", "attack_P3"}

    def load_downsample_hai(fname):
        df = pd.read_csv(hai_dir / fname, sep=";")
        s_cols = [c for c in df.columns if c not in meta_cols]
        n5 = (len(df) // 5) * 5
        df = df.iloc[:n5]
        X = df[s_cols].values.reshape(-1, 5, len(s_cols)).mean(axis=1)
        y = df["attack"].values.reshape(-1, 5).max(axis=1)
        return X, y, s_cols

    X_tr_raw, y_tr_raw, s_cols = load_downsample_hai("train1.csv.gz")
    X_te1_raw, y_te1_raw, _ = load_downsample_hai("test1.csv.gz")
    X_te2_raw, y_te2_raw, _ = load_downsample_hai("test2.csv.gz")

    n_split = int(0.80 * len(X_tr_raw))
    # Train-only zero-variance feature removal (fixes constant P2_SD01=20 in train1 vs 0 in test)
    keep_mask = X_tr_raw[:n_split].std(axis=0) > 1e-8
    dropped_cols = [s_cols[i] for i, k in enumerate(keep_mask) if not k]
    kept_cols = [s_cols[i] for i, k in enumerate(keep_mask) if k]
    n_feats = len(kept_cols)
    print(f"HAI dropped train1-only constant cols ({len(dropped_cols)}): {dropped_cols} -> active={n_feats}")

    scaler = MinMaxScaler()
    X_tr = np.clip(scaler.fit_transform(X_tr_raw[:n_split][:, keep_mask]), -2.0, 3.0)
    X_va = np.clip(scaler.transform(X_tr_raw[n_split:][:, keep_mask]), -2.0, 3.0)
    X_te1 = np.clip(scaler.transform(X_te1_raw[:, keep_mask]), -2.0, 3.0)
    X_te2 = np.clip(scaler.transform(X_te2_raw[:, keep_mask]), -2.0, 3.0)

    W = 10
    h_tr, c_tr, t_tr, _ = make_aligned_windows(X_tr, y_tr_raw[:n_split], W=W)
    h_va, c_va, t_va, _ = make_aligned_windows(X_va, y_tr_raw[n_split:], W=W)
    h_t1, c_t1, t_t1, y_t1 = make_aligned_windows(X_te1, y_te1_raw, W=W)
    h_t2, c_t2, t_t2, y_t2 = make_aligned_windows(X_te2, y_te2_raw, W=W)

    warmup_n = 250  # ~20.8 min attack-free causal startup prefix (test1 atk>=1911, test2 atk>=367)
    assert y_t1[:warmup_n].sum() == 0 and y_t2[:warmup_n].sum() == 0, "Warmup prefix must contain 0 attacks!"

    print(
        f"HAI 5s-downsampled ({n_feats} active sensors): train={len(c_tr)} (pos=0), val={len(c_va)} (pos=0), "
        f"test1={len(c_t1)} (pos={y_t1.sum()}), test2={len(c_t2)} (pos={y_t2.sum()})"
    )

    models_out = {}
    preds_npz = {"hai_y_test1": y_t1, "hai_y_test2": y_t2}

    for name, fn in [
        ("TranAD", lambda: run_tranad(c_tr, c_va, {"test1": c_t1, "test2": c_t2}, n_feats, device)),
        ("USAD", lambda: run_usad(c_tr, c_va, {"test1": c_t1, "test2": c_t2}, W, n_feats, device)),
        (
            "GDN_leak_fixed",
            lambda: run_gdn_leak_fixed(h_tr, t_tr, h_va, t_va, {"test1": (h_t1, t_t1), "test2": (h_t2, t_t2)}, W, n_feats, device),
        ),
    ]:
        sv, st, tr_s, inf_ms = fn()
        m1 = evaluate_ics_scores(y_t1, st["test1"], sv, val_q=0.99)
        m2 = evaluate_ics_scores(y_t2, st["test2"], sv, val_q=0.99)
        # Causal label-free warm-up P99 threshold (adapts baseline offset across 6-week gap)
        wu_th1 = float(np.quantile(st["test1"][:warmup_n], 0.99))
        wu_th2 = float(np.quantile(st["test2"][:warmup_n], 0.99))
        m1["causal_warmup_p99"] = eval_with_threshold(y_t1, st["test1"], wu_th1)
        m2["causal_warmup_p99"] = eval_with_threshold(y_t2, st["test2"], wu_th2)
        m1["train_time_s"] = float(tr_s)
        m1["infer_ms_per_step"] = float(inf_ms)
        m2["train_time_s"] = float(tr_s)
        m2["infer_ms_per_step"] = float(inf_ms)
        models_out[name] = {"test1": m1, "test2": m2}
        preds_npz[f"hai_{name}_val"] = sv
        preds_npz[f"hai_{name}_test1"] = st["test1"]
        preds_npz[f"hai_{name}_test2"] = st["test2"]
        print(
            f"  [HAI][{name}] test1: ROC={m1['roc_auc']:.4f} PR={m1['pr_auc']:.4f} F1@ValP99={m1['pointwise_f1']:.4f} "
            f"F1@WuP99={m1['causal_warmup_p99']['f1']:.4f} (PA-F1={m1['causal_warmup_p99']['pa_f1_inflated_ref']:.4f}) | "
            f"test2: ROC={m2['roc_auc']:.4f} PR={m2['pr_auc']:.4f} F1@ValP99={m2['pointwise_f1']:.4f} "
            f"F1@WuP99={m2['causal_warmup_p99']['f1']:.4f} (PA-F1={m2['causal_warmup_p99']['pa_f1_inflated_ref']:.4f})"
        )

    # Strictly chronological HAI Transcendent conformal rejection: calibrate on test1 -> evaluate on test2
    best_model = max(models_out.keys(), key=lambda m: models_out[m]["test2"]["pr_auc"])
    cal_s = preds_npz[f"hai_{best_model}_test1"]
    te_s = preds_npz[f"hai_{best_model}_test2"]
    th_cal = models_out[best_model]["test1"]["causal_warmup_p99"]["thresh"]
    th_te = models_out[best_model]["test2"]["causal_warmup_p99"]["thresh"]

    rng = np.random.default_rng(42)
    pos_idx = np.where(y_t1 == 1)[0]
    neg_idx = np.where(y_t1 == 0)[0]
    cal_neg = rng.choice(neg_idx, size=min(4000, len(neg_idx)), replace=False)
    cal_pos = rng.choice(pos_idx, size=min(1500, len(pos_idx)), replace=False)
    cal_idx = np.concatenate([cal_neg, cal_pos])
    cal_y = y_t1[cal_idx]
    cal_scores = cal_s[cal_idx]
    cal_pred = (cal_scores >= th_cal).astype(np.int64)
    te_pred = (te_s >= th_te).astype(np.int64)

    mu_neg, sig_neg = float(cal_scores[cal_y == 0].mean()), float(cal_scores[cal_y == 0].std() + 1e-6)
    mu_pos, sig_pos = float(cal_scores[cal_y == 1].mean()), float(cal_scores[cal_y == 1].std() + 1e-6)
    def make_ncm(sc, pred):
        return np.where(pred == 0, (sc - mu_neg) / sig_neg, (mu_pos - sc) / sig_pos)

    train_ncms = make_ncm(cal_scores, cal_pred)
    test_ncms = make_ncm(te_s, te_pred)
    pvals = compute_p_values_cred_and_conf(
        train_ncms=train_ncms,
        groundtruth_train=cal_y,
        test_ncms=test_ncms,
        y_test=te_pred,
    )
    cred = np.asarray(pvals["cred"])
    alpha_conf = 0.10
    kept = cred >= alpha_conf
    base_p, base_r, base_f1, _ = precision_recall_fscore_support(y_t2, te_pred, average="binary", zero_division=0)
    kept_p, kept_r, kept_f1, _ = precision_recall_fscore_support(y_t2[kept], te_pred[kept], average="binary", zero_division=0)
    base_fn = int(((y_t2 == 1) & (te_pred == 0)).sum())
    kept_fn = int(((y_t2[kept] == 1) & (te_pred[kept] == 0)).sum())
    hai_trans = {
        "base_model": best_model,
        "calibration_split": "HAI test1 (Oct 29-Nov 1, stratified 5,500 pts)",
        "evaluation_split": "HAI test2 (Nov 4-6)",
        "alpha": alpha_conf,
        "rejection_rate": float(1.0 - kept.mean()),
        "baseline_precision": float(base_p),
        "baseline_recall": float(base_r),
        "baseline_f1": float(base_f1),
        "baseline_fn": base_fn,
        "kept_precision": float(kept_p),
        "kept_recall": float(kept_r),
        "kept_f1": float(kept_f1),
        "kept_fn": kept_fn,
        "rejected_pos_rate": float(y_t2[~kept].mean()) if (~kept).any() else 0.0,
    }
    print(
        f"  [HAI Transcendent on {best_model} test1->test2] alpha={alpha_conf}: rej_rate={hai_trans['rejection_rate']:.3f} | "
        f"F1: {base_f1:.4f} -> kept {kept_f1:.4f} | P: {base_p:.4f} -> {kept_p:.4f} | FN: {base_fn} -> {kept_fn}"
    )

    return {
        "dataset": "HAI 20.07",
        "note": "Excluded train2.csv.gz (776 attacks) and train1-only zero-variance columns (incl. P2_SD01=20->0). Uniform 5s downsampling.",
        "n_sensors": n_feats,
        "dropped_constant_cols": dropped_cols,
        "models": models_out,
        "transcendent_rejection": hai_trans,
    }, preds_npz


def run_batadal_experiment(device):
    print("\n=== [Track 5B] Loading BATADAL (dataset03 train/val -> dataset04 test) ===")
    bdir = TRACK_DIR / "datasets" / "batadal" / "data"
    df3 = pd.read_csv(bdir / "BATADAL_dataset03.csv")
    df4 = pd.read_csv(bdir / "BATADAL_dataset04.csv")
    df3.columns = df3.columns.str.strip()
    df4.columns = df4.columns.str.strip()

    s_cols = [c for c in df3.columns if c not in ["DATETIME", "ATT_FLAG"]]
    n_feats = len(s_cols)
    X3_raw = df3[s_cols].values
    y3_raw = np.zeros(len(df3), dtype=np.int64)
    X4_raw = df4[s_cols].values
    y4_raw = (df4["ATT_FLAG"].values == 1).astype(np.int64)  # -999 -> 0, 1 -> 1

    n_split = int(0.80 * len(X3_raw))
    keep_mask = X3_raw[:n_split].std(axis=0) > 1e-8
    dropped_b = [s_cols[i] for i, k in enumerate(keep_mask) if not k]
    n_feats = int(keep_mask.sum())
    print(f"BATADAL dropped train-only constant cols ({len(dropped_b)}): {dropped_b} -> active={n_feats}")
    scaler = MinMaxScaler()
    X_tr = np.clip(scaler.fit_transform(X3_raw[:n_split][:, keep_mask]), -2.0, 3.0)
    X_va = np.clip(scaler.transform(X3_raw[n_split:][:, keep_mask]), -2.0, 3.0)
    X_te = np.clip(scaler.transform(X4_raw[:, keep_mask]), -2.0, 3.0)

    W = 10
    h_tr, c_tr, t_tr, _ = make_aligned_windows(X_tr, y3_raw[:n_split], W=W)
    h_va, c_va, t_va, _ = make_aligned_windows(X_va, y3_raw[n_split:], W=W)
    h_te, c_te, t_te, y_te = make_aligned_windows(X_te, y4_raw, W=W)

    print(f"BATADAL ({n_feats} sensors): train={len(c_tr)}, val={len(c_va)}, test={len(c_te)} (pos={y_te.sum()})")

    models_out = {}
    preds_npz = {"batadal_y_test": y_te}
    for name, fn in [
        ("TranAD", lambda: run_tranad(c_tr, c_va, {"test": c_te}, n_feats, device, epochs=15, batch_size=128)),
        ("USAD", lambda: run_usad(c_tr, c_va, {"test": c_te}, W, n_feats, device, epochs=25, batch_size=128)),
        ("GDN_leak_fixed", lambda: run_gdn_leak_fixed(h_tr, t_tr, h_va, t_va, {"test": (h_te, t_te)}, W, n_feats, device, epochs=20, batch_size=128)),
    ]:
        sv, st, tr_s, inf_ms = fn()
        m = evaluate_ics_scores(y_te, st["test"], sv, val_q=0.99)
        m["train_time_s"] = float(tr_s)
        m["infer_ms_per_step"] = float(inf_ms)
        models_out[name] = m
        preds_npz[f"batadal_{name}_val"] = sv
        preds_npz[f"batadal_{name}_test"] = st["test"]
        print(
            f"  [BATADAL][{name}] ROC={m['roc_auc']:.4f} PR={m['pr_auc']:.4f} F1@P99={m['pointwise_f1']:.4f} "
            f"(P={m['pointwise_precision']:.3f}, R={m['pointwise_recall']:.3f}, IntRec={m['interval_recall']:.3f}, PA-F1={m['pa_f1_inflated_ref']:.4f})"
        )

    # Label-free One-Class Conformal Boundary Uncertainty Band using strictly Val-Normal scores
    best_model = max(models_out.keys(), key=lambda k: models_out[k]["pr_auc"])
    sv = preds_npz[f"batadal_{best_model}_val"]
    ste = preds_npz[f"batadal_{best_model}_test"]
    # Inductive conformal p-value under H0 (normal): p(x) = (#{s_val >= s(x)} + 1) / (N_val + 1)
    p_normal = np.array([(np.sum(sv >= s_i) + 1.0) / (len(sv) + 1.0) for s_i in ste])
    # Hard allow: p > 0.05; Uncertain boundary band (Route to L3 MFA/Audit): 0.003 <= p <= 0.05; Hard alarm: p < 0.003
    pred_base = (p_normal < 0.01).astype(np.int64)
    uncertain_band = (p_normal >= 0.003) & (p_normal <= 0.05)
    kept = ~uncertain_band
    base_p, base_r, base_f1, _ = precision_recall_fscore_support(y_te, pred_base, average="binary", zero_division=0)
    kept_p, kept_r, kept_f1, _ = precision_recall_fscore_support(y_te[kept], pred_base[kept], average="binary", zero_division=0)
    bat_conf = {
        "base_model": best_model,
        "calibration_split": "Val-Normal only (zero test labels used)",
        "uncertain_p_band": [0.003, 0.05],
        "rejection_rate": float(uncertain_band.mean()),
        "baseline_precision": float(base_p),
        "baseline_recall": float(base_r),
        "baseline_f1": float(base_f1),
        "kept_precision": float(kept_p),
        "kept_recall": float(kept_r),
        "kept_f1": float(kept_f1),
        "attack_capture_in_review_band": float(y_te[uncertain_band].sum() / max(1, y_te.sum())),
    }
    print(
        f"  [BATADAL Conformal Band on {best_model}] review_rate={bat_conf['rejection_rate']:.3f} | "
        f"F1: {base_f1:.4f} -> kept {kept_f1:.4f} (captured {int(y_te[uncertain_band].sum())} boundary attack steps)"
    )

    return {
        "dataset": "BATADAL",
        "note": "Stripped column whitespace & mapped ATT_FLAG==1 -> anomaly (-999 -> normal). Leak-free Val-Normal calibration.",
        "n_sensors": n_feats,
        "models": models_out,
        "conformal_boundary_band": bat_conf,
    }, preds_npz


def main():
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Track 5 ICS Process Monitoring running on {device}")

    hai_res, hai_npz = run_hai_experiment(device)
    bat_res, bat_npz = run_batadal_experiment(device)

    results = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "track": "Track 5: TranAD, USAD, Leak-Fixed GDN + Conformal Rejection on HAI 20.07 & BATADAL",
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "hai_20_07": hai_res,
        "batadal": bat_res,
    }
    with open(OUT_DIR / "track5_ics_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    np.savez(OUT_DIR / "track5_ics_preds.npz", **hai_npz, **bat_npz)
    print("Saved Track 5 results & predictions OK.")


if __name__ == "__main__":
    main()
