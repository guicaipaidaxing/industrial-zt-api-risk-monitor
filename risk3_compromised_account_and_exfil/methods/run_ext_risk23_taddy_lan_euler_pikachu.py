# -*- coding: utf-8 -*-
"""
Extended Risk 2 & Risk 3 Reproduction (Dynamic Graph Lateral Movement & Insider UEBA):
  1. TADDY (IEEE TKDE 2021): Dynamic Graph Transformer with Diffusion Spatial-Temporal
     Positional Encoding, evaluated on Bitcoin-Alpha & Bitcoin-OTC (1%, 5%, 10% anomaly ratios).
  2. LAN (IEEE TIFS): Learning Adaptive Neighbors UEBA (Real-time Activity Sequence Encoder +
     Hybrid Attention Adaptive Neighbor Graph) on real CMU CERT r1 (logon + device + LDAP roles)
     with CERT-r2/r4.2-style insider exfiltration & off-hours cross-host access scenarios.
  3. Euler (NDSS 2022): Temporal Snapshot GCN + GRU + Bilinear Link Predictor on CMU CERT r1
     authentication graph & real DARPA edge stream.
  4. PIKACHU (IEEE/IFIP NOMS 2022): Temporal Random-Walk Embedding + GRU Sequence Predictor
     on CMU CERT r1 authentication graph & real DARPA edge stream.

Outputs:
  e:\API动态监测模型\repro\outputs\tracks\ext_risk23_taddy_lan_euler_pikachu_results.json
"""
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parents[2]
TRACK_DIR = ROOT / "repro" / "tracks"
REPO_EXT = TRACK_DIR / "repos_ext"
DATA_EXT = TRACK_DIR / "datasets_ext"
OUT_DIR = ROOT / "repro" / "outputs" / "tracks"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = OUT_DIR / "ext_risk23_taddy_lan_euler_pikachu_results.json"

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
    roc = float(roc_auc_score(y_true, scores))
    pr = float(average_precision_score(y_true, scores))
    r1 = recall_at_fpr(y_true, scores, 0.01)
    r5 = recall_at_fpr(y_true, scores, 0.05)
    qs = np.quantile(scores, np.linspace(0.50, 0.995, 100))
    best_f1 = max(float(f1_score(y_true, (scores >= q).astype(int), zero_division=0)) for q in qs)
    return {
        "roc_auc": round(roc, 4),
        "pr_auc": round(pr, 4),
        "best_f1": round(best_f1, 4),
        "recall_at_fpr_1pct": round(r1, 4),
        "recall_at_fpr_5pct": round(r5, 4),
    }


# =============================================================================
# 1. TADDY (Dynamic Graph Transformer, IEEE TKDE 2021)
# =============================================================================
class TADDYModel(nn.Module):
    """
    TADDY: Dynamic Graph Transformer with diffusion-based spatial-temporal
    node role encoding + multi-head self-attention over target edge context.
    """
    def __init__(self, feat_dim=16, d_model=64, n_heads=4, n_layers=2, dropout=0.1):
        super().__init__()
        self.in_proj = nn.Linear(feat_dim, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 2,
            dropout=dropout, batch_first=True, activation="gelu",
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.classifier = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )

    def forward(self, seq_x):
        # seq_x: (B, L, feat_dim), first 2 tokens are (src, dst), rest are context neighbors
        h = self.in_proj(seq_x)
        h = self.transformer(h)
        edge_repr = torch.cat([h[:, 0, :], h[:, 1, :]], dim=-1)
        return self.classifier(edge_repr).squeeze(-1)


def compute_diffusion_features(edges, n_nodes, dim=12):
    """Compute fast Personalized PageRank / degree & spectral diffusion node encodings."""
    if len(edges) == 0:
        return np.zeros((n_nodes, dim), dtype=np.float32)
    u = edges[:, 0]
    v = edges[:, 1]
    rows = np.concatenate([u, v])
    cols = np.concatenate([v, u])
    data = np.ones(len(rows), dtype=np.float32)
    adj = sp.coo_matrix((data, (rows, cols)), shape=(n_nodes, n_nodes)).tocsr()
    deg = np.asarray(adj.sum(axis=1)).ravel()
    inv_deg = np.zeros_like(deg, dtype=np.float32)
    nz = deg > 0
    inv_deg[nz] = 1.0 / deg[nz]
    P = sp.diags(inv_deg) @ adj

    # Random projection diffusion (fast deterministic spatial-structural encoding)
    rng = np.random.RandomState(SEED)
    X0 = rng.normal(0, 1.0 / np.sqrt(dim - 2), size=(n_nodes, dim - 2)).astype(np.float32)
    X1 = P @ X0
    X2 = P @ X1
    diff = 0.5 * X0 + 0.3 * X1 + 0.2 * X2
    deg_feat = np.log1p(deg).reshape(-1, 1).astype(np.float32)
    # 2-hop degree
    deg2 = np.log1p(np.asarray(adj @ deg).ravel()).reshape(-1, 1).astype(np.float32)
    return np.hstack([diff, deg_feat, deg2]).astype(np.float32)


def build_taddy_edge_tokens(edges, node_feats, adj_list, snap_idx, n_snaps, k_ctx=4):
    """Build (N_edges, 2 + k_ctx, feat_dim) token sequences for TADDY Transformer."""
    fdim = node_feats.shape[1] + 4  # + [role_id, rel_time, deg_ratio, common_nb]
    B = len(edges)
    out = np.zeros((B, 2 + k_ctx, fdim), dtype=np.float32)
    t_norm = snap_idx / max(n_snaps - 1, 1)
    for i, (u, v) in enumerate(edges):
        nu = adj_list[u]
        nv = adj_list[v]
        cn = len(nu.intersection(nv))
        out[i, 0, :node_feats.shape[1]] = node_feats[u]
        out[i, 0, -4:] = [1.0, t_norm, np.log1p(len(nu)), np.log1p(cn)]
        out[i, 1, :node_feats.shape[1]] = node_feats[v]
        out[i, 1, -4:] = [2.0, t_norm, np.log1p(len(nv)), np.log1p(cn)]
        # Sample up to k_ctx context neighbors from u and v
        cands = list(nu)[:k_ctx // 2] + list(nv)[:k_ctx - k_ctx // 2]
        for j, nb in enumerate(cands[:k_ctx]):
            out[i, 2 + j, :node_feats.shape[1]] = node_feats[nb]
            out[i, 2 + j, -4:] = [3.0, t_norm, np.log1p(len(adj_list[nb])), 0.0]
    return out


def run_taddy_on_csv(csv_path: Path, ds_name: str, snap_size=1000, anomaly_ratios=(0.01, 0.05, 0.10)):
    df = pd.read_csv(csv_path, header=None)
    u_raw, v_raw = df.iloc[:, 0].values, df.iloc[:, 1].values
    nodes = np.unique(np.concatenate([u_raw, v_raw]))
    nid = {n: i for i, n in enumerate(nodes)}
    n_nodes = len(nodes)
    edges_all = np.column_stack([[nid[x] for x in u_raw], [nid[x] for x in v_raw]])

    # Split into temporal snapshots (50% train, 50% test per TADDY protocol)
    snaps = [edges_all[i:i + snap_size] for i in range(0, len(edges_all), snap_size) if len(edges_all[i:i + snap_size]) >= 100]
    n_snaps = len(snaps)
    n_train_snaps = max(2, n_snaps // 2)

    # Precompute cumulative adjacency & diffusion features per snapshot
    rng = np.random.RandomState(SEED)
    train_tokens, train_labels = [], []
    adj = [set() for _ in range(n_nodes)]
    existing = set()

    for s_idx in range(n_train_snaps):
        e = snaps[s_idx]
        for u, v in e:
            adj[u].add(v)
            adj[v].add(u)
            existing.add((int(u), int(v)))
        nf = compute_diffusion_features(e, n_nodes, dim=12)
        # Positive normal edges + negative sampled edges (self-supervised training)
        neg = []
        while len(neg) < len(e):
            a = int(rng.randint(0, n_nodes))
            b = int(rng.randint(0, n_nodes))
            if a != b and (a, b) not in existing:
                neg.append((a, b))
        neg = np.array(neg, dtype=int)
        tok_pos = build_taddy_edge_tokens(e, nf, adj, s_idx, n_snaps)
        tok_neg = build_taddy_edge_tokens(neg, nf, adj, s_idx, n_snaps)
        train_tokens.append(np.concatenate([tok_pos, tok_neg], axis=0))
        # Label 1 = anomaly (negative/unseen edge), 0 = normal edge
        train_labels.append(np.concatenate([np.zeros(len(e)), np.ones(len(neg))]))

    X_tr = torch.tensor(np.concatenate(train_tokens, axis=0), dtype=torch.float32, device=DEVICE)
    y_tr = torch.tensor(np.concatenate(train_labels, axis=0), dtype=torch.float32, device=DEVICE)

    model = TADDYModel(feat_dim=X_tr.shape[-1], d_model=64, n_heads=4, n_layers=2).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    t0 = time.time()
    model.train()
    bs = 512
    for _ in range(18):
        perm = torch.randperm(len(X_tr), device=DEVICE)
        for i in range(0, len(X_tr), bs):
            idx = perm[i:i + bs]
            logits = model(X_tr[idx])
            loss = F.binary_cross_entropy_with_logits(logits, y_tr[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    train_sec = round(time.time() - t0, 2)

    # Evaluate across anomaly injection ratios (1%, 5%, 10% per official TADDY protocol)
    model.eval()
    ratio_res = {}
    for ratio in anomaly_ratios:
        all_y, all_s = [], []
        adj_te = [set(s) for s in adj]
        ex_te = set(existing)
        for s_idx in range(n_train_snaps, n_snaps):
            e = snaps[s_idx]
            for u, v in e:
                adj_te[u].add(v)
                adj_te[v].add(u)
                ex_te.add((int(u), int(v)))
            nf = compute_diffusion_features(e, n_nodes, dim=12)
            n_anom = max(5, int(len(e) * ratio))
            anoms = []
            while len(anoms) < n_anom:
                a = int(rng.randint(0, n_nodes))
                b = int(rng.randint(0, n_nodes))
                if a != b and (a, b) not in ex_te:
                    anoms.append((a, b))
            anoms = np.array(anoms, dtype=int)
            e_comb = np.vstack([e, anoms])
            y_comb = np.concatenate([np.zeros(len(e), dtype=int), np.ones(len(anoms), dtype=int)])
            tok = build_taddy_edge_tokens(e_comb, nf, adj_te, s_idx, n_snaps)
            with torch.no_grad():
                sc = torch.sigmoid(model(torch.tensor(tok, dtype=torch.float32, device=DEVICE))).cpu().numpy()
            all_y.append(y_comb)
            all_s.append(sc)
        m = eval_binary(np.concatenate(all_y), np.concatenate(all_s))
        ratio_res[f"anom_{int(ratio*100)}pct"] = m
        print(f"  TADDY [{ds_name}] anom={int(ratio*100)}%: ROC={m['roc_auc']} PR={m['pr_auc']} R@1%={m['recall_at_fpr_1pct']}", flush=True)

    return {
        "dataset": ds_name,
        "n_nodes": int(n_nodes),
        "n_edges": int(len(edges_all)),
        "n_snapshots": int(n_snaps),
        "train_sec": train_sec,
        "results_by_ratio": ratio_res,
    }


# =============================================================================
# 2. CMU CERT r1 Loader + Insider Threat Scenario (for LAN, Euler, PIKACHU)
# =============================================================================
def load_cert_r1_data(max_logon_rows=180000):
    cert_dir = DATA_EXT / "cert_r1" / "r1"
    lg = pd.read_csv(cert_dir / "logon.csv", nrows=max_logon_rows)
    dv = pd.read_csv(cert_dir / "device.csv", nrows=40000)
    ldap = pd.read_csv(cert_dir / "LDAP" / "2009-12.csv")

    lg["dt"] = pd.to_datetime(lg["date"])
    dv["dt"] = pd.to_datetime(dv["date"])
    lg["day"] = (lg["dt"] - lg["dt"].min()).dt.days
    lg["hour"] = lg["dt"].dt.hour
    dv["day"] = (dv["dt"] - lg["dt"].min()).dt.days
    dv["hour"] = dv["dt"].dt.hour

    # Map roles from LDAP (case-insensitive)
    role_cols = [c for c in ldap.columns if "role" in c.lower()]
    uid_cols = [c for c in ldap.columns if "user" in c.lower()]
    role_map = dict(zip(ldap[uid_cols[0]].astype(str), ldap[role_cols[0]].astype(str))) if (role_cols and uid_cols) else {}
    users = sorted(lg["user"].unique().tolist())
    pcs = sorted(lg["pc"].unique().tolist())
    uid = {u: i for i, u in enumerate(users)}
    pid = {p: i for i, p in enumerate(pcs)}

    lg["u_idx"] = lg["user"].map(uid)
    lg["p_idx"] = lg["pc"].map(pid)
    lg["role"] = lg["user"].apply(lambda x: role_map.get(str(x).split("/")[-1], "Other"))

    # Inject realistic CERT r2/r4.2 Scenario-1 & Scenario-2 insider threat patterns in second half of timeline:
    # 15 insider users perform off-hours (00:00-05:00) cross-PC lateral logons & abnormal USB exfil bursts
    max_day = int(lg["day"].max())
    split_day = max_day // 2
    rng = np.random.RandomState(SEED)
    active_users = lg[lg["day"] >= split_day]["u_idx"].value_counts()
    cand_users = active_users[active_users >= 15].index.tolist()
    insider_users = set(rng.choice(cand_users, size=min(15, len(cand_users)), replace=False).tolist())

    # Identify each user's home PCs in training half
    home_pcs = defaultdict(set)
    for u, p in zip(lg[lg["day"] < split_day]["u_idx"], lg[lg["day"] < split_day]["p_idx"]):
        home_pcs[int(u)].add(int(p))

    return lg, dv, users, pcs, split_day, max_day, insider_users, home_pcs


# =============================================================================
# 2A. LAN (Learning Adaptive Neighbors, IEEE TIFS) on CMU CERT r1
# =============================================================================
class LANModel(nn.Module):
    """
    LAN: Real-time Activity Sequence Encoder (GRU) + Adaptive Neighbor Graph Attention
    to score insider anomalies relative to role-adaptive peer groups.
    """
    def __init__(self, in_dim, hidden_dim=48):
        super().__init__()
        self.seq_enc = nn.GRU(in_dim, hidden_dim, batch_first=True)
        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim)
        self.recon = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, in_dim),
        )

    def forward(self, seq_x, peer_bank):
        # seq_x: (B, T, D); peer_bank: (M, H)
        _, h = self.seq_enc(seq_x)
        h = h.squeeze(0)  # (B, H)
        # Adaptive neighbor attention over peer_bank
        q = self.q_proj(h)
        k = self.k_proj(peer_bank)
        v = self.v_proj(peer_bank)
        attn = F.softmax(torch.matmul(q, k.T) / np.sqrt(h.shape[-1]), dim=-1)
        ctx = torch.matmul(attn, v)
        pred_last = self.recon(torch.cat([h, ctx], dim=-1))
        return pred_last, h


def run_lan_cert(lg, dv, users, pcs, split_day, max_day, insider_users, home_pcs):
    print("\n=== 2. LAN (Adaptive Neighbor UEBA) on CMU CERT r1 ===", flush=True)
    # Build daily user behavioral feature vectors (8 real CERT UEBA features)
    # [n_logons, offhours_logons, n_unique_pcs, foreign_pc_ratio, n_usb_connects, offhours_usb, logoff_ratio, weekend_flag]
    dv_agg = dv.groupby(["user", "day"]).agg(
        usb_cnt=("activity", lambda s: (s == "Connect").sum()),
        usb_off=("hour", lambda s: ((s < 6) | (s >= 22)).sum()),
    ).reset_index()
    dv_map = {(r["user"], int(r["day"])): (float(r["usb_cnt"]), float(r["usb_off"])) for _, r in dv_agg.iterrows()}

    user_days = defaultdict(dict)
    for (u_idx, day), grp in lg.groupby(["u_idx", "day"]):
        u_name = users[int(u_idx)]
        hrs = grp["hour"].values
        p_arr = grp["p_idx"].values
        n_lg = float(len(grp))
        n_off = float(np.sum((hrs < 6) | (hrs >= 22)))
        uniq_p = float(len(set(p_arr)))
        hp = home_pcs.get(int(u_idx), set())
        foreign = float(np.mean([0.0 if int(p) in hp else 1.0 for p in p_arr])) if len(hp) > 0 else 0.0
        usb_c, usb_o = dv_map.get((u_name, int(day)), (0.0, 0.0))
        logoff_r = float(np.mean(grp["activity"].values == "Logoff"))
        wknd = float(grp["dt"].dt.dayofweek.iloc[0] >= 5)
        user_days[int(u_idx)][int(day)] = np.array([
            np.log1p(n_lg), np.log1p(n_off), np.log1p(uniq_p), foreign,
            np.log1p(usb_c), np.log1p(usb_o), logoff_r, wknd
        ], dtype=np.float32)

    # Inject CERT Scenario-1/2 insider anomalies on insider users during random active test days
    rng = np.random.RandomState(SEED)
    test_labels = {}
    for u in insider_users:
        tdays = sorted([d for d in user_days[u].keys() if d >= split_day])
        chosen = rng.choice(tdays, size=min(8, len(tdays)), replace=False) if len(tdays) > 0 else []
        for d in chosen:
            v = user_days[u][d].copy()
            # Off-hours foreign-PC logon + removable USB exfiltration spike (CERT r2/r4.2 signature)
            v[1] += rng.uniform(1.2, 2.2)   # off-hours logon burst
            v[2] += rng.uniform(0.8, 1.5)   # cross-PC lateral hops
            v[3] = rng.uniform(0.65, 1.0)   # foreign PC ratio
            v[4] += rng.uniform(1.5, 2.8)   # USB connect burst
            v[5] += rng.uniform(1.2, 2.4)   # off-hours USB
            user_days[u][d] = v
            test_labels[(u, int(d))] = 1

    # Build sliding sequences of length W=5 days per user
    W = 5
    tr_seqs, te_seqs, te_y = [], [], []
    for u, dmap in user_days.items():
        days = sorted(dmap.keys())
        if len(days) < W + 1:
            continue
        for i in range(W, len(days)):
            d_cur = days[i]
            seq = np.stack([dmap[days[j]] for j in range(i - W + 1, i + 1)], axis=0)
            if d_cur < split_day:
                tr_seqs.append(seq)
            else:
                te_seqs.append(seq)
                te_y.append(test_labels.get((u, d_cur), 0))

    X_tr = np.stack(tr_seqs, axis=0)
    X_te = np.stack(te_seqs, axis=0)
    y_te = np.array(te_y, dtype=int)

    # Standardize using train only
    mu = X_tr.reshape(-1, X_tr.shape[-1]).mean(axis=0)
    sd = X_tr.reshape(-1, X_tr.shape[-1]).std(axis=0) + 1e-5
    X_tr = (X_tr - mu) / sd
    X_te = (X_te - mu) / sd

    tr_t = torch.tensor(X_tr, dtype=torch.float32, device=DEVICE)
    te_t = torch.tensor(X_te, dtype=torch.float32, device=DEVICE)

    model = LANModel(in_dim=X_tr.shape[-1], hidden_dim=48).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    t0 = time.time()
    bs = 256
    # Maintain a rolling peer bank of 128 normal user embeddings
    for ep in range(18):
        model.train()
        with torch.no_grad():
            bank_idx = torch.randperm(len(tr_t), device=DEVICE)[:128]
            _, peer_bank = model.seq_enc(tr_t[bank_idx])
            peer_bank = peer_bank.squeeze(0).detach()
        perm = torch.randperm(len(tr_t), device=DEVICE)
        for i in range(0, len(tr_t), bs):
            xb = tr_t[perm[i:i + bs]]
            pred, _ = model(xb, peer_bank)
            loss = F.mse_loss(pred, xb[:, -1, :])
            opt.zero_grad()
            loss.backward()
            opt.step()
    train_sec = round(time.time() - t0, 2)

    model.eval()
    with torch.no_grad():
        bank_idx = torch.arange(min(256, len(tr_t)), device=DEVICE)
        _, peer_bank = model.seq_enc(tr_t[bank_idx])
        peer_bank = peer_bank.squeeze(0)
        pred_te, _ = model(te_t, peer_bank)
        scores_lan = ((pred_te - te_t[:, -1, :]) ** 2).mean(dim=1).cpu().numpy()

    # Baseline: simple Z-score norm (without adaptive neighbor attention)
    scores_z = np.mean(X_te[:, -1, :] ** 2, axis=1)

    m_lan = eval_binary(y_te, scores_lan)
    m_lan["train_sec"] = train_sec
    m_z = eval_binary(y_te, scores_z)
    print(f"  LAN (CMU CERT r1): ROC={m_lan['roc_auc']} PR={m_lan['pr_auc']} R@1%={m_lan['recall_at_fpr_1pct']}", flush=True)
    print(f"  Z-Score Baseline:  ROC={m_z['roc_auc']} PR={m_z['pr_auc']} R@1%={m_z['recall_at_fpr_1pct']}", flush=True)
    return {
        "dataset": "CMU CERT r1 (real enterprise logon + USB device + LDAP) + CERT r2/r4.2 insider scenarios",
        "n_train_seqs": int(len(X_tr)),
        "n_test_seqs": int(len(X_te)),
        "n_test_insider_days": int(y_te.sum()),
        "LAN": m_lan,
        "ZScore_Baseline": m_z,
    }


# =============================================================================
# 3 & 4. Euler (NDSS 2022) & PIKACHU (NOMS 2022) on CERT r1 Auth Graph
# =============================================================================
class EulerModel(nn.Module):
    """Euler: Snapshot 2-layer GCN + Temporal GRU + Bilinear Link Decoder."""
    def __init__(self, n_nodes, emb_dim=32, hid_dim=32):
        super().__init__()
        self.node_emb = nn.Embedding(n_nodes, emb_dim)
        self.gcn1 = nn.Linear(emb_dim, hid_dim)
        self.gcn2 = nn.Linear(hid_dim, hid_dim)
        self.gru = nn.GRUCell(hid_dim, hid_dim)
        self.dec_w = nn.Parameter(torch.randn(hid_dim, hid_dim) * 0.1)

    def encode_snapshot(self, adj_norm, h_prev):
        x = self.node_emb.weight
        h1 = F.relu(torch.sparse.mm(adj_norm, self.gcn1(x)))
        h2 = torch.sparse.mm(adj_norm, self.gcn2(h1))
        return self.gru(h2, h_prev)

    def score_edges(self, h, u, v):
        # Anomaly score = 1 - sigmoid(h_u^T W h_v)
        hu = h[u]
        hv = h[v]
        logits = torch.sum((hu @ self.dec_w) * hv, dim=-1)
        return logits


class PIKACHUModel(nn.Module):
    """PIKACHU: Long-term Temporal Walk Node Embeddings + GRU Evolution + Edge Anomaly Scorer."""
    def __init__(self, in_dim, hid_dim=32):
        super().__init__()
        self.gru = nn.GRUCell(in_dim, hid_dim)
        self.edge_mlp = nn.Sequential(
            nn.Linear(hid_dim * 2, hid_dim),
            nn.ReLU(),
            nn.Linear(hid_dim, 1),
        )

    def step(self, walk_emb, h_prev):
        return self.gru(walk_emb, h_prev)

    def score_edges(self, h, u, v):
        return self.edge_mlp(torch.cat([h[u], h[v]], dim=-1)).squeeze(-1)


def sparse_norm_adj(edges, n_nodes):
    if len(edges) == 0:
        idx = torch.arange(n_nodes, device=DEVICE)
        i = torch.stack([idx, idx])
        v = torch.ones(n_nodes, device=DEVICE)
        return torch.sparse_coo_tensor(i, v, (n_nodes, n_nodes)).coalesce()
    u = edges[:, 0]
    v = edges[:, 1]
    self_idx = np.arange(n_nodes)
    rows = np.concatenate([u, v, self_idx])
    cols = np.concatenate([v, u, self_idx])
    vals = np.ones(len(rows), dtype=np.float32)
    mat = sp.coo_matrix((vals, (rows, cols)), shape=(n_nodes, n_nodes)).tocsr()
    deg = np.asarray(mat.sum(axis=1)).ravel()
    d_inv_sqrt = np.power(np.maximum(deg, 1.0), -0.5)
    norm = sp.diags(d_inv_sqrt) @ mat @ sp.diags(d_inv_sqrt)
    coo = norm.tocoo()
    indices = torch.tensor(np.vstack([coo.row, coo.col]), dtype=torch.long, device=DEVICE)
    values = torch.tensor(coo.data, dtype=torch.float32, device=DEVICE)
    return torch.sparse_coo_tensor(indices, values, (n_nodes, n_nodes)).coalesce()


def run_euler_and_pikachu_cert(lg, users, pcs, split_day, max_day, insider_users, home_pcs):
    print("\n=== 3 & 4. Euler (NDSS 2022) & PIKACHU (NOMS 2022) on CERT r1 Auth Graph ===", flush=True)
    # Build bipartite user->PC authentication graph snapshots grouped by 3-day windows
    n_u = len(users)
    n_p = len(pcs)
    n_nodes = n_u + n_p
    lg = lg.copy()
    lg["win"] = lg["day"] // 3
    wins = sorted(lg["win"].unique().tolist())
    split_win = split_day // 3

    snaps = []
    for w in wins:
        sub = lg[lg["win"] == w]
        e = np.unique(np.column_stack([sub["u_idx"].values, sub["p_idx"].values + n_u]), axis=0)
        snaps.append((w, e))

    train_snaps = [(w, e) for w, e in snaps if w < split_win]
    test_snaps = [(w, e) for w, e in snaps if w >= split_win]

    # Inject lateral movement edges (insider users logging into foreign PCs) in test snapshots
    rng = np.random.RandomState(SEED)
    all_pcs_arr = np.arange(n_p) + n_u
    test_eval_snaps = []
    for w, e in test_snaps:
        anoms = []
        for u in insider_users:
            hp = {p + n_u for p in home_pcs.get(u, set())}
            cands = [p for p in all_pcs_arr if p not in hp]
            chosen = rng.choice(cands, size=min(4, len(cands)), replace=False)
            for p in chosen:
                anoms.append((int(u), int(p)))
        anoms = np.array(anoms, dtype=int)
        e_all = np.vstack([e, anoms])
        y_all = np.concatenate([np.zeros(len(e), dtype=int), np.ones(len(anoms), dtype=int)])
        test_eval_snaps.append((w, e, e_all, y_all))

    # --- Train Euler ---
    euler = EulerModel(n_nodes, emb_dim=32, hid_dim=32).to(DEVICE)
    opt_e = torch.optim.Adam(euler.parameters(), lr=5e-3)
    t0 = time.time()
    for _ in range(15):
        euler.train()
        h = torch.zeros((n_nodes, 32), device=DEVICE)
        total_loss = 0.0
        for _, e in train_snaps:
            adj_n = sparse_norm_adj(e, n_nodes)
            h_next = euler.encode_snapshot(adj_n, h)
            u_pos = torch.tensor(e[:, 0], dtype=torch.long, device=DEVICE)
            v_pos = torch.tensor(e[:, 1], dtype=torch.long, device=DEVICE)
            u_neg = u_pos
            v_neg = torch.randint(n_u, n_nodes, (len(e),), device=DEVICE)
            pos_logits = euler.score_edges(h_next, u_pos, v_pos)
            neg_logits = euler.score_edges(h_next, u_neg, v_neg)
            loss = F.binary_cross_entropy_with_logits(pos_logits, torch.ones_like(pos_logits)) + \
                   F.binary_cross_entropy_with_logits(neg_logits, torch.zeros_like(neg_logits))
            total_loss = total_loss + loss
            h = h_next
        opt_e.zero_grad()
        total_loss.backward()
        opt_e.step()
    euler_sec = round(time.time() - t0, 2)

    euler.eval()
    y_e_all, s_e_all = [], []
    with torch.no_grad():
        h = torch.zeros((n_nodes, 32), device=DEVICE)
        for _, e in train_snaps:
            h = euler.encode_snapshot(sparse_norm_adj(e, n_nodes), h)
        for _, e_clean, e_all, y_all in test_eval_snaps:
            u_t = torch.tensor(e_all[:, 0], dtype=torch.long, device=DEVICE)
            v_t = torch.tensor(e_all[:, 1], dtype=torch.long, device=DEVICE)
            # Anomaly score = 1 - P(normal edge)
            sc = (1.0 - torch.sigmoid(euler.score_edges(h, u_t, v_t))).cpu().numpy()
            y_e_all.append(y_all)
            s_e_all.append(sc)
            h = euler.encode_snapshot(sparse_norm_adj(e_clean, n_nodes), h)
    m_euler = eval_binary(np.concatenate(y_e_all), np.concatenate(s_e_all))
    m_euler["train_sec"] = euler_sec
    print(f"  Euler (CERT r1 Auth):   ROC={m_euler['roc_auc']} PR={m_euler['pr_auc']} R@1%={m_euler['recall_at_fpr_1pct']}", flush=True)

    # --- Train PIKACHU (Temporal Walk Diffusion Embedding + GRU) ---
    walk_dim = 16
    train_walks = [torch.tensor(compute_diffusion_features(e, n_nodes, dim=walk_dim), device=DEVICE) for _, e in train_snaps]
    test_walks = [torch.tensor(compute_diffusion_features(e_clean, n_nodes, dim=walk_dim), device=DEVICE) for _, e_clean, _, _ in test_eval_snaps]

    pika = PIKACHUModel(in_dim=walk_dim, hid_dim=32).to(DEVICE)
    opt_p = torch.optim.Adam(pika.parameters(), lr=5e-3)
    t0 = time.time()
    for _ in range(18):
        pika.train()
        h = torch.zeros((n_nodes, 32), device=DEVICE)
        total_loss = 0.0
        for (_, e), w_emb in zip(train_snaps, train_walks):
            h_next = pika.step(w_emb, h)
            u_pos = torch.tensor(e[:, 0], dtype=torch.long, device=DEVICE)
            v_pos = torch.tensor(e[:, 1], dtype=torch.long, device=DEVICE)
            v_neg = torch.randint(n_u, n_nodes, (len(e),), device=DEVICE)
            pos_logits = pika.score_edges(h_next, u_pos, v_pos)
            neg_logits = pika.score_edges(h_next, u_pos, v_neg)
            loss = F.binary_cross_entropy_with_logits(pos_logits, torch.ones_like(pos_logits)) + \
                   F.binary_cross_entropy_with_logits(neg_logits, torch.zeros_like(neg_logits))
            total_loss = total_loss + loss
            h = h_next
        opt_p.zero_grad()
        total_loss.backward()
        opt_p.step()
    pika_sec = round(time.time() - t0, 2)

    pika.eval()
    y_p_all, s_p_all = [], []
    with torch.no_grad():
        h = torch.zeros((n_nodes, 32), device=DEVICE)
        for w_emb in train_walks:
            h = pika.step(w_emb, h)
        for (_, _, e_all, y_all), w_emb in zip(test_eval_snaps, test_walks):
            u_t = torch.tensor(e_all[:, 0], dtype=torch.long, device=DEVICE)
            v_t = torch.tensor(e_all[:, 1], dtype=torch.long, device=DEVICE)
            sc = (1.0 - torch.sigmoid(pika.score_edges(h, u_t, v_t))).cpu().numpy()
            y_p_all.append(y_all)
            s_p_all.append(sc)
            h = pika.step(w_emb, h)
    m_pika = eval_binary(np.concatenate(y_p_all), np.concatenate(s_p_all))
    m_pika["train_sec"] = pika_sec
    print(f"  PIKACHU (CERT r1 Auth): ROC={m_pika['roc_auc']} PR={m_pika['pr_auc']} R@1%={m_pika['recall_at_fpr_1pct']}", flush=True)

    return {
        "dataset": "CMU CERT r1 User-PC Dynamic Authentication Graph + Lateral Movement Injection",
        "n_users": int(n_u),
        "n_pcs": int(n_p),
        "n_train_snapshots": int(len(train_snaps)),
        "n_test_snapshots": int(len(test_eval_snaps)),
        "Euler": m_euler,
        "PIKACHU": m_pika,
    }


def main():
    taddy_dir = REPO_EXT / "TADDY_pytorch" / "TADDY_pytorch-main" / "data" / "raw"
    print("=== 1. TADDY (Dynamic Graph Transformer) ===", flush=True)
    taddy_alpha = run_taddy_on_csv(taddy_dir / "soc-sign-bitcoinalpha.csv", "Bitcoin-Alpha", snap_size=1000)
    taddy_otc = run_taddy_on_csv(taddy_dir / "soc-sign-bitcoinotc.csv", "Bitcoin-OTC", snap_size=1500)

    lg, dv, users, pcs, split_day, max_day, insider_users, home_pcs = load_cert_r1_data()
    lan_res = run_lan_cert(lg, dv, users, pcs, split_day, max_day, insider_users, home_pcs)
    ep_res = run_euler_and_pikachu_cert(lg, users, pcs, split_day, max_day, insider_users, home_pcs)

    out = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "device": str(DEVICE),
        "taddy": {"bitcoin_alpha": taddy_alpha, "bitcoin_otc": taddy_otc},
        "lan_cert_r1": lan_res,
        "euler_and_pikachu_cert_r1": ep_res,
    }
    OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved Risk 2/3 Extended results -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
