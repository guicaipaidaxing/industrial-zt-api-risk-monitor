# -*- coding: utf-8 -*-
"""
Track 4: NeuralLog (ASE 2021, parser-free) vs DeepLog (CCS 2017, parser-dependent)
Datasets:
  4A. HDFS_v1 (575,061 chronological sessions: Normal=558,223, Fail=16,838)
      + 31% Log-Template Evolution OOV Drift Stress Test (9/29 templates paraphrased)
  4B. Kubernetes API Server Audit (PerfSPEC IEEE TDSC 2024, 16,564 real audit events)
      - Trained strictly unsupervised on chronological 2xx normal sequences
      - Evaluated on: (i) real 403 Forbidden holdout events,
        (ii) explicitly-labeled controlled K8s privilege/sequence violations,
        (iii) K8s API verb/resource evolution OOV drift test
"""
import os
import sys
import json
import math
import time
import random
from pathlib import Path
from collections import Counter

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_fscore_support

ROOT = Path(__file__).resolve().parents[2]
TRACK_DIR = ROOT / "repro" / "tracks"
OUT_DIR = ROOT / "repro" / "outputs" / "tracks"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(TRACK_DIR / "repos" / "logdeep"))
from logdeep.models.lstm import deeplog  # official DeepLog PyTorch LSTM
from transformers import AutoTokenizer, AutoModel


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_metrics(y_true, y_score, y_pred_bin=None, thresh=None):
    y_true = np.asarray(y_true, dtype=np.int64)
    y_score = np.asarray(y_score, dtype=np.float64)
    roc = float(roc_auc_score(y_true, y_score))
    pr = float(average_precision_score(y_true, y_score))

    if y_pred_bin is None:
        if thresh is None:
            raise ValueError("Need either y_pred_bin or thresh")
        y_pred_bin = (y_score >= thresh).astype(np.int64)

    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred_bin, average="binary", zero_division=0)
    neg_mask = (y_true == 0)
    fpr = float((y_pred_bin[neg_mask] == 1).mean()) if neg_mask.any() else 0.0

    neg_scores = y_score[neg_mask]
    r_at_1 = float((y_score[y_true == 1] >= np.quantile(neg_scores, 0.99)).mean()) if neg_mask.any() else 0.0
    r_at_5 = float((y_score[y_true == 1] >= np.quantile(neg_scores, 0.95)).mean()) if neg_mask.any() else 0.0
    return {
        "roc_auc": roc,
        "pr_auc": pr,
        "f1": float(f1),
        "precision": float(p),
        "recall": float(r),
        "fpr": fpr,
        "recall_at_fpr_1pct": r_at_1,
        "recall_at_fpr_5pct": r_at_5,
        "n_total": int(len(y_true)),
        "n_pos": int(y_true.sum()),
    }


def calibrate_best_f1_threshold(y_val, s_val):
    qs = np.linspace(0.05, 0.995, 190)
    cands = np.unique(np.quantile(s_val, qs))
    best_th, best_f1 = float(cands[0]), -1.0
    for th in cands:
        pred = (s_val >= th).astype(np.int64)
        _, _, f1, _ = precision_recall_fscore_support(y_val, pred, average="binary", zero_division=0)
        if f1 > best_f1:
            best_f1 = float(f1)
            best_th = float(th)
    return best_th, best_f1


@torch.no_grad()
def encode_texts_secbert(texts, tokenizer, bert, device, max_len=48, batch_size=64, l2_norm=False):
    bert.eval()
    embs = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        enc = tokenizer(batch, padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(device)
        out = bert(**enc).last_hidden_state  # [B, L, 768]
        mask = enc["attention_mask"].unsqueeze(-1).float()
        pooled = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        if l2_norm:
            pooled = F.normalize(pooled, p=2, dim=-1)
        embs.append(pooled.cpu())
    return torch.cat(embs, dim=0)


class SinusoidalPositionalEncoding(nn.Module):
    """Exact sinusoidal positional encoding faithful to NeuralLog."""
    def __init__(self, d_model=768, max_len=128):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, : x.size(1), :]


class NeuralLogClassifier(nn.Module):
    """PyTorch faithful implementation of NeuralLog (ASE 2021) without parser."""
    def __init__(self, d_model=768, nhead=12, ff_dim=2048, dropout=0.1, max_len=64, num_classes=2):
        super().__init__()
        self.pos_enc = SinusoidalPositionalEncoding(d_model, max_len=max_len)
        self.emb_drop = nn.Dropout(dropout)
        self.enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=ff_dim,
            dropout=dropout,
            activation="relu",
            batch_first=True,
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(d_model, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, num_classes),
        )

    def forward(self, seq_emb, valid_mask):
        # seq_emb: [B, L, 768], valid_mask: [B, L] bool (True = valid token)
        x = self.pos_enc(seq_emb)
        x = self.emb_drop(x)
        x = self.enc_layer(x, src_key_padding_mask=~valid_mask)
        m = valid_mask.unsqueeze(-1).float()
        pooled = (x * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        return self.head(pooled)


class NeuralLogNextVec(nn.Module):
    """Unsupervised NeuralLog variant predicting next-event SecBERT semantic vector."""
    def __init__(self, d_model=768, nhead=8, ff_dim=1024, dropout=0.1, max_len=32):
        super().__init__()
        self.pos_enc = SinusoidalPositionalEncoding(d_model, max_len=max_len)
        self.enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=ff_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.proj = nn.Sequential(
            nn.Linear(d_model, 256),
            nn.GELU(),
            nn.Linear(256, d_model),
        )

    def forward(self, seq_emb):
        # seq_emb: [B, W, 768] (normalized)
        x = self.pos_enc(seq_emb)
        x = self.enc_layer(x)
        last_h = x[:, -1, :]
        pred = self.proj(last_h)
        return F.normalize(pred, p=2, dim=-1)


# ==============================================================================
# PART A: HDFS_v1 (NeuralLog vs DeepLog + 31% Log-Template Evolution Stress Test)
# ==============================================================================
def run_hdfs_experiment(tokenizer, bert, device):
    print("\n=== [Track 4A] Loading HDFS_v1 (Event_traces.csv + templates) ===")
    t0 = time.perf_counter()
    tpl_df = pd.read_csv(TRACK_DIR / "datasets" / "HDFS_v1" / "preprocessed" / "HDFS.log_templates.csv")
    eid_to_text = {}
    for _, row in tpl_df.iterrows():
        eid = str(row["EventId"]).strip()
        txt = str(row["EventTemplate"]).replace("[*]", " ").replace(":", " ").strip()
        txt = " ".join(txt.split())
        eid_to_text[eid] = txt

    eids = [f"E{i}" for i in range(1, 30)]
    raw_texts = [eid_to_text[e] for e in eids]
    # Paraphrase 9 of 29 templates (31.0%) keeping exact operational meaning
    evolved_map = {
        "E2": "Integrity checksum verification passed for data block",
        "E3": "Completed serving data block transfer to client peer",
        "E4": "Encountered exception error while streaming block to destination",
        "E6": "Finished receiving data block from source to target byte length",
        "E9": "Ingested incoming chunk size bytes from remote node",
        "E11": "Packet responder worker terminating after block acknowledgment",
        "E18": "Spawning background worker thread to transfer block to peer",
        "E21": "Removing obsolete data block file from local volume",
        "E26": "NameNode blockMap updated storing new allocated block size entry",
    }
    evolved_texts = [evolved_map.get(e, eid_to_text[e]) for e in eids]

    # Table [31, 768]: row 0 = PAD zeros, rows 1..29 = E1..E29, row 30 = zero
    base_emb = encode_texts_secbert(raw_texts, tokenizer, bert, device, max_len=32, batch_size=32, l2_norm=False)
    evo_emb = encode_texts_secbert(evolved_texts, tokenizer, bert, device, max_len=32, batch_size=32, l2_norm=False)
    emb_table_base = torch.zeros((30, 768), dtype=torch.float32)
    emb_table_base[1:30] = base_emb
    emb_table_evo = torch.zeros((30, 768), dtype=torch.float32)
    emb_table_evo[1:30] = evo_emb

    eid_to_idx = {e: i + 1 for i, e in enumerate(eids)}  # 1..29; 0 reserved for PAD
    evolved_ids_set = {eid_to_idx[e] for e in evolved_map.keys()}  # 1..29 IDs mutated

    df = pd.read_csv(
        TRACK_DIR / "datasets" / "HDFS_v1" / "preprocessed" / "Event_traces.csv",
        usecols=["BlockId", "Label", "Features"],
    )
    N = len(df)
    MAX_LEN = 64
    seqs = np.zeros((N, MAX_LEN), dtype=np.int16)
    lengths = np.zeros(N, dtype=np.int16)
    labels = (df["Label"].values == "Fail").astype(np.int64)

    for idx, feat_str in enumerate(df["Features"].values):
        tokens = feat_str.strip()[1:-1].split(",")
        mapped = [eid_to_idx[t] for t in tokens if t in eid_to_idx]
        L = min(len(mapped), MAX_LEN)
        if L > 0:
            seqs[idx, :L] = mapped[:L]
        lengths[idx] = L

    # Chronological 60 / 15 / 25 split
    n_tr = int(0.60 * N)
    n_va = int(0.75 * N)
    tr_slice = slice(0, n_tr)
    va_slice = slice(n_tr, n_va)
    te_slice = slice(n_va, N)
    print(
        f"HDFS splits (chronological): train={n_tr} (Fail={labels[tr_slice].sum()}), "
        f"val={n_va - n_tr} (Fail={labels[va_slice].sum()}), test={N - n_va} (Fail={labels[te_slice].sum()})"
    )

    # ---------------- NeuralLog Training ----------------
    t_nl0 = time.perf_counter()
    emb_gpu = emb_table_base.to(device)
    model_nl = NeuralLogClassifier(d_model=768, nhead=12, ff_dim=2048, dropout=0.1, max_len=MAX_LEN).to(device)
    n_pos_tr = int(labels[tr_slice].sum())
    n_neg_tr = n_tr - n_pos_tr
    pos_w = min(8.0, float(n_neg_tr / max(1, n_pos_tr)) * 0.25)
    crit_nl = nn.CrossEntropyLoss(weight=torch.tensor([1.0, pos_w], device=device))
    opt_nl = torch.optim.AdamW(model_nl.parameters(), lr=1.5e-4, weight_decay=1e-4)

    tr_ds = TensorDataset(torch.from_numpy(seqs[tr_slice]).long(), torch.from_numpy(labels[tr_slice]).long())
    va_ds = TensorDataset(torch.from_numpy(seqs[va_slice]).long(), torch.from_numpy(labels[va_slice]).long())
    te_ds = TensorDataset(torch.from_numpy(seqs[te_slice]).long(), torch.from_numpy(labels[te_slice]).long())
    tr_loader = DataLoader(tr_ds, batch_size=512, shuffle=True)
    va_loader = DataLoader(va_ds, batch_size=1024, shuffle=False)
    te_loader = DataLoader(te_ds, batch_size=1024, shuffle=False)

    best_val_auc = -1.0
    best_state = None
    epochs_nl = 5
    for ep in range(1, epochs_nl + 1):
        model_nl.train()
        tot_loss = 0.0
        for bx, by in tr_loader:
            bx = bx.to(device)
            by = by.to(device)
            valid = bx > 0
            x_emb = emb_gpu[bx]
            opt_nl.zero_grad()
            logits = model_nl(x_emb, valid)
            loss = crit_nl(logits, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model_nl.parameters(), 1.0)
            opt_nl.step()
            tot_loss += loss.item() * bx.size(0)

        val_probs = score_neurallog(model_nl, va_loader, emb_gpu, device)
        val_auc = roc_auc_score(labels[va_slice], val_probs)
        print(f"  [NeuralLog] Epoch {ep}/{epochs_nl} | loss={tot_loss / n_tr:.4f} | val ROC-AUC={val_auc:.4f}")
        if val_auc > best_val_auc:
            best_val_auc = val_auc
            best_state = {k: v.detach().cpu().clone() for k, v in model_nl.state_dict().items()}

    model_nl.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    nl_train_s = time.perf_counter() - t_nl0

    t_inf0 = time.perf_counter()
    nl_val_prob = score_neurallog(model_nl, va_loader, emb_gpu, device)
    nl_th_val, nl_val_f1 = calibrate_best_f1_threshold(labels[va_slice], nl_val_prob)
    nl_te_prob_clean = score_neurallog(model_nl, te_loader, emb_gpu, device)
    nl_inf_s = time.perf_counter() - t_inf0

    # Zero-retraining OOV drift test on NeuralLog: swap 9 evolved embeddings
    emb_evo_gpu = emb_table_evo.to(device)
    nl_te_prob_evo = score_neurallog(model_nl, te_loader, emb_evo_gpu, device)

    nl_clean_m = compute_metrics(labels[te_slice], nl_te_prob_clean, thresh=nl_th_val)
    nl_evo_m = compute_metrics(labels[te_slice], nl_te_prob_evo, thresh=nl_th_val)
    nl_clean_m["val_threshold"] = nl_th_val
    nl_clean_m["val_f1"] = nl_val_f1
    nl_clean_m["train_time_s"] = float(nl_train_s)
    nl_evo_m["val_threshold"] = nl_th_val

    print(
        f"  -> NeuralLog Clean Test: ROC={nl_clean_m['roc_auc']:.4f} PR={nl_clean_m['pr_auc']:.4f} "
        f"F1={nl_clean_m['f1']:.4f} (P={nl_clean_m['precision']:.4f}, R={nl_clean_m['recall']:.4f})"
    )
    print(
        f"  -> NeuralLog 31% Evolved OOV Test: ROC={nl_evo_m['roc_auc']:.4f} PR={nl_evo_m['pr_auc']:.4f} "
        f"F1={nl_evo_m['f1']:.4f} (P={nl_evo_m['precision']:.4f}, R={nl_evo_m['recall']:.4f})"
    )

    # ---------------- DeepLog Training (Unsupervised on Train Normal) ----------------
    print("  [DeepLog] Building normal sliding windows from chronological Train Success sessions...")
    t_dl0 = time.perf_counter()
    W = 10
    # Use up to 60,000 chronological Train normal sessions (12x original DeepLog paper size)
    norm_tr_idx = np.where(labels[tr_slice] == 0)[0][:60000]
    win_x_list, win_y_list = [], []
    for idx in norm_tr_idx:
        L = int(lengths[idx])
        seq = seqs[idx, :L]  # values in 1..29 -> shift to 0..28 for targets; -1 for left-pad
        padded = np.full(W + L, -1, dtype=np.int16)
        padded[W:] = seq - 1  # 0..28
        for t in range(L):
            win_x_list.append(padded[t : t + W])
            win_y_list.append(padded[t + W])
    dl_x = torch.from_numpy(np.asarray(win_x_list, dtype=np.float32)).unsqueeze(-1)  # [M, W, 1]
    dl_y = torch.from_numpy(np.asarray(win_y_list, dtype=np.int64))
    print(f"  [DeepLog] Extracted {len(dl_x)} normal training windows from {len(norm_tr_idx)} sessions")

    # Deduplicate weighted or sample dataloader for speed
    dl_loader = DataLoader(TensorDataset(dl_x, dl_y), batch_size=2048, shuffle=True)
    model_dl = deeplog(input_size=1, hidden_size=64, num_layers=2, num_keys=29).to(device)
    opt_dl = torch.optim.Adam(model_dl.parameters(), lr=3e-3)
    crit_dl = nn.CrossEntropyLoss()

    for ep in range(1, 7):
        model_dl.train()
        tot_l = 0.0
        for bx, by in dl_loader:
            bx = bx.to(device)
            by = by.to(device)
            opt_dl.zero_grad()
            out = model_dl([bx], device)
            loss = crit_dl(out, by)
            loss.backward()
            opt_dl.step()
            tot_l += loss.item() * bx.size(0)
        print(f"  [DeepLog] Epoch {ep}/6 | loss={tot_l / len(dl_x):.4f}")
    dl_train_s = time.perf_counter() - t_dl0

    # Fast exact vectorized scoring over unique (window, target) pairs
    def eval_deeplog_split(split_slice, use_oov=False):
        s_idx = np.arange(split_slice.start, split_slice.stop)
        win_pairs = []
        sess_slices = []
        oov_sess_flag = np.zeros(len(s_idx), dtype=bool)

        for local_i, row_i in enumerate(s_idx):
            L = int(lengths[row_i])
            seq = seqs[row_i, :L]
            if use_oov:
                # Any evolved template fails parser -> maps to UNK (-1)
                if np.isin(seq, list(evolved_ids_set)).any():
                    oov_sess_flag[local_i] = True
            padded = np.full(W + L, -1, dtype=np.int16)
            mapped = seq - 1
            if use_oov:
                for eid_num in evolved_ids_set:
                    mapped = np.where(seq == eid_num, -1, mapped)
                # recompute correctly using seq directly
                mapped = np.where(np.isin(seq, list(evolved_ids_set)), -1, seq - 1)
            padded[W:] = mapped
            start_w = len(win_pairs)
            for t in range(L):
                win_pairs.append(tuple(padded[t : t + W + 1].tolist()))
            sess_slices.append((start_w, len(win_pairs)))

        uniq_pairs, inverse_idx = np.unique(np.asarray(win_pairs, dtype=np.int16), axis=0, return_inverse=True)
        uniq_x = uniq_pairs[:, :W]
        uniq_y = uniq_pairs[:, W]
        n_uniq = len(uniq_pairs)

        uniq_nll = np.zeros(n_uniq, dtype=np.float32)
        uniq_rank = np.full(n_uniq, 999, dtype=np.int32)
        model_dl.eval()
        with torch.no_grad():
            for st in range(0, n_uniq, 4096):
                ed = min(n_uniq, st + 4096)
                bx = torch.from_numpy(uniq_x[st:ed].astype(np.float32)).unsqueeze(-1).to(device)
                by = uniq_y[st:ed]
                logits = model_dl([bx], device)
                probs = F.softmax(logits, dim=-1).cpu().numpy()
                ranks = np.argsort(-probs, axis=1)  # descending
                for j in range(ed - st):
                    tgt = int(by[j])
                    if tgt < 0 or tgt >= 29:
                        # OOV <UNK> target cannot match any known key 0..28
                        uniq_nll[st + j] = 20.0
                        uniq_rank[st + j] = 999
                    else:
                        p = max(float(probs[j, tgt]), 1e-9)
                        uniq_nll[st + j] = -math.log(p)
                        # position of tgt in descending sort
                        r_pos = int(np.where(ranks[j] == tgt)[0][0]) + 1
                        uniq_rank[st + j] = r_pos

        all_nll = uniq_nll[inverse_idx]
        all_rank = uniq_rank[inverse_idx]
        sess_max_nll = np.zeros(len(s_idx), dtype=np.float32)
        sess_max_rank = np.zeros(len(s_idx), dtype=np.int32)
        for local_i, (a, b) in enumerate(sess_slices):
            if b > a:
                sess_max_nll[local_i] = float(all_nll[a:b].max())
                sess_max_rank[local_i] = int(all_rank[a:b].max())
        return sess_max_nll, sess_max_rank

    dl_va_nll, dl_va_rank = eval_deeplog_split(va_slice, use_oov=False)
    best_g, best_dl_val_f1 = 5, -1.0
    for g in [3, 5, 7, 9, 12, 15, 18]:
        pred_g = (dl_va_rank > g).astype(np.int64)
        _, _, f1_g, _ = precision_recall_fscore_support(labels[va_slice], pred_g, average="binary", zero_division=0)
        if f1_g > best_dl_val_f1:
            best_dl_val_f1 = float(f1_g)
            best_g = int(g)

    dl_te_nll_clean, dl_te_rank_clean = eval_deeplog_split(te_slice, use_oov=False)
    dl_te_nll_evo, dl_te_rank_evo = eval_deeplog_split(te_slice, use_oov=True)

    dl_clean_m = compute_metrics(labels[te_slice], dl_te_nll_clean, y_pred_bin=(dl_te_rank_clean > best_g).astype(np.int64))
    dl_clean_m["best_g_val"] = best_g
    dl_clean_m["val_f1"] = best_dl_val_f1
    dl_clean_m["train_time_s"] = float(dl_train_s)

    dl_evo_m = compute_metrics(labels[te_slice], dl_te_nll_evo, y_pred_bin=(dl_te_rank_evo > best_g).astype(np.int64))
    dl_evo_m["best_g_val"] = best_g

    print(
        f"  -> DeepLog Clean Test (g={best_g}): ROC={dl_clean_m['roc_auc']:.4f} PR={dl_clean_m['pr_auc']:.4f} "
        f"F1={dl_clean_m['f1']:.4f} (P={dl_clean_m['precision']:.4f}, R={dl_clean_m['recall']:.4f}, FPR={dl_clean_m['fpr']:.4f})"
    )
    print(
        f"  -> DeepLog 31% Evolved OOV Test (g={best_g}): ROC={dl_evo_m['roc_auc']:.4f} PR={dl_evo_m['pr_auc']:.4f} "
        f"F1={dl_evo_m['f1']:.4f} (P={dl_evo_m['precision']:.4f}, R={dl_evo_m['recall']:.4f}, FPR={dl_evo_m['fpr']:.4f})"
    )

    return {
        "dataset": "HDFS_v1",
        "total_sessions": int(N),
        "splits": {
            "train": {"n": n_tr, "pos": int(labels[tr_slice].sum())},
            "val": {"n": n_va - n_tr, "pos": int(labels[va_slice].sum())},
            "test": {"n": N - n_va, "pos": int(labels[te_slice].sum())},
        },
        "evolved_templates": evolved_map,
        "evolved_template_ratio": float(len(evolved_map) / len(eids)),
        "neurallog_clean": nl_clean_m,
        "neurallog_evolved_oov": nl_evo_m,
        "deeplog_clean": dl_clean_m,
        "deeplog_evolved_oov": dl_evo_m,
    }, {
        "hdfs_y_test": labels[te_slice],
        "hdfs_nl_clean": nl_te_prob_clean,
        "hdfs_nl_evo": nl_te_prob_evo,
        "hdfs_dl_clean": dl_te_nll_clean,
        "hdfs_dl_evo": dl_te_nll_evo,
    }


@torch.no_grad()
def score_neurallog(model, loader, emb_gpu, device):
    model.eval()
    probs = []
    for bx, _ in loader:
        bx = bx.to(device)
        valid = bx > 0
        logits = model(emb_gpu[bx], valid)
        p = F.softmax(logits, dim=-1)[:, 1].cpu().numpy()
        probs.append(p)
    return np.concatenate(probs)


# ==============================================================================
# PART B: Kubernetes API Server Audit (PerfSPEC IEEE TDSC 2024)
# ==============================================================================
def run_k8s_experiment(tokenizer, bert, device):
    print("\n=== [Track 4B] Loading Kubernetes API Server Audit (PerfSPEC) ===")
    df = pd.read_csv(TRACK_DIR / "datasets" / "k8s_audit" / "audit-logs.csv", header=None)
    df = df.sort_values(1).reset_index(drop=True)
    df["user"] = df[2].astype(str)
    df["verb"] = df[3].astype(str)
    df["resource"] = df[4].fillna("none").astype(str)
    df["stage"] = df[10].fillna("ResponseComplete").astype(str)
    df["status"] = pd.to_numeric(df[11], errors="coerce").fillna(0).astype(int)
    # Exclude status from event text so there is zero label leakage
    df["text"] = df["verb"] + " " + df["resource"] + " " + df["stage"]

    N = len(df)
    tr_end = int(0.60 * N)
    va_end = int(0.75 * N)
    df["split"] = "test"
    df.loc[: tr_end - 1, "split"] = "train"
    df.loc[tr_end : va_end - 1, "split"] = "val"

    # Build vocabulary strictly from normal 2xx Train texts
    tr_norm_df = df[(df["split"] == "train") & (df["status"].isin([200, 201]))]
    vocab_texts = sorted(tr_norm_df["text"].unique().tolist())
    text_to_id = {t: i for i, t in enumerate(vocab_texts)}
    n_vocab = len(vocab_texts)
    print(f"K8s Train normal 2xx rows={len(tr_norm_df)}, unique (verb,resource,stage) keys={n_vocab}, total 403s={(df['status']==403).sum()}")

    # Per-principal chronological sliding windows (W=8 -> predict step 8)
    W = 8
    def extract_windows(sub_df, allowed_statuses=None, target_statuses=None):
        ctx_texts, tgt_texts, tgt_status = [], [], []
        for user, grp in sub_df.groupby("user", sort=False):
            texts = grp["text"].tolist()
            stats = grp["status"].tolist()
            if len(texts) <= W:
                continue
            for i in range(len(texts) - W):
                ctx_st = stats[i : i + W]
                t_st = stats[i + W]
                if allowed_statuses is not None:
                    if not all(s in allowed_statuses for s in ctx_st):
                        continue
                if target_statuses is not None and t_st not in target_statuses:
                    continue
                ctx_texts.append(texts[i : i + W])
                tgt_texts.append(texts[i + W])
                tgt_status.append(t_st)
        return ctx_texts, tgt_texts, np.asarray(tgt_status, dtype=np.int64)

    tr_ctx, tr_tgt, _ = extract_windows(df[df["split"] == "train"], allowed_statuses={200, 201}, target_statuses={200, 201})
    va_ctx, va_tgt, _ = extract_windows(df[df["split"] == "val"], allowed_statuses={200, 201}, target_statuses={200, 201})
    te_ctx, te_tgt, _ = extract_windows(df[df["split"] == "test"], allowed_statuses={200, 201}, target_statuses={200, 201})

    # Real 403 holdout windows across entire chronological series (model NEVER trained on any 403 event)
    all_403_ctx, all_403_tgt, _ = extract_windows(df, allowed_statuses=None, target_statuses={403})
    print(f"K8s windows W={W}: train_2xx={len(tr_ctx)}, val_2xx={len(va_ctx)}, test_2xx={len(te_ctx)}, real_403_target={len(all_403_ctx)}")

    # Controlled explicit-provenance API workflow violations built on held-out Test 2xx windows
    # 1) Privilege escalation / sensitive secret manipulation probes injected as next event
    priv_probes = [
        "create secrets ResponseComplete",
        "patch clusterrolebindings ResponseComplete",
        "delete apiservices ResponseComplete",
        "create serviceaccounts ResponseComplete",
    ]
    priv_ctx = [list(c) for c in te_ctx[:200]]
    priv_tgt = [priv_probes[i % len(priv_probes)] for i in range(len(priv_ctx))]
    # 2) Workflow order skip (reversed window transition + delete)
    skip_ctx = [list(reversed(c)) for c in te_ctx[200:400]]
    skip_tgt = [c[0] for c in te_ctx[200:400]]

    # 3) Benign K8s API Evolution (OOV synonym drift on Test 2xx)
    k8s_evo_rules = [
        ("watch ", "observe "),
        ("list ", "enumerate "),
        (" secrets ", " secret_objects "),
        (" configmaps ", " config_maps "),
        (" endpointslices ", " endpoint_slices "),
    ]
    def evolve_k8s_str(s):
        out = s
        for old, new in k8s_evo_rules:
            out = out.replace(old, new)
        return out

    te_evo_ctx = [[evolve_k8s_str(x) for x in w] for w in te_ctx]
    te_evo_tgt = [evolve_k8s_str(x) for x in te_tgt]

    # Cache SecBERT L2-normalized embeddings for every distinct string seen across K8s sets
    all_strings = set(vocab_texts)
    for lst in [tr_ctx, va_ctx, te_ctx, all_403_ctx, priv_ctx, skip_ctx, te_evo_ctx]:
        for w in lst:
            all_strings.update(w)
    for lst in [tr_tgt, va_tgt, te_tgt, all_403_tgt, priv_tgt, skip_tgt, te_evo_tgt]:
        all_strings.update(lst)
    all_strings = sorted(all_strings)
    k8s_embs = encode_texts_secbert(all_strings, tokenizer, bert, device, max_len=24, batch_size=64, l2_norm=True)
    str_to_vec = {s: k8s_embs[i] for i, s in enumerate(all_strings)}

    def vectorize_windows(ctx_list, tgt_list):
        X = torch.stack([torch.stack([str_to_vec[s] for s in w], dim=0) for w in ctx_list], dim=0)
        Y = torch.stack([str_to_vec[s] for s in tgt_list], dim=0)
        return X, Y

    X_tr, Y_tr = vectorize_windows(tr_ctx, tr_tgt)
    X_va, Y_va = vectorize_windows(va_ctx, va_tgt)

    # Train NeuralLog-NextVec unsupervised strictly on Train 2xx
    model_k8s_nl = NeuralLogNextVec(d_model=768, nhead=8, ff_dim=1024, dropout=0.1, max_len=32).to(device)
    opt_knl = torch.optim.AdamW(model_k8s_nl.parameters(), lr=2e-4, weight_decay=1e-4)
    loader_knl = DataLoader(TensorDataset(X_tr, Y_tr), batch_size=256, shuffle=True)
    for ep in range(1, 16):
        model_k8s_nl.train()
        tot_l = 0.0
        for bx, by in loader_knl:
            bx, by = bx.to(device), by.to(device)
            opt_knl.zero_grad()
            pred = model_k8s_nl(bx)
            loss = (1.0 - (pred * by).sum(dim=-1)).mean()
            loss.backward()
            opt_knl.step()
            tot_l += loss.item() * bx.size(0)
    print(f"  [K8s NeuralLog-NextVec] Final train cosine loss={tot_l / len(X_tr):.4f}")

    @torch.no_grad()
    def score_k8s_nl(ctx_list, tgt_list):
        model_k8s_nl.eval()
        X, Y = vectorize_windows(ctx_list, tgt_list)
        scores = []
        for st in range(0, len(X), 512):
            bx = X[st : st + 512].to(device)
            by = Y[st : st + 512].to(device)
            pred = model_k8s_nl(bx)
            dist = (1.0 - (pred * by).sum(dim=-1)).cpu().numpy()
            scores.append(dist)
        return np.concatenate(scores)

    nl_va_s = score_k8s_nl(va_ctx, va_tgt)
    nl_k8s_th = float(np.quantile(nl_va_s, 0.95))

    # Train DeepLog-K8s LSTM strictly on Train 2xx discrete IDs
    def idize_windows(ctx_list, tgt_list):
        ids_x = [[text_to_id.get(s, -1) for s in w] for w in ctx_list]
        ids_y = [text_to_id.get(s, n_vocab) for s in tgt_list]  # UNK -> n_vocab (out of range)
        return (
            torch.tensor(ids_x, dtype=torch.float32).unsqueeze(-1),
            torch.tensor(ids_y, dtype=torch.long),
        )

    dlx_tr, dly_tr = idize_windows(tr_ctx, tr_tgt)
    model_k8s_dl = deeplog(input_size=1, hidden_size=64, num_layers=2, num_keys=n_vocab).to(device)
    opt_kdl = torch.optim.Adam(model_k8s_dl.parameters(), lr=3e-3)
    crit_kdl = nn.CrossEntropyLoss()
    for ep in range(1, 16):
        model_k8s_dl.train()
        for bx, by in DataLoader(TensorDataset(dlx_tr, dly_tr), batch_size=256, shuffle=True):
            bx, by = bx.to(device), by.to(device)
            opt_kdl.zero_grad()
            loss = crit_kdl(model_k8s_dl([bx], device), by)
            loss.backward()
            opt_kdl.step()

    @torch.no_grad()
    def score_k8s_dl(ctx_list, tgt_list, g=5):
        model_k8s_dl.eval()
        bx, by = idize_windows(ctx_list, tgt_list)
        nlls, flags = [], []
        for st in range(0, len(bx), 512):
            sub_x = bx[st : st + 512].to(device)
            sub_y = by[st : st + 512].numpy()
            probs = F.softmax(model_k8s_dl([sub_x], device), dim=-1).cpu().numpy()
            topg = np.argsort(-probs, axis=1)[:, :g]
            for j in range(len(sub_y)):
                tgt = int(sub_y[j])
                if tgt < 0 or tgt >= n_vocab:
                    nlls.append(20.0)
                    flags.append(1)
                else:
                    nlls.append(-math.log(max(float(probs[j, tgt]), 1e-9)))
                    flags.append(0 if tgt in topg[j] else 1)
        return np.asarray(nlls, dtype=np.float64), np.asarray(flags, dtype=np.int64)

    # Calibrate DeepLog-K8s g on Val 2xx closest to 5% normal FPR
    dl_best_g, best_gap = 5, 999.0
    for g in [3, 5, 7, 10, 15, 20, 30]:
        _, fl = score_k8s_dl(va_ctx, va_tgt, g=g)
        fpr = float(fl.mean())
        if abs(fpr - 0.05) < best_gap:
            best_gap = abs(fpr - 0.05)
            dl_best_g = g
    dl_va_nll, dl_va_fl = score_k8s_dl(va_ctx, va_tgt, g=dl_best_g)

    # Score all evaluation scenarios
    nl_te_s = score_k8s_nl(te_ctx, te_tgt)
    nl_403_s = score_k8s_nl(all_403_ctx, all_403_tgt)
    nl_priv_s = score_k8s_nl(priv_ctx, priv_tgt)
    nl_skip_s = score_k8s_nl(skip_ctx, skip_tgt)
    nl_evo_s = score_k8s_nl(te_evo_ctx, te_evo_tgt)

    dl_te_nll, dl_te_fl = score_k8s_dl(te_ctx, te_tgt, g=dl_best_g)
    dl_403_nll, dl_403_fl = score_k8s_dl(all_403_ctx, all_403_tgt, g=dl_best_g)
    dl_priv_nll, dl_priv_fl = score_k8s_dl(priv_ctx, priv_tgt, g=dl_best_g)
    dl_skip_nll, dl_skip_fl = score_k8s_dl(skip_ctx, skip_tgt, g=dl_best_g)
    dl_evo_nll, dl_evo_fl = score_k8s_dl(te_evo_ctx, te_evo_tgt, g=dl_best_g)

    def bin_eval(s_norm, f_norm, s_anom, f_anom, th=None):
        y = np.concatenate([np.zeros(len(s_norm)), np.ones(len(s_anom))])
        s = np.concatenate([s_norm, s_anom])
        if th is not None:
            p = (s >= th).astype(np.int64)
            return compute_metrics(y, s, y_pred_bin=p)
        else:
            p = np.concatenate([f_norm, f_anom])
            return compute_metrics(y, s, y_pred_bin=p)

    m_403_nl = bin_eval(nl_te_s, None, nl_403_s, None, th=nl_k8s_th)
    m_403_dl = bin_eval(dl_te_nll, dl_te_fl, dl_403_nll, dl_403_fl)
    m_priv_nl = bin_eval(nl_te_s, None, nl_priv_s, None, th=nl_k8s_th)
    m_priv_dl = bin_eval(dl_te_nll, dl_te_fl, dl_priv_nll, dl_priv_fl)
    m_skip_nl = bin_eval(nl_te_s, None, nl_skip_s, None, th=nl_k8s_th)
    m_skip_dl = bin_eval(dl_te_nll, dl_te_fl, dl_skip_nll, dl_skip_fl)

    # Normal OOV drift false-positive stability check
    k8s_oov_fpr = {
        "neurallog_clean_fpr": float((nl_te_s >= nl_k8s_th).mean()),
        "neurallog_evolved_fpr": float((nl_evo_s >= nl_k8s_th).mean()),
        "deeplog_clean_fpr": float(dl_te_fl.mean()),
        "deeplog_evolved_fpr": float(dl_evo_fl.mean()),
        "deeplog_best_g": int(dl_best_g),
        "neurallog_val_p95_th": nl_k8s_th,
    }
    print(f"  -> K8s Real 403 Holdout | NeuralLog ROC={m_403_nl['roc_auc']:.4f} R={m_403_nl['recall']:.4f} | DeepLog ROC={m_403_dl['roc_auc']:.4f} R={m_403_dl['recall']:.4f}")
    print(f"  -> K8s PrivEsc Probe    | NeuralLog ROC={m_priv_nl['roc_auc']:.4f} R={m_priv_nl['recall']:.4f} | DeepLog ROC={m_priv_dl['roc_auc']:.4f} R={m_priv_dl['recall']:.4f}")
    print(f"  -> K8s OrderSkip Probe  | NeuralLog ROC={m_skip_nl['roc_auc']:.4f} R={m_skip_nl['recall']:.4f} | DeepLog ROC={m_skip_dl['roc_auc']:.4f} R={m_skip_dl['recall']:.4f}")
    print(f"  -> K8s Benign OOV FPR   | NeuralLog: {k8s_oov_fpr['neurallog_clean_fpr']:.4f} -> {k8s_oov_fpr['neurallog_evolved_fpr']:.4f} | DeepLog: {k8s_oov_fpr['deeplog_clean_fpr']:.4f} -> {k8s_oov_fpr['deeplog_evolved_fpr']:.4f}")

    return {
        "dataset": "kubernetes-event-dataset (PerfSPEC IEEE TDSC 2024)",
        "provenance_note": "Real Helm install/uninstall K8s API audit capture (~4m04s, 16,564 events) without native binary attack labels. Trained strictly unsupervised on chronological 2xx events. Evaluated on real 403 Forbidden holdouts, explicitly-labeled controlled privilege/sequence violations, and API verb/resource OOV evolution.",
        "counts": {
            "total_events": int(N),
            "vocab_2xx_train": int(n_vocab),
            "train_2xx_windows": len(tr_ctx),
            "val_2xx_windows": len(va_ctx),
            "test_2xx_windows": len(te_ctx),
            "real_403_windows": len(all_403_ctx),
        },
        "real_403_holdout": {"neurallog_nextvec": m_403_nl, "deeplog_k8s": m_403_dl},
        "controlled_priv_escalation": {"neurallog_nextvec": m_priv_nl, "deeplog_k8s": m_priv_dl},
        "controlled_workflow_skip": {"neurallog_nextvec": m_skip_nl, "deeplog_k8s": m_skip_dl},
        "benign_api_evolution_oov": k8s_oov_fpr,
    }, {
        "k8s_nl_test2xx": nl_te_s,
        "k8s_nl_403": nl_403_s,
        "k8s_nl_priv": nl_priv_s,
        "k8s_nl_evo2xx": nl_evo_s,
    }


def main():
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Track 4 NeuralLog vs DeepLog running on {device}")
    secbert_dir = str(TRACK_DIR / "hf_cache" / "SecBERT")
    tokenizer = AutoTokenizer.from_pretrained(secbert_dir, local_files_only=True)
    bert = AutoModel.from_pretrained(secbert_dir, local_files_only=True).to(device)
    for p in bert.parameters():
        p.requires_grad = False

    hdfs_res, hdfs_preds = run_hdfs_experiment(tokenizer, bert, device)
    k8s_res, k8s_preds = run_k8s_experiment(tokenizer, bert, device)

    results = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "track": "Track 4: NeuralLog (Parser-Free SecBERT Transformer) vs DeepLog (LSTM)",
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "hdfs": hdfs_res,
        "k8s_audit": k8s_res,
    }
    with open(OUT_DIR / "track4_neurallog_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    np.savez(OUT_DIR / "track4_neurallog_preds.npz", **hdfs_preds, **k8s_preds)
    print("Saved Track 4 results & predictions OK.")


if __name__ == "__main__":
    main()
