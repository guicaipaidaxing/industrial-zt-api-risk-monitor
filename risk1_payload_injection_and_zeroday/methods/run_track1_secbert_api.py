import collections
import datetime as dt
import email.utils
import hashlib
import json
import os
import random
import re
import sys
import time
import urllib.parse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction import DictVectorizer, text as sk_text
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

REPRO_DIR = Path(__file__).resolve().parent.parent
BASE_DIR = REPRO_DIR.parent
TRACKS_DIR = REPRO_DIR / "tracks"
HF_SECBERT = TRACKS_DIR / "hf_cache" / "SecBERT"
ATRDF_PATH = BASE_DIR / "research/repro_assets/Cisco_Ariel_Uni_API_security_challenge/Datasets/dataset_1_train.json"
ECML_PATH = TRACKS_DIR / "datasets/web_attacks/CSVData/ecml_final.csv"
TRANSCENDENT_DIR = TRACKS_DIR / "repos/transcendent"
OUT_DIR = REPRO_DIR / "outputs/tracks"

if str(TRANSCENDENT_DIR) not in sys.path:
    sys.path.insert(0, str(TRANSCENDENT_DIR))

from transcend.scores import compute_p_values_cred_and_conf  # noqa: E402

SEED = 42
ALLOWED_HEADERS = {
    "user-agent", "accept", "accept-encoding", "accept-language", "connection",
    "sec-fetch-site", "sec-fetch-mode", "sec-fetch-user", "sec-fetch-dest",
    "cookie", "content-type",
}
UUID_RE = re.compile(r"(?i)\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b")
NUM_RE = re.compile(r"(?<![\w])\d+(?![\w])")
TOKENS_RE = re.compile(r"[a-z_][a-z0-9_.:-]{0,49}|[^\w\s]", re.I)


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def as_text(v) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return ""
    return v if isinstance(v, str) else json.dumps(v, sort_keys=True, ensure_ascii=False)


def normalized_text(s: str) -> str:
    return NUM_RE.sub("<number>", UUID_RE.sub("<uuid>", s))


def atrdf_projection(row: dict) -> dict:
    req = row["request"]
    url = urllib.parse.urlsplit(str(req.get("url", "")))
    return {
        "method": str(req.get("method", "")).upper(),
        "path": url.path,
        "query": url.query,
        "body": as_text(req.get("body", "")),
        "headers": {
            str(k).lower(): as_text(v)
            for k, v in req.get("headers", {}).items()
            if str(k).lower() in ALLOWED_HEADERS
        },
    }


def serialize_multiview(proj: dict) -> str:
    hdr_str = "; ".join(f"{k}={v}" for k, v in sorted(proj["headers"].items()))
    return (
        f"[METHOD] {proj['method']} "
        f"[PATH] {urllib.parse.unquote(proj['path'])} "
        f"[QUERY] {urllib.parse.unquote(proj['query'])} "
        f"[HEADERS] {hdr_str[:512]} "
        f"[BODY] {urllib.parse.unquote(proj['body'])[:1024]}"
    )


def fingerprint(proj: dict) -> str:
    canonical = {
        "method": proj["method"],
        "path": normalized_text(proj["path"]),
        "query": sorted(
            (k, normalized_text(v))
            for k, v in urllib.parse.parse_qsl(proj["query"], keep_blank_values=True)
        ),
        "body": normalized_text(proj["body"]),
        "headers": {k: normalized_text(v) for k, v in proj["headers"].items()},
    }
    return hashlib.sha256(json.dumps(canonical, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def extract_rf_features(proj: dict) -> dict:
    res = {"method": proj["method"], "header_count": len(proj["headers"])}
    fields = {"path": proj["path"], "query": proj["query"], "body": proj["body"]}
    fields.update({"header." + k: v for k, v in proj["headers"].items()})
    for field, text in fields.items():
        res[field + ".length"] = len(text)
        res[field + ".digits"] = sum(c.isdigit() for c in text)
        res[field + ".spaces"] = sum(c.isspace() for c in text)
        for ch in ("/", ".", "%", "=", "&", "<", ">", "'", '"', ";", "$", "{", "}"):
            res[field + ".char." + ch] = text.count(ch)
        decoded = urllib.parse.unquote(text)
        for tok, cnt in collections.Counter(TOKENS_RE.findall(normalized_text(decoded.lower())[:4096])).items():
            res[field + ".token." + tok] = cnt
    return res


def parse_event_time(row: dict):
    val = next((v for k, v in row["request"].get("headers", {}).items() if k.lower() == "date"), None)
    if not val:
        return None
    try:
        parsed = email.utils.parsedate_to_datetime(val)
        return parsed.timestamp() if parsed.tzinfo else None
    except Exception:
        return None


def load_atrdf_chronological():
    raw = json.loads(ATRDF_PATH.read_text(encoding="utf-8"))
    groups = collections.defaultdict(list)
    for idx, row in enumerate(raw):
        proj = atrdf_projection(row)
        label = row["request"].get("Attack_Tag") or "Benign"
        item = {
            "original_index": idx,
            "label": label,
            "timestamp": parse_event_time(row),
            "request_hash": fingerprint(proj),
            "text": serialize_multiview(proj),
            "rf_feat": extract_rf_features(proj),
        }
        groups[item["request_hash"]].append(item)

    rows = [min(vals, key=lambda r: r["original_index"]) for vals in groups.values()]
    rows.sort(key=lambda r: (r["timestamp"], r["original_index"]))

    def boundary(target):
        idx = target
        while idx < len(rows) and rows[idx]["timestamp"] == rows[idx - 1]["timestamp"]:
            idx += 1
        return idx

    b1 = boundary(int(len(rows) * 0.6))
    b2 = boundary(int(len(rows) * 0.8))
    return rows[:b1], rows[b1:b2], rows[b2:]


class TextClsDataset(Dataset):
    def __init__(self, texts: list[str], labels: list[int], tokenizer, max_len: int = 256):
        self.enc = tokenizer(
            texts,
            truncation=True,
            padding="max_length",
            max_length=max_len,
            return_tensors="pt",
        )
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {
            "input_ids": self.enc["input_ids"][idx],
            "attention_mask": self.enc["attention_mask"][idx],
            "labels": self.labels[idx],
        }


def compute_recall_at_fpr(y_bin: np.ndarray, scores: np.ndarray, target_fpr: float) -> float:
    if len(np.unique(y_bin)) < 2:
        return 0.0
    fpr, tpr, _ = roc_curve(y_bin, scores)
    valid = np.where(fpr <= target_fpr)[0]
    return float(tpr[valid[-1]]) if len(valid) else 0.0


def train_and_eval_secbert(
    train_texts, train_labels, val_texts, val_labels, test_texts,
    num_labels: int, tokenizer, device: torch.device, epochs: int = 5, bs: int = 32, lr: float = 2e-5
):
    model = AutoModelForSequenceClassification.from_pretrained(
        str(HF_SECBERT), num_labels=num_labels, local_files_only=True
    ).to(device)

    tr_ds = TextClsDataset(train_texts, train_labels, tokenizer, max_len=256)
    va_ds = TextClsDataset(val_texts, val_labels, tokenizer, max_len=256)
    te_ds = TextClsDataset(test_texts, [0] * len(test_texts), tokenizer, max_len=256)

    tr_loader = DataLoader(tr_ds, batch_size=bs, shuffle=True)
    va_loader = DataLoader(va_ds, batch_size=64, shuffle=False)
    te_loader = DataLoader(te_ds, batch_size=64, shuffle=False)

    # Class weights for imbalanced datasets
    counts = np.bincount(np.array(train_labels), minlength=num_labels).astype(np.float32)
    counts = np.maximum(counts, 1.0)
    weights = torch.tensor(len(train_labels) / (num_labels * counts), dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    best_val_f1 = -1.0
    best_state = None

    t0 = time.perf_counter()
    for ep in range(epochs):
        model.train()
        for batch in tr_loader:
            optimizer.zero_grad()
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            out = model(input_ids=input_ids, attention_mask=attention_mask)
            loss = criterion(out.logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        model.eval()
        va_preds = []
        with torch.no_grad():
            for batch in va_loader:
                out = model(
                    input_ids=batch["input_ids"].to(device),
                    attention_mask=batch["attention_mask"].to(device),
                )
                va_preds.extend(out.logits.argmax(dim=1).cpu().tolist())
        val_macro = f1_score(val_labels, va_preds, average="macro", zero_division=0)
        if val_macro >= best_val_f1:
            best_val_f1 = val_macro
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    train_seconds = time.perf_counter() - t0

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()

    def predict_logits(loader):
        logits_all = []
        if device.type == "cuda":
            torch.cuda.synchronize()
        st = time.perf_counter()
        with torch.no_grad():
            for batch in loader:
                out = model(
                    input_ids=batch["input_ids"].to(device),
                    attention_mask=batch["attention_mask"].to(device),
                )
                logits_all.append(out.logits.cpu().numpy())
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - st
        logits_arr = np.concatenate(logits_all, axis=0)
        probs = torch.softmax(torch.from_numpy(logits_arr), dim=1).numpy()
        return logits_arr, probs, elapsed

    va_logits, va_probs, _ = predict_logits(va_loader)
    te_logits, te_probs, te_elapsed = predict_logits(te_loader)
    return model, va_logits, va_probs, te_logits, te_probs, train_seconds, te_elapsed


def load_ecml_pkdd():
    df = pd.read_csv(ECML_PATH)
    groups = collections.defaultdict(list)
    for idx, row in df.iterrows():
        headers = {}
        for hcol in ["Accept", "Accept-Charset", "Accept-Language", "Cache-control", "Cookie", "Pragma", "User-Agent", "Content-Type"]:
            val = as_text(row.get(hcol, ""))
            if val:
                headers[hcol.lower()] = val
        proj = {
            "method": as_text(row.get("Method", "GET")).upper(),
            "path": as_text(row.get("URI", "")),
            "query": as_text(row.get("GET-Query", "")),
            "body": as_text(row.get("POST-Data", "")),
            "headers": headers,
        }
        label = 0 if str(row["Class"]).strip().lower() == "valid" else 1
        item = {
            "original_index": int(idx),
            "label": label,
            "request_hash": fingerprint(proj),
            "text": serialize_multiview(proj),
        }
        groups[item["request_hash"]].append(item)
    rows = [min(vals, key=lambda r: r["original_index"]) for vals in groups.values()]
    tr_val, te = train_test_split(rows, test_size=0.2, random_state=SEED, stratify=[r["label"] for r in rows])
    tr, va = train_test_split(tr_val, test_size=0.25, random_state=SEED, stratify=[r["label"] for r in tr_val])
    return tr, va, te, len(df)


def main():
    set_seed(SEED)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    device_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    print(f"Track 1 SecBERT + Transcendent running on {device} ({device_name})", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(str(HF_SECBERT), local_files_only=True)

    # ------------------------------------------------------------------
    # Part A: ATRDF Closed-Set 7-Class & Binary Comparison (SecBERT vs RF)
    # ------------------------------------------------------------------
    tr_rows, va_rows, te_rows = load_atrdf_chronological()
    classes = sorted({r["label"] for r in tr_rows})
    cls2id = {c: i for i, c in enumerate(classes)}
    benign_idx = cls2id["Benign"]

    tr_y = [cls2id[r["label"]] for r in tr_rows]
    va_y = [cls2id[r["label"]] for r in va_rows]
    te_y = [cls2id[r["label"]] for r in te_rows]
    te_bin_y = np.array([1 if r["label"] != "Benign" else 0 for r in te_rows])
    va_bin_y = np.array([1 if r["label"] != "Benign" else 0 for r in va_rows])

    print(f"ATRDF splits (deduped chronological): train={len(tr_rows)}, val={len(va_rows)}, test={len(te_rows)}", flush=True)
    sb_part_a_model, _, va_probs_sb, _, te_probs_sb, sb_tr_s, sb_te_s = train_and_eval_secbert(
        [r["text"] for r in tr_rows], tr_y,
        [r["text"] for r in va_rows], va_y,
        [r["text"] for r in te_rows],
        num_labels=len(classes), tokenizer=tokenizer, device=device, epochs=5, bs=32, lr=3e-5,
    )
    sb_va_atk = 1.0 - va_probs_sb[:, benign_idx]
    sb_te_atk = 1.0 - te_probs_sb[:, benign_idx]
    sb_thresh = max(
        [(float(f1_score(va_bin_y, sb_va_atk >= t, zero_division=0)), float(t)) for t in np.linspace(0.05, 0.95, 19)]
    )[1]
    sb_te_pred_cls = te_probs_sb.argmax(axis=1)
    sb_te_pred_bin = (sb_te_atk >= sb_thresh).astype(int)

    # Fair RF baseline on exact same split
    vec = DictVectorizer(sparse=True)
    X_tr_rf = vec.fit_transform([r["rf_feat"] for r in tr_rows])
    X_va_rf = vec.transform([r["rf_feat"] for r in va_rows])
    X_te_rf = vec.transform([r["rf_feat"] for r in te_rows])
    rf = RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=2, class_weight="balanced", max_features="sqrt")
    rf_t0 = time.perf_counter()
    rf.fit(X_tr_rf, [r["label"] for r in tr_rows])
    rf_tr_s = time.perf_counter() - rf_t0
    rf_benign_col = list(rf.classes_).index("Benign")
    rf_va_atk = 1.0 - rf.predict_proba(X_va_rf)[:, rf_benign_col]
    rf_te_probs = rf.predict_proba(X_te_rf)
    rf_te_atk = 1.0 - rf_te_probs[:, rf_benign_col]
    rf_thresh = max(
        [(float(f1_score(va_bin_y, rf_va_atk >= t, zero_division=0)), float(t)) for t in np.linspace(0.05, 0.95, 19)]
    )[1]
    rf_te_pred_cls = rf.classes_[rf_te_probs.argmax(axis=1)]
    rf_te_pred_bin = (rf_te_atk >= rf_thresh).astype(int)

    part_a = {
        "splits": {"train": len(tr_rows), "val": len(va_rows), "test": len(te_rows), "classes": classes},
        "secbert": {
            "train_seconds": sb_tr_s,
            "test_infer_seconds": sb_te_s,
            "infer_ms_per_req": (sb_te_s * 1000.0) / len(te_rows),
            "val_threshold": sb_thresh,
            "multiclass_acc": float(accuracy_score(te_y, sb_te_pred_cls)),
            "multiclass_macro_f1": float(f1_score(te_y, sb_te_pred_cls, average="macro", zero_division=0)),
            "binary_f1": float(f1_score(te_bin_y, sb_te_pred_bin, zero_division=0)),
            "binary_precision": float(precision_score(te_bin_y, sb_te_pred_bin, zero_division=0)),
            "binary_recall": float(recall_score(te_bin_y, sb_te_pred_bin, zero_division=0)),
            "binary_fpr": float(np.sum((sb_te_pred_bin == 1) & (te_bin_y == 0)) / max(1, np.sum(te_bin_y == 0))),
            "roc_auc": float(roc_auc_score(te_bin_y, sb_te_atk)),
            "pr_auc": float(average_precision_score(te_bin_y, sb_te_atk)),
            "recall_at_fpr_1pct": compute_recall_at_fpr(te_bin_y, sb_te_atk, 0.01),
        },
        "random_forest": {
            "train_seconds": rf_tr_s,
            "val_threshold": rf_thresh,
            "multiclass_acc": float(accuracy_score([r["label"] for r in te_rows], rf_te_pred_cls)),
            "multiclass_macro_f1": float(f1_score([r["label"] for r in te_rows], rf_te_pred_cls, average="macro", zero_division=0)),
            "binary_f1": float(f1_score(te_bin_y, rf_te_pred_bin, zero_division=0)),
            "binary_precision": float(precision_score(te_bin_y, rf_te_pred_bin, zero_division=0)),
            "binary_recall": float(recall_score(te_bin_y, rf_te_pred_bin, zero_division=0)),
            "binary_fpr": float(np.sum((rf_te_pred_bin == 1) & (te_bin_y == 0)) / max(1, np.sum(te_bin_y == 0))),
            "roc_auc": float(roc_auc_score(te_bin_y, rf_te_atk)),
            "pr_auc": float(average_precision_score(te_bin_y, rf_te_atk)),
            "recall_at_fpr_1pct": compute_recall_at_fpr(te_bin_y, rf_te_atk, 0.01),
        },
    }
    print(f"Part A ATRDF | SecBERT Macro-F1={part_a['secbert']['multiclass_macro_f1']:.4f}, Bin-F1={part_a['secbert']['binary_f1']:.4f} | RF Macro-F1={part_a['random_forest']['multiclass_macro_f1']:.4f}, Bin-F1={part_a['random_forest']['binary_f1']:.4f}", flush=True)

    # ------------------------------------------------------------------
    # Part B: Zero-Day Unknown Attack Holdout (Hide LOG4J & RCE) + Transcendent Conformal Rejection
    # ------------------------------------------------------------------
    unknown_classes = {"LOG4J", "RCE"}
    os_proper_tr = [r for r in tr_rows if r["label"] not in unknown_classes]
    os_cal = [r for r in va_rows if r["label"] not in unknown_classes]
    os_te = te_rows  # Contains Benign + Known Attacks + Unseen LOG4J & RCE

    os_tr_y = [0 if r["label"] == "Benign" else 1 for r in os_proper_tr]
    os_cal_y = [0 if r["label"] == "Benign" else 1 for r in os_cal]
    os_te_y = np.array([0 if r["label"] == "Benign" else 1 for r in os_te])
    os_te_unk_mask = np.array([r["label"] in unknown_classes for r in os_te])

    _, va_logits_os, va_probs_os, te_logits_os, te_probs_os, _, _ = train_and_eval_secbert(
        [r["text"] for r in os_proper_tr], os_tr_y,
        [r["text"] for r in os_cal], os_cal_y,
        [r["text"] for r in os_te],
        num_labels=2, tokenizer=tokenizer, device=device, epochs=4, bs=32, lr=3e-5,
    )
    # Non-Conformity Measure (logit margin w.r.t predicted/cal class, aligned with Transcendent's SVM NCM sign convention)
    cal_margins = va_logits_os[:, 1] - va_logits_os[:, 0]
    cal_ncms = [-float(m) if y == 1 else float(m) for m, y in zip(cal_margins, os_cal_y)]
    te_margins = te_logits_os[:, 1] - te_logits_os[:, 0]
    te_pred_os = te_probs_os.argmax(axis=1)
    te_ncms = [-float(m) if p == 1 else float(m) for m, p in zip(te_margins, te_pred_os)]

    # Compute conformal credibility & confidence p-values on calibration (LOO-like via self) and test
    pvals_cal = compute_p_values_cred_and_conf(cal_ncms, os_cal_y, cal_ncms, os_cal_y)
    pvals_test = compute_p_values_cred_and_conf(cal_ncms, os_cal_y, te_ncms, te_pred_os.tolist())

    # Calibration threshold: 10th percentile of correctly-classified Benign calibration credibility (and 5th percentile for attacks)
    cal_pred = va_probs_os.argmax(axis=1)
    cal_cred = np.array(pvals_cal["cred"])
    cal_conf = np.array(pvals_cal["conf"])
    correct_gw = (np.array(os_cal_y) == 0) & (cal_pred == 0)
    correct_mw = (np.array(os_cal_y) == 1) & (cal_pred == 1)
    cred_thr_gw = float(np.percentile(cal_cred[correct_gw], 10)) if np.any(correct_gw) else 0.10
    cred_thr_mw = float(np.percentile(cal_cred[correct_mw], 10)) if np.any(correct_mw) else 0.10

    te_cred = np.array(pvals_test["cred"])
    te_conf = np.array(pvals_test["conf"])
    keep_mask = np.array([
        (te_cred[i] >= (cred_thr_mw if te_pred_os[i] == 1 else cred_thr_gw))
        for i in range(len(os_te))
    ], dtype=bool)

    unk_total = int(os_te_unk_mask.sum())
    unk_missed_baseline = int(np.sum((te_pred_os == 0) & os_te_unk_mask))
    unk_missed_after_rej = int(np.sum(keep_mask & (te_pred_os == 0) & os_te_unk_mask))
    unk_caught_by_reject = unk_missed_baseline - unk_missed_after_rej
    overall_f1_no_rej = float(f1_score(os_te_y, te_pred_os, zero_division=0))
    kept_f1 = float(f1_score(os_te_y[keep_mask], te_pred_os[keep_mask], zero_division=0)) if keep_mask.any() else 0.0

    part_b = {
        "hidden_unknown_classes": sorted(unknown_classes),
        "splits": {"proper_train": len(os_proper_tr), "calibration": len(os_cal), "test_total": len(os_te), "test_unknown_n": unk_total},
        "thresholds": {"cred_thr_benign_q10": cred_thr_gw, "cred_thr_attack_q10": cred_thr_mw},
        "without_rejection": {
            "overall_binary_f1": overall_f1_no_rej,
            "unknown_attack_recall": float(1.0 - unk_missed_baseline / max(1, unk_total)),
            "unknown_attack_missed_as_benign": unk_missed_baseline,
            "unknown_miss_rate": float(unk_missed_baseline / max(1, unk_total)),
        },
        "with_transcendent_rejection": {
            "total_rejected_for_review": int(np.sum(~keep_mask)),
            "rejection_rate": float(1.0 - np.mean(keep_mask)),
            "accepted_binary_f1": kept_f1,
            "unknown_missed_after_rejection": unk_missed_after_rej,
            "unknown_miss_rate_after_rejection": float(unk_missed_after_rej / max(1, unk_total)),
            "missed_unknown_flagged_by_rejection": unk_caught_by_reject,
            "mean_cred_benign": float(np.mean(te_cred[os_te_y == 0])),
            "mean_cred_known_attack": float(np.mean(te_cred[(os_te_y == 1) & (~os_te_unk_mask)])),
            "mean_cred_unknown_attack": float(np.mean(te_cred[os_te_unk_mask])),
        },
    }
    print(
        f"Part B Open-Set + Transcendent | Unk missed baseline={unk_missed_baseline}/{unk_total} "
        f"-> after conformal rejection={unk_missed_after_rej}/{unk_total} (review_rate={part_b['with_transcendent_rejection']['rejection_rate']:.3f}, kept_F1={kept_f1:.4f})",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Part C: Cross-Source Generalization on ECML/PKDD 2007
    # ------------------------------------------------------------------
    ecml_tr, ecml_va, ecml_te, ecml_raw_n = load_ecml_pkdd()
    ecml_te_y = np.array([r["label"] for r in ecml_te])

    # Zero-shot evaluation using ATRDF-trained SecBERT (Part A model) on ECML/PKDD test set
    zs_ds = TextClsDataset([r["text"] for r in ecml_te], [0] * len(ecml_te), tokenizer, max_len=256)
    zs_loader = DataLoader(zs_ds, batch_size=64, shuffle=False)
    zs_logits_list = []
    sb_part_a_model.eval()
    with torch.no_grad():
        for batch in zs_loader:
            out = sb_part_a_model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
            )
            zs_logits_list.append(out.logits.cpu())
    zs_probs = torch.softmax(torch.cat(zs_logits_list, dim=0), dim=1).numpy()
    zs_atk = 1.0 - zs_probs[:, benign_idx]
    zs_pred = (zs_atk >= sb_thresh).astype(int)
    del sb_part_a_model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    ecml_tr_y = [r["label"] for r in ecml_tr]
    ecml_va_y = [r["label"] for r in ecml_va]
    _, _, va_probs_ecml, _, te_probs_ecml, ecml_tr_s, ecml_te_s = train_and_eval_secbert(
        [r["text"] for r in ecml_tr], ecml_tr_y,
        [r["text"] for r in ecml_va], ecml_va_y,
        [r["text"] for r in ecml_te],
        num_labels=2, tokenizer=tokenizer, device=device, epochs=3, bs=32, lr=3e-5,
    )
    ecml_va_atk = va_probs_ecml[:, 1]
    ecml_te_atk = te_probs_ecml[:, 1]
    ecml_thr = max(
        [(float(f1_score(ecml_va_y, ecml_va_atk >= t, zero_division=0)), float(t)) for t in np.linspace(0.05, 0.95, 19)]
    )[1]
    ecml_pred = (ecml_te_atk >= ecml_thr).astype(int)

    # TF-IDF + RF baseline on ECML
    tfidf = sk_text.TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=8000)
    X_ecml_tr = tfidf.fit_transform([r["text"] for r in ecml_tr])
    X_ecml_va = tfidf.transform([r["text"] for r in ecml_va])
    X_ecml_te = tfidf.transform([r["text"] for r in ecml_te])
    rf_ecml = RandomForestClassifier(n_estimators=150, random_state=SEED, n_jobs=2, class_weight="balanced")
    rf_ecml.fit(X_ecml_tr, ecml_tr_y)
    rf_ecml_va = rf_ecml.predict_proba(X_ecml_va)[:, 1]
    rf_ecml_te = rf_ecml.predict_proba(X_ecml_te)[:, 1]
    rf_ecml_thr = max(
        [(float(f1_score(ecml_va_y, rf_ecml_va >= t, zero_division=0)), float(t)) for t in np.linspace(0.05, 0.95, 19)]
    )[1]
    rf_ecml_pred = (rf_ecml_te >= rf_ecml_thr).astype(int)

    part_c = {
        "raw_n": ecml_raw_n,
        "deduped_splits": {"train": len(ecml_tr), "val": len(ecml_va), "test": len(ecml_te)},
        "atrdf_to_ecml_zeroshot": {
            "binary_f1": float(f1_score(ecml_te_y, zs_pred, zero_division=0)),
            "roc_auc": float(roc_auc_score(ecml_te_y, zs_atk)),
            "pr_auc": float(average_precision_score(ecml_te_y, zs_atk)),
            "recall_at_fpr_1pct": compute_recall_at_fpr(ecml_te_y, zs_atk, 0.01),
        },
        "ecml_secbert": {
            "train_seconds": ecml_tr_s,
            "test_infer_seconds": ecml_te_s,
            "infer_ms_per_req": (ecml_te_s * 1000.0) / len(ecml_te),
            "val_threshold": ecml_thr,
            "binary_f1": float(f1_score(ecml_te_y, ecml_pred, zero_division=0)),
            "roc_auc": float(roc_auc_score(ecml_te_y, ecml_te_atk)),
            "pr_auc": float(average_precision_score(ecml_te_y, ecml_te_atk)),
            "recall_at_fpr_1pct": compute_recall_at_fpr(ecml_te_y, ecml_te_atk, 0.01),
        },
        "ecml_tfidf_rf": {
            "val_threshold": rf_ecml_thr,
            "binary_f1": float(f1_score(ecml_te_y, rf_ecml_pred, zero_division=0)),
            "roc_auc": float(roc_auc_score(ecml_te_y, rf_ecml_te)),
            "pr_auc": float(average_precision_score(ecml_te_y, rf_ecml_te)),
            "recall_at_fpr_1pct": compute_recall_at_fpr(ecml_te_y, rf_ecml_te, 0.01),
        },
    }
    print(f"Part C ECML/PKDD | SecBERT F1={part_c['ecml_secbert']['binary_f1']:.4f}, AUC={part_c['ecml_secbert']['roc_auc']:.4f} | TFIDF-RF F1={part_c['ecml_tfidf_rf']['binary_f1']:.4f}, AUC={part_c['ecml_tfidf_rf']['roc_auc']:.4f}", flush=True)

    np.savez_compressed(
        OUT_DIR / "track1_secbert_preds.npz",
        atrdf_te_bin_y=te_bin_y,
        atrdf_sb_atk=sb_te_atk,
        atrdf_rf_atk=rf_te_atk,
        openset_te_y=os_te_y,
        openset_unk_mask=os_te_unk_mask,
        openset_te_cred=te_cred,
        openset_te_conf=te_conf,
        openset_keep_mask=keep_mask,
        ecml_te_y=ecml_te_y,
        ecml_sb_atk=ecml_te_atk,
        ecml_rf_atk=rf_ecml_te,
    )

    payload = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "device": device_name,
        "track": "Track 1: SecBERT API Semantics + Transcendent Conformal Rejection",
        "part_a_atrdf_closed_set": part_a,
        "part_b_atrdf_openset_transcendent": part_b,
        "part_c_ecml_pkdd_2007": part_c,
    }
    (OUT_DIR / "track1_secbert_results.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Saved Track 1 results OK.", flush=True)


if __name__ == "__main__":
    main()
