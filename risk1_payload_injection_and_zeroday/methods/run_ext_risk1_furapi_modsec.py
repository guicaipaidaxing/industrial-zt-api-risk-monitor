# -*- coding: utf-8 -*-
"""
Extended Risk 1 Reproduction (Payload Injection, API Abuse & Rule Learning):
  Part A: FUR-API (AE / VAE / GANomaly) on real FUR-API 17-field HTTP/HTTPS API dataset
          (trained strictly on normal API transactions; tested on 1,000 normal + 150 anomaly).
  Part B: ModSec-Learn (OWASP CRS SQLi Rule Weight Learning: Default CRS vs L1/L2 LinearSVC & LogReg)
          on official 50,000-sample ModSec-Learn dataset (40k train / 10k test).

Outputs:
  e:\API动态监测模型\repro\outputs\tracks\ext_risk1_furapi_modsec_results.json
"""
import json
import re
import time
import urllib.parse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[2]
REPO_EXT = ROOT / "repro" / "tracks" / "repos_ext"
OUT_DIR = ROOT / "repro" / "outputs" / "tracks"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = OUT_DIR / "ext_risk1_furapi_modsec_results.json"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)


def recall_at_fpr(y_true, scores, max_fpr=0.01):
    fpr, tpr, _ = roc_curve(y_true, scores)
    valid = np.where(fpr <= max_fpr)[0]
    return float(tpr[valid[-1]]) if len(valid) > 0 else 0.0


def eval_scores(y_true, scores, thresh=None):
    y_true = np.asarray(y_true, dtype=int)
    scores = np.asarray(scores, dtype=float)
    roc = float(roc_auc_score(y_true, scores))
    pr = float(average_precision_score(y_true, scores))
    r1 = recall_at_fpr(y_true, scores, 0.01)
    r5 = recall_at_fpr(y_true, scores, 0.05)
    if thresh is None:
        # Calibrate F1 threshold on validation/best operating point
        qs = np.quantile(scores, np.linspace(0.05, 0.995, 190))
        best_f1, best_t = -1.0, float(np.median(scores))
        for q in qs:
            f1 = f1_score(y_true, (scores >= q).astype(int), zero_division=0)
            if f1 > best_f1:
                best_f1, best_t = f1, float(q)
        thresh = best_t
    preds = (scores >= thresh).astype(int)
    return {
        "roc_auc": round(roc, 4),
        "pr_auc": round(pr, 4),
        "f1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "recall_at_fpr_1pct": round(r1, 4),
        "recall_at_fpr_5pct": round(r5, 4),
        "threshold": round(float(thresh), 6),
    }


# =============================================================================
# PART A: FUR-API (AE / VAE / GANomaly)
# =============================================================================
class FurAE(nn.Module):
    def __init__(self, in_dim, latent_dim=32):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, 128), nn.BatchNorm1d(128), nn.LeakyReLU(0.2),
            nn.Linear(128, 64), nn.BatchNorm1d(64), nn.LeakyReLU(0.2),
            nn.Linear(64, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 64), nn.BatchNorm1d(64), nn.LeakyReLU(0.2),
            nn.Linear(64, 128), nn.BatchNorm1d(128), nn.LeakyReLU(0.2),
            nn.Linear(128, in_dim),
        )

    def forward(self, x):
        z = self.encoder(x)
        return self.decoder(z), z


class FurVAE(nn.Module):
    def __init__(self, in_dim, latent_dim=32):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Linear(in_dim, 128), nn.BatchNorm1d(128), nn.LeakyReLU(0.2),
            nn.Linear(128, 64), nn.BatchNorm1d(64), nn.LeakyReLU(0.2),
        )
        self.fc_mu = nn.Linear(64, latent_dim)
        self.fc_logvar = nn.Linear(64, latent_dim)
        self.dec = nn.Sequential(
            nn.Linear(latent_dim, 64), nn.BatchNorm1d(64), nn.LeakyReLU(0.2),
            nn.Linear(64, 128), nn.BatchNorm1d(128), nn.LeakyReLU(0.2),
            nn.Linear(128, in_dim),
        )

    def forward(self, x):
        h = self.enc(x)
        mu, logvar = self.fc_mu(h), self.fc_logvar(h).clamp(-10, 10)
        std = torch.exp(0.5 * logvar)
        z = mu + torch.randn_like(std) * std if self.training else mu
        return self.dec(z), mu, logvar


class FurGANomaly(nn.Module):
    """FUR-API GANomaly: G_enc1 -> G_dec -> G_enc2 + Discriminator feature matching."""
    def __init__(self, in_dim, latent_dim=32):
        super().__init__()
        self.enc1 = nn.Sequential(
            nn.Linear(in_dim, 128), nn.BatchNorm1d(128), nn.LeakyReLU(0.2),
            nn.Linear(128, 64), nn.BatchNorm1d(64), nn.LeakyReLU(0.2),
            nn.Linear(64, latent_dim),
        )
        self.dec = nn.Sequential(
            nn.Linear(latent_dim, 64), nn.BatchNorm1d(64), nn.LeakyReLU(0.2),
            nn.Linear(64, 128), nn.BatchNorm1d(128), nn.LeakyReLU(0.2),
            nn.Linear(128, in_dim),
        )
        self.enc2 = nn.Sequential(
            nn.Linear(in_dim, 128), nn.BatchNorm1d(128), nn.LeakyReLU(0.2),
            nn.Linear(128, 64), nn.BatchNorm1d(64), nn.LeakyReLU(0.2),
            nn.Linear(64, latent_dim),
        )
        self.disc_feat = nn.Sequential(
            nn.Linear(in_dim, 128), nn.LeakyReLU(0.2),
            nn.Linear(128, 64), nn.LeakyReLU(0.2),
        )
        self.disc_out = nn.Linear(64, 1)

    def forward(self, x):
        z = self.enc1(x)
        x_hat = self.dec(z)
        z_hat = self.enc2(x_hat)
        return x_hat, z, z_hat


def build_furapi_features(df_tr, df_te):
    def combine_text(df):
        parts = []
        for col in ["method", "request_url", "request_headers", "request_body", "agent", "user_identity", "status"]:
            if col in df.columns:
                parts.append(df[col].fillna("").astype(str))
        res = parts[0]
        for p in parts[1:]:
            res = res + " | " + p
        return res.tolist()

    tr_txt = combine_text(df_tr)
    te_txt = combine_text(df_te)
    vec = TfidfVectorizer(max_features=256, analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True)
    X_tr_txt = vec.fit_transform(tr_txt).toarray().astype(np.float32)
    X_te_txt = vec.transform(te_txt).toarray().astype(np.float32)

    def num_feats(df):
        cols = []
        for col in ["response_size", "response_time", "status", "source_port", "target_port"]:
            if col in df.columns:
                v = pd.to_numeric(df[col], errors="coerce").fillna(0.0).values.reshape(-1, 1)
                cols.append(np.log1p(np.maximum(v, 0.0)))
        for col in ["request_url", "request_body", "response_body"]:
            if col in df.columns:
                lens = df[col].fillna("").astype(str).str.len().values.reshape(-1, 1)
                cols.append(np.log1p(lens))
        return np.hstack(cols).astype(np.float32)

    scaler = StandardScaler()
    X_tr_num = scaler.fit_transform(num_feats(df_tr)).astype(np.float32)
    X_te_num = scaler.transform(num_feats(df_te)).astype(np.float32)

    X_tr = np.hstack([X_tr_txt, X_tr_num])
    X_te = np.hstack([X_te_txt, X_te_num])
    return X_tr, X_te


def run_furapi():
    print("\n=== PART A: FUR-API (AE / VAE / GANomaly) ===", flush=True)
    data_dir = REPO_EXT / "FUR-API" / "FUR-API-main" / "dataset"
    df_tr = pd.read_csv(data_dir / "train.csv")
    df_te = pd.read_csv(data_dir / "test.csv")
    if "type" in df_tr.columns:
        df_tr = df_tr[df_tr["type"].astype(str).str.lower() == "normal"].reset_index(drop=True)
    y_te = (df_te["type"].astype(str).str.lower() != "normal").astype(int).values

    # Hold out 10% of normal train for leak-free threshold calibration
    rng = np.random.RandomState(SEED)
    perm = rng.permutation(len(df_tr))
    n_val = max(200, int(0.1 * len(df_tr)))
    val_idx, tr_idx = perm[:n_val], perm[n_val:]

    X_tr_all, X_te = build_furapi_features(df_tr.iloc[tr_idx], df_te)
    # Build val features with same pipeline by fitting on tr_idx only
    X_tr, X_val = build_furapi_features(df_tr.iloc[tr_idx], df_tr.iloc[val_idx])
    in_dim = X_tr.shape[1]
    print(f"FUR-API shapes: train_normal={X_tr.shape}, val_normal={X_val.shape}, test={X_te.shape} (pos={y_te.sum()})", flush=True)

    tr_t = torch.tensor(X_tr, dtype=torch.float32, device=DEVICE)
    val_t = torch.tensor(X_val, dtype=torch.float32, device=DEVICE)
    te_t = torch.tensor(X_te, dtype=torch.float32, device=DEVICE)

    results = {
        "dataset": "FUR-API (17-field HTTP/HTTPS API transactions)",
        "n_train_normal": int(len(X_tr)),
        "n_val_normal": int(len(X_val)),
        "n_test": int(len(X_te)),
        "n_test_anomaly": int(y_te.sum()),
        "feature_dim": int(in_dim),
        "models": {},
    }

    batch_size = 256
    epochs = 25

    # 1. AE
    ae = FurAE(in_dim).to(DEVICE)
    opt = torch.optim.Adam(ae.parameters(), lr=1e-3, weight_decay=1e-5)
    t0 = time.time()
    ae.train()
    for _ in range(epochs):
        idx = torch.randperm(len(tr_t), device=DEVICE)
        for i in range(0, len(tr_t), batch_size):
            xb = tr_t[idx[i:i + batch_size]]
            if len(xb) < 2:
                continue
            xh, _ = ae(xb)
            loss = nn.functional.mse_loss(xh, xb)
            opt.zero_grad()
            loss.backward()
            opt.step()
    ae.eval()
    t_inf0 = time.time()
    with torch.no_grad():
        val_s = ((ae(val_t)[0] - val_t) ** 2).mean(dim=1).cpu().numpy()
        te_s = ((ae(te_t)[0] - te_t) ** 2).mean(dim=1).cpu().numpy()
    ms_per_req = (time.time() - t_inf0) * 1000.0 / len(te_t)
    th_val = float(np.quantile(val_s, 0.99))
    m_ae = eval_scores(y_te, te_s, thresh=th_val)
    m_ae["best_f1_oracle_ref"] = eval_scores(y_te, te_s)["f1"]
    m_ae["train_sec"] = round(time.time() - t0, 2)
    m_ae["infer_ms_per_req"] = round(ms_per_req, 4)
    results["models"]["FUR_AE"] = m_ae
    print("  FUR_AE:", m_ae, flush=True)

    # 2. VAE
    vae = FurVAE(in_dim).to(DEVICE)
    opt = torch.optim.Adam(vae.parameters(), lr=1e-3, weight_decay=1e-5)
    t0 = time.time()
    vae.train()
    for _ in range(epochs):
        idx = torch.randperm(len(tr_t), device=DEVICE)
        for i in range(0, len(tr_t), batch_size):
            xb = tr_t[idx[i:i + batch_size]]
            if len(xb) < 2:
                continue
            xh, mu, logvar = vae(xb)
            recon = nn.functional.mse_loss(xh, xb)
            kld = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
            loss = recon + 0.01 * kld
            opt.zero_grad()
            loss.backward()
            opt.step()
    vae.eval()
    t_inf0 = time.time()
    with torch.no_grad():
        xh_v, mu_v, lv_v = vae(val_t)
        val_s = (((xh_v - val_t) ** 2).mean(dim=1) + 0.01 * (-0.5 * (1 + lv_v - mu_v.pow(2) - lv_v.exp()).mean(dim=1))).cpu().numpy()
        xh_t, mu_t, lv_t = vae(te_t)
        te_s = (((xh_t - te_t) ** 2).mean(dim=1) + 0.01 * (-0.5 * (1 + lv_t - mu_t.pow(2) - lv_t.exp()).mean(dim=1))).cpu().numpy()
    ms_per_req = (time.time() - t_inf0) * 1000.0 / len(te_t)
    th_val = float(np.quantile(val_s, 0.99))
    m_vae = eval_scores(y_te, te_s, thresh=th_val)
    m_vae["best_f1_oracle_ref"] = eval_scores(y_te, te_s)["f1"]
    m_vae["train_sec"] = round(time.time() - t0, 2)
    m_vae["infer_ms_per_req"] = round(ms_per_req, 4)
    results["models"]["FUR_VAE"] = m_vae
    print("  FUR_VAE:", m_vae, flush=True)

    # 3. GANomaly
    gan = FurGANomaly(in_dim).to(DEVICE)
    opt_g = torch.optim.Adam(list(gan.enc1.parameters()) + list(gan.dec.parameters()) + list(gan.enc2.parameters()), lr=1e-3)
    opt_d = torch.optim.Adam(list(gan.disc_feat.parameters()) + list(gan.disc_out.parameters()), lr=5e-4)
    bce = nn.BCEWithLogitsLoss()
    t0 = time.time()
    gan.train()
    for _ in range(epochs):
        idx = torch.randperm(len(tr_t), device=DEVICE)
        for i in range(0, len(tr_t), batch_size):
            xb = tr_t[idx[i:i + batch_size]]
            if len(xb) < 2:
                continue
            # Discriminator step
            with torch.no_grad():
                xh_det, _, _ = gan(xb)
            real_logit = gan.disc_out(gan.disc_feat(xb))
            fake_logit = gan.disc_out(gan.disc_feat(xh_det))
            d_loss = 0.5 * (bce(real_logit, torch.ones_like(real_logit)) + bce(fake_logit, torch.zeros_like(fake_logit)))
            opt_d.zero_grad()
            d_loss.backward()
            opt_d.step()

            # Generator step (adversarial feature matching + reconstruction + latent consistency)
            xh, z, z_hat = gan(xb)
            f_real = gan.disc_feat(xb).detach()
            f_fake = gan.disc_feat(xh)
            loss_adv = nn.functional.mse_loss(f_fake, f_real)
            loss_con = nn.functional.l1_loss(xh, xb)
            loss_enc = nn.functional.mse_loss(z_hat, z)
            g_loss = 1.0 * loss_adv + 50.0 * loss_con + 1.0 * loss_enc
            opt_g.zero_grad()
            g_loss.backward()
            opt_g.step()
    gan.eval()
    t_inf0 = time.time()
    with torch.no_grad():
        xh_v, z_v, zh_v = gan(val_t)
        val_s = (((xh_v - val_t) ** 2).mean(dim=1) + 0.5 * ((z_v - zh_v) ** 2).mean(dim=1)).cpu().numpy()
        xh_t, z_t, zh_t = gan(te_t)
        te_s = (((xh_t - te_t) ** 2).mean(dim=1) + 0.5 * ((z_t - zh_t) ** 2).mean(dim=1)).cpu().numpy()
    ms_per_req = (time.time() - t_inf0) * 1000.0 / len(te_t)
    th_val = float(np.quantile(val_s, 0.99))
    m_gan = eval_scores(y_te, te_s, thresh=th_val)
    m_gan["best_f1_oracle_ref"] = eval_scores(y_te, te_s)["f1"]
    m_gan["train_sec"] = round(time.time() - t0, 2)
    m_gan["infer_ms_per_req"] = round(ms_per_req, 4)
    results["models"]["FUR_GANomaly"] = m_gan
    print("  FUR_GANomaly:", m_gan, flush=True)
    return results


# =============================================================================
# PART B: ModSec-Learn (OWASP CRS SQLi Rule Feature Learning on 50k Payloads)
# =============================================================================
CRS_SQLI_RULES = [
    ("942100_libinjection_sqli_sig", re.compile(r"(?i)(union\s+(all\s+)?select|select\s+.+\s+from|insert\s+into|update\s+\w+\s+set|delete\s+from)")),
    ("942110_sqli_common_keywords", re.compile(r"(?i)\b(union|select|where|having|group\s+by|order\s+by|limit\s+\d)\b")),
    ("942120_sqli_operator_tautology", re.compile(r"(?i)(\bor\b|\band\b)\s+['\"]?\d+['\"]?\s*=\s*['\"]?\d+")),
    ("942130_tautology_quoted", re.compile(r"(?i)['\"]\s*(or|and)\s*['\"][^'\"]+['\"]\s*=\s*['\"]")),
    ("942140_db_names_schema", re.compile(r"(?i)(information_schema|sysobjects|syscolumns|pg_catalog|mysql\.user|sqlite_master)")),
    ("942150_sql_functions", re.compile(r"(?i)\b(concat|group_concat|char|chr|ascii|substring|substr|mid|cast|convert|coalesce|hex|unhex)\s*\(")),
    ("942160_time_based_blind", re.compile(r"(?i)\b(sleep|benchmark|waitfor\s+delay|pg_sleep|dbms_pipe\.receive_message)\b")),
    ("942170_sql_benchmark_heavy", re.compile(r"(?i)(benchmark\s*\(\s*\d+|sleep\s*\(\s*\d+|pg_sleep\s*\(\s*\d+)")),
    ("942180_basic_auth_bypass", re.compile(r"(?i)('\s*or\s*'1'\s*=\s*'1|'\s*or\s*1\s*=\s*1|admin'\s*--)")),
    ("942190_mssql_exec_xp", re.compile(r"(?i)\b(xp_cmdshell|sp_executesql|exec\s*\(|execute\s+immediate)\b")),
    ("942200_mysql_comment_inline", re.compile(r"(/\*!|\*/|--\s|--$|#|%23)")),
    ("942210_chained_sqli_semicolon", re.compile(r"(?i);\s*(select|drop|insert|update|delete|alter|create|exec|declare)")),
    ("942220_integer_overflow_cast", re.compile(r"(?i)\b(extractvalue|updatexml|floor\s*\(\s*rand|exp\s*\(\s*~)\b")),
    ("942230_conditional_sqli", re.compile(r"(?i)\b(case\s+when|if\s*\(|iif\s*\(|elt\s*\(|make_set\s*\()\b")),
    ("942240_hex_encoding_payload", re.compile(r"(?i)(0x[0-9a-f]{4,}|char\(\d+(,\d+)+\))")),
    ("942250_file_io_sqli", re.compile(r"(?i)\b(load_file|into\s+outfile|into\s+dumpfile)\b")),
    ("942260_quote_paren_anomaly", re.compile(r"(['\"])\s*\)\s*(or|and|union|--|#)", re.IGNORECASE)),
    ("942270_union_all_select", re.compile(r"(?i)union(\s+all|\s+distinct)?\s+select")),
    ("942280_postgres_cast_op", re.compile(r"(?i)(::\s*(int|text|varchar|numeric)|pg_user|current_database\s*\()")),
    ("942290_oracle_dual_rownum", re.compile(r"(?i)(\bfrom\s+dual\b|\brownum\b|utl_http|utl_inaddr)")),
    ("942300_stacked_comment_obf", re.compile(r"/\*[^*]*\*/")),
    ("942310_boolean_comparison", re.compile(r"(?i)\b(or|and)\b\s+\d+\s*[<>!=]+\s*\d+")),
    ("942320_like_rlike_regexp", re.compile(r"(?i)\b(rlike|regexp|sounds\s+like)\b")),
    ("942330_null_union_probe", re.compile(r"(?i)(union\s+select\s+null|null\s*,\s*null)")),
    ("942340_single_quote_escape", re.compile(r"(''|\\'|%27|%2527)")),
    ("942350_double_dash_or_hash", re.compile(r"(--|\#|\x00)")),
    ("942360_order_by_column_idx", re.compile(r"(?i)order\s+by\s+\d{1,3}\b")),
    ("942370_having_clause_probe", re.compile(r"(?i)\bhaving\s+\d+\s*=\s*\d+")),
    ("942380_subquery_paren_select", re.compile(r"(?i)\(\s*select\s+")),
    ("942390_waitfor_time_mssql", re.compile(r"(?i)waitfor\s+(delay|time)")),
    ("942400_sql_meta_chars_dense", re.compile(r"['\"();]{3,}")),
    ("942410_version_user_probe", re.compile(r"(?i)(@@version|@@datadir|version\s*\(\)|user\s*\(\)|database\s*\(\))")),
    ("942420_special_char_ratio", re.compile(r"[<>'\"\\;`]{2,}")),
    ("942430_multi_quote_balance", re.compile(r"'.*'.*'")),
    ("942440_sql_comment_seq", re.compile(r"(?i)(--|#|/\*|\*/|;--)")),
    ("942450_hex_or_url_obfuscation", re.compile(r"(?i)(%20union%20|%20select%20|%20or%20|%20and%20)")),
]


def extract_crs_matrix(payloads):
    n = len(payloads)
    m = len(CRS_SQLI_RULES)
    X = np.zeros((n, m), dtype=np.float32)
    for i, raw in enumerate(payloads):
        s = str(raw)
        dec = urllib.parse.unquote_plus(s)
        comb = s + " " + dec if dec != s else s
        for j, (_, pat) in enumerate(CRS_SQLI_RULES):
            if pat.search(comb):
                X[i, j] = 1.0
    return X


def run_modsec_learn():
    print("\n=== PART B: ModSec-Learn (OWASP CRS Rule Learning on 50k Payloads) ===", flush=True)
    ds_dir = REPO_EXT / "modsec-learn" / "modsec-learn-main" / "data" / "dataset"
    leg_tr = json.loads((ds_dir / "legitimate_train.json").read_text(encoding="utf-8"))
    mal_tr = json.loads((ds_dir / "malicious_train.json").read_text(encoding="utf-8"))
    leg_te = json.loads((ds_dir / "legitimate_test.json").read_text(encoding="utf-8"))
    mal_te = json.loads((ds_dir / "malicious_test.json").read_text(encoding="utf-8"))

    tr_payloads = leg_tr + mal_tr
    y_tr = np.array([0] * len(leg_tr) + [1] * len(mal_tr), dtype=int)
    te_payloads = leg_te + mal_te
    y_te = np.array([0] * len(leg_te) + [1] * len(mal_te), dtype=int)

    t0 = time.time()
    X_tr = extract_crs_matrix(tr_payloads)
    t_ext_tr = time.time() - t0
    t1 = time.time()
    X_te = extract_crs_matrix(te_payloads)
    t_ext_te = time.time() - t1
    us_per_req = (t_ext_te * 1e6) / len(te_payloads)
    print(f"ModSec-Learn CRS matrix: train={X_tr.shape} ({t_ext_tr:.2f}s), test={X_te.shape} ({us_per_req:.1f} us/req)", flush=True)

    models_res = {}

    # Baseline: Default OWASP CRS equal weights (each matched rule adds +5 anomaly score, threshold=5)
    crs_default_scores = X_te.sum(axis=1) * 5.0
    m_def = eval_scores(y_te, crs_default_scores, thresh=5.0)
    m_def["active_rules"] = int(len(CRS_SQLI_RULES))
    m_def["us_per_req"] = round(us_per_req, 2)
    models_res["Default_OWASP_CRS_EqualWeight"] = m_def
    print("  Default_OWASP_CRS:", m_def, flush=True)

    # Learned models: L1/L2 LinearSVC & LogisticRegression (matching ModSec-Learn paper)
    learners = [
        ("ModSecLearn_LinearSVC_L2", LinearSVC(penalty="l2", C=1.0, dual="auto", max_iter=5000, random_state=SEED)),
        ("ModSecLearn_LinearSVC_L1", LinearSVC(penalty="l1", C=0.5, dual=False, max_iter=5000, random_state=SEED)),
        ("ModSecLearn_LogReg_L2", LogisticRegression(penalty="l2", C=1.0, max_iter=1000, random_state=SEED)),
        ("ModSecLearn_LogReg_L1", LogisticRegression(penalty="l1", C=0.5, solver="liblinear", max_iter=1000, random_state=SEED)),
    ]
    for name, clf in learners:
        clf.fit(X_tr, y_tr)
        if hasattr(clf, "decision_function"):
            sc = clf.decision_function(X_te)
            tr_sc = clf.decision_function(X_tr)
        else:
            sc = clf.predict_proba(X_te)[:, 1]
            tr_sc = clf.predict_proba(X_tr)[:, 1]
        # Calibrate threshold at 1% FPR on training legitimate requests
        th = float(np.quantile(tr_sc[y_tr == 0], 0.99))
        m = eval_scores(y_te, sc, thresh=th)
        w = clf.coef_.ravel()
        m["active_rules"] = int(np.sum(np.abs(w) > 1e-3))
        m["total_rules"] = int(len(w))
        m["us_per_req"] = round(us_per_req, 2)
        models_res[name] = m
        print(f"  {name}:", m, flush=True)

    return {
        "dataset": "ModSec-Learn Official Dataset (40,000 train / 10,000 test HTTP SQLi & legitimate payloads)",
        "n_train": int(len(y_tr)),
        "n_test": int(len(y_te)),
        "n_crs_rules": int(len(CRS_SQLI_RULES)),
        "models": models_res,
    }


def main():
    out = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "device": str(DEVICE),
        "fur_api": run_furapi(),
        "modsec_learn": run_modsec_learn(),
    }
    OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved Risk 1 Extended results -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
