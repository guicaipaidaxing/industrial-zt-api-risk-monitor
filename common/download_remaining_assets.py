# -*- coding: utf-8 -*-
"""
Download all remaining method source archives and lightweight public datasets (~429 MB total)
into e:\API动态监测模型\repro\tracks\{archives_ext, repos_ext, datasets_ext}.
Records exact downloaded bytes in remaining_download_manifest.json.
"""
import hashlib
import json
import tarfile
import time
import zipfile
from pathlib import Path
import requests

ROOT = Path(__file__).resolve().parents[1]
TRACK_DIR = ROOT / "repro" / "tracks"
ARCH_DIR = TRACK_DIR / "archives_ext"
REPO_DIR = TRACK_DIR / "repos_ext"
DATA_DIR = TRACK_DIR / "datasets_ext"
MANIFEST = TRACK_DIR / "remaining_download_manifest.json"

for d in (ARCH_DIR, REPO_DIR, DATA_DIR):
    d.mkdir(parents=True, exist_ok=True)

SESSION = requests.Session()
SESSION.headers["User-Agent"] = "industrial-zt-api-repro-downloader"

ASSETS = [
    # GitHub source zips (head archive, much smaller than full git history)
    ("repo_FUR-API", "https://github.com/yijunL/FUR-API/archive/refs/heads/main.zip", ARCH_DIR / "FUR-API.zip", REPO_DIR / "FUR-API", "zip"),
    ("repo_modsec-learn", "https://github.com/pralab/modsec-learn/archive/refs/heads/main.zip", ARCH_DIR / "modsec-learn.zip", REPO_DIR / "modsec-learn", "zip"),
    ("data_modsec-learn", "https://github.com/pralab/modsec-learn-dataset/archive/refs/heads/main.zip", ARCH_DIR / "modsec-learn-dataset.zip", DATA_DIR / "modsec-learn-dataset", "zip"),
    ("repo_LAN", "https://github.com/Li1Neo/LAN/archive/refs/heads/main.zip", ARCH_DIR / "LAN.zip", REPO_DIR / "LAN", "zip"),
    ("repo_Euler", "https://github.com/iHeartGraph/Euler/archive/refs/heads/main.zip", ARCH_DIR / "Euler.zip", REPO_DIR / "Euler", "zip"),
    ("repo_Pikachu", "https://github.com/rpaudel42/Pikachu/archive/refs/heads/master.zip", ARCH_DIR / "Pikachu.zip", REPO_DIR / "Pikachu", "zip"),
    ("repo_TADDY", "https://github.com/yuetan031/TADDY_pytorch/archive/refs/heads/main.zip", ARCH_DIR / "TADDY_pytorch.zip", REPO_DIR / "TADDY_pytorch", "zip"),
    ("repo_GTrace", "https://github.com/NetManAIOps/GTrace/archive/refs/heads/main.zip", ARCH_DIR / "GTrace.zip", REPO_DIR / "GTrace", "zip"),
    ("repo_TraceVAE", "https://github.com/NetManAIOps/TraceVAE/archive/refs/heads/main.zip", ARCH_DIR / "TraceVAE.zip", REPO_DIR / "TraceVAE", "zip"),
    ("repo_Eadro", "https://github.com/BEbillionaireUSD/Eadro/archive/refs/heads/main.zip", ARCH_DIR / "Eadro.zip", REPO_DIR / "Eadro", "zip"),
    ("repo_logbert", "https://github.com/HelenGuohx/logbert/archive/refs/heads/main.zip", ARCH_DIR / "logbert.zip", REPO_DIR / "logbert", "zip"),
    ("repo_OWAD", "https://github.com/dongtsi/OWAD/archive/refs/heads/main.zip", ARCH_DIR / "OWAD.zip", REPO_DIR / "OWAD", "zip"),
    ("repo_Kitsune", "https://github.com/ymirsky/Kitsune-py/archive/refs/heads/master.zip", ARCH_DIR / "Kitsune-py.zip", REPO_DIR / "Kitsune-py", "zip"),
]


def resolve_zenodo_eadro_urls():
    """Fetch exact Zenodo download links for Eadro TT & SN datasets."""
    r = SESSION.get("https://zenodo.org/api/records/7615393", timeout=30)
    r.raise_for_status()
    out = []
    for f in r.json().get("files", []):
        key = f.get("key", "")
        dl = f.get("links", {}).get("self", "")
        if "TT" in key and key.endswith(".zip") and dl:
            out.append(("data_eadro_TT", dl, ARCH_DIR / "TT_Dataset.zip", DATA_DIR / "eadro_TT", "zip"))
        elif "SN" in key and key.endswith(".zip") and dl:
            out.append(("data_eadro_SN", dl, ARCH_DIR / "SN_Dataset.zip", DATA_DIR / "eadro_SN", "zip"))
    return out


def resolve_cert_urls():
    """Fetch exact Figshare download URLs for CMU CERT r1.tar.bz2 and answers.tar.bz2."""
    r = SESSION.get("https://api.figshare.com/v2/articles/12841247", timeout=30)
    r.raise_for_status()
    out = []
    for f in r.json().get("files", []):
        name = f.get("name", "")
        if name in ("r1.tar.bz2", "answers.tar.bz2"):
            tag = "data_cert_r1" if name == "r1.tar.bz2" else "data_cert_answers"
            dest_dir = DATA_DIR / ("cert_r1" if name == "r1.tar.bz2" else "cert_answers")
            out.append((tag, f["download_url"], ARCH_DIR / name, dest_dir, "tar.bz2"))
    return out


def download_file(url: str, dest: Path):
    if dest.exists() and dest.stat().st_size > 1024:
        return dest.stat().st_size, True
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(3):
        try:
            with SESSION.get(url, stream=True, timeout=60, allow_redirects=True) as resp:
                resp.raise_for_status()
                total = 0
                with open(tmp, "wb") as f:
                    for chunk in resp.iter_content(chunk_size=1024 * 256):
                        if chunk:
                            f.write(chunk)
                            total += len(chunk)
            tmp.replace(dest)
            return total, False
        except Exception as e:
            print(f"  [retry {attempt+1}/3] {dest.name}: {e}", flush=True)
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"Failed to download {url}")


def extract_archive(arc: Path, dest_dir: Path, kind: str):
    if dest_dir.exists() and any(dest_dir.iterdir()):
        return
    dest_dir.mkdir(parents=True, exist_ok=True)
    if kind == "zip":
        with zipfile.ZipFile(arc, "r") as zf:
            zf.extractall(dest_dir)
    elif kind == "tar.bz2":
        with tarfile.open(arc, "r:bz2") as tf:
            tf.extractall(dest_dir)


def main():
    t0 = time.time()
    all_assets = list(ASSETS)
    try:
        all_assets.extend(resolve_zenodo_eadro_urls())
    except Exception as e:
        print(f"WARN: failed to resolve Zenodo Eadro URLs: {e}", flush=True)
    try:
        all_assets.extend(resolve_cert_urls())
    except Exception as e:
        print(f"WARN: failed to resolve CERT URLs: {e}", flush=True)

    records = []
    total_bytes = 0
    for name, url, arc_path, dest_dir, kind in all_assets:
        print(f"[GET] {name} ...", flush=True)
        sz, cached = download_file(url, arc_path)
        total_bytes += sz
        print(f"      -> {sz/1024/1024:.2f} MB ({'cached' if cached else 'downloaded'})", flush=True)
        try:
            extract_archive(arc_path, dest_dir, kind)
            extracted = True
        except Exception as e:
            print(f"      WARN extract failed for {name}: {e}", flush=True)
            extracted = False
        records.append({
            "name": name,
            "url": url,
            "archive": str(arc_path),
            "bytes": sz,
            "mb": round(sz / 1024 / 1024, 3),
            "extracted": extracted,
            "dest_dir": str(dest_dir),
        })

    manifest = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": round(time.time() - t0, 1),
        "total_bytes": total_bytes,
        "total_mb": round(total_bytes / 1024 / 1024, 2),
        "assets": records,
    }
    MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nDONE! Total downloaded: {manifest['total_mb']:.2f} MB in {manifest['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
