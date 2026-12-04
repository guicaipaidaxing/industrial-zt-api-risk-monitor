import hashlib
import json
import time
import zipfile
from pathlib import Path

import certifi
import requests

TRACKS_DIR = Path(__file__).resolve().parent
ARCHIVES_DIR = TRACKS_DIR / "archives"
HF_DIR = TRACKS_DIR / "hf_cache" / "SecBERT"
HAI_DIR = TRACKS_DIR / "datasets" / "hai_20_07"
BIN_DIR = TRACKS_DIR / "bin"
MANIFEST_PATH = TRACKS_DIR / "download_manifest.json"

MAX_TOTAL_BYTES = int(1.35 * 1024**3)  # 1.35 GB hard cap
MAX_SINGLE_FILE_BYTES = 450 * 1024 * 1024  # 450 MB per single artifact

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) PlanA-Repro/1.0"})
SESSION.verify = certifi.where()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def is_git_lfs_pointer(path: Path) -> bool:
    if not path.exists() or path.stat().st_size > 1024:
        return False
    try:
        txt = path.read_text(encoding="utf-8", errors="ignore")
        return txt.startswith("version https://git-lfs.github.com/spec/v1")
    except Exception:
        return False


def is_html_file(path: Path) -> bool:
    if not path.exists() or path.stat().st_size == 0:
        return True
    with path.open("rb") as f:
        head = f.read(64).lstrip().lower()
    return head.startswith(b"<!doctype html") or head.startswith(b"<html")


def is_valid_cached(dest: Path) -> bool:
    if not dest.exists() or dest.stat().st_size == 0:
        return False
    if is_git_lfs_pointer(dest) or is_html_file(dest):
        return False
    if dest.suffix.lower() == ".zip" and not zipfile.is_zipfile(dest):
        return False
    return True


def download_url(url: str, dest: Path, current_total: int, timeout: int = 120) -> tuple[int, str]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if is_valid_cached(dest):
        return dest.stat().st_size, sha256_file(dest)
    elif dest.exists():
        dest.unlink(missing_ok=True)

    with SESSION.get(url, stream=True, timeout=timeout, allow_redirects=True) as resp:
        resp.raise_for_status()
        ctype = (resp.headers.get("Content-Type") or "").lower()
        if "text/html" in ctype:
            raise RuntimeError(f"Unexpected HTML response from {url} (Content-Type: {ctype})")

        cl = resp.headers.get("Content-Length")
        if cl and cl.isdigit():
            cl_int = int(cl)
            if cl_int > MAX_SINGLE_FILE_BYTES:
                raise RuntimeError(f"Aborting {url}: size {cl_int} exceeds single-file cap {MAX_SINGLE_FILE_BYTES}")
            if current_total + cl_int > MAX_TOTAL_BYTES:
                raise RuntimeError(f"Aborting {url}: total {current_total + cl_int} exceeds 1.35 GB budget")

        tmp = dest.with_suffix(dest.suffix + ".part")
        downloaded = 0
        h = hashlib.sha256()
        with tmp.open("wb") as out:
            for chunk in resp.iter_content(chunk_size=256 * 1024):
                if not chunk:
                    continue
                downloaded += len(chunk)
                if downloaded > MAX_SINGLE_FILE_BYTES:
                    raise RuntimeError(f"Stream aborted {url}: exceeded single-file cap")
                if current_total + downloaded > MAX_TOTAL_BYTES:
                    raise RuntimeError(f"Stream aborted {url}: exceeded 1.35 GB total budget")
                out.write(chunk)
                h.update(chunk)

    tmp.replace(dest)
    if not is_valid_cached(dest):
        dest.unlink(missing_ok=True)
        raise RuntimeError(f"Downloaded file failed validation (HTML, LFS pointer, or corrupt zip): {dest.name}")
    return downloaded, h.hexdigest()


def try_urls(urls: list[str], dest: Path, current_total: int, timeout: int = 180) -> dict:
    last_err = None
    for url in urls:
        try:
            print(f"Downloading -> {dest.name} from {url}", flush=True)
            t0 = time.time()
            sz, digest = download_url(url, dest, current_total, timeout=timeout)
            dt = time.time() - t0
            print(f"  OK: {sz / (1024*1024):.2f} MB in {dt:.1f}s", flush=True)
            return {"url": url, "path": str(dest), "bytes": sz, "sha256": digest, "status": "ok"}
        except Exception as e:
            last_err = str(e)
            print(f"  Failed ({url}): {e}", flush=True)
    raise RuntimeError(f"All URLs failed for {dest.name}: {last_err}")


def fetch_json(url: str, timeout: int = 30):
    resp = SESSION.get(url, headers={"Accept": "application/vnd.github.v3+json"}, timeout=timeout)
    resp.raise_for_status()
    return resp.json()


def main():
    ARCHIVES_DIR.mkdir(parents=True, exist_ok=True)
    HF_DIR.mkdir(parents=True, exist_ok=True)
    HAI_DIR.mkdir(parents=True, exist_ok=True)
    BIN_DIR.mkdir(parents=True, exist_ok=True)

    # Remove previously broken anti-bot HTML file if present
    bad_ecml = ARCHIVES_DIR / "ecml_pkdd_2007.zip"
    if bad_ecml.exists() and not is_valid_cached(bad_ecml):
        bad_ecml.unlink(missing_ok=True)

    manifest_items = []
    total_bytes = 0

    def record(item: dict):
        nonlocal total_bytes
        manifest_items.append(item)
        total_bytes += item["bytes"]

    # 1. Core GitHub repositories & cross-source HTTP attack datasets
    github_zips = [
        ("track1_web_attacks", "Web-Application-Attack-Datasets.zip", [
            "https://github.com/msudol/Web-Application-Attack-Datasets/archive/refs/heads/master.zip",
            "https://github.com/msudol/Web-Application-Attack-Datasets/archive/refs/heads/main.zip",
        ]),
        ("track2_anograph", "AnoGraph.zip", [
            "https://github.com/Stream-AD/AnoGraph/archive/refs/heads/main.zip",
            "https://github.com/Stream-AD/AnoGraph/archive/refs/heads/master.zip",
        ]),
        ("track4_neurallog", "NeuralLog.zip", [
            "https://github.com/LogIntelligence/NeuralLog/archive/refs/heads/main.zip",
            "https://github.com/LogIntelligence/NeuralLog/archive/refs/heads/master.zip",
        ]),
        ("track4_logdeep", "logdeep.zip", [
            "https://github.com/d0ng1ee/logdeep/archive/refs/heads/master.zip",
            "https://github.com/d0ng1ee/logdeep/archive/refs/heads/main.zip",
        ]),
        ("track4_k8s_audit", "kubernetes-event-dataset.zip", [
            "https://github.com/hkerma/kubernetes-event-dataset/archive/refs/heads/main.zip",
            "https://github.com/hkerma/kubernetes-event-dataset/archive/refs/heads/master.zip",
        ]),
        ("track5_tranad", "TranAD.zip", [
            "https://github.com/imperial-qore/TranAD/archive/refs/heads/main.zip",
            "https://github.com/imperial-qore/TranAD/archive/refs/heads/master.zip",
        ]),
        ("track5_usad", "usad.zip", [
            "https://github.com/manigalati/usad/archive/refs/heads/master.zip",
            "https://github.com/manigalati/usad/archive/refs/heads/main.zip",
        ]),
        ("track5_gdn", "GDN.zip", [
            "https://github.com/d-ailin/GDN/archive/refs/heads/main.zip",
            "https://github.com/d-ailin/GDN/archive/refs/heads/master.zip",
        ]),
        ("track5_transcendent", "transcendent-release.zip", [
            "https://github.com/s2labres/transcendent-release/archive/refs/heads/main.zip",
            "https://github.com/s2labres/transcendent-release/archive/refs/heads/master.zip",
        ]),
        ("track5_batadal", "batadal.zip", [
            "https://github.com/scy-phy/www.batadal.net/archive/refs/heads/master.zip",
            "https://github.com/scy-phy/www.batadal.net/archive/refs/heads/main.zip",
        ]),
        ("track6_doxa", "doxa.zip", [
            "https://github.com/ctoth/doxa/archive/refs/heads/main.zip",
            "https://github.com/ctoth/doxa/archive/refs/heads/master.zip",
        ]),
    ]

    for tag, fname, urls in github_zips:
        res = try_urls(urls, ARCHIVES_DIR / fname, total_bytes, timeout=180)
        res["tag"] = tag
        record(res)

    # 2. HDFS_v1.zip from Zenodo (~186.6 MB)
    hdfs_res = try_urls(
        ["https://zenodo.org/records/8196385/files/HDFS_v1.zip?download=1"],
        ARCHIVES_DIR / "HDFS_v1.zip",
        total_bytes,
        timeout=300,
    )
    hdfs_res["tag"] = "track4_hdfs_v1"
    record(hdfs_res)

    # 3. SecBERT weights & tokenizer from HuggingFace (hf-mirror first, huggingface.co fallback)
    required_secbert = ["config.json", "vocab.txt", "pytorch_model.bin"]
    optional_secbert = ["tokenizer_config.json", "special_tokens_map.json", "tokenizer.json"]
    for sf in required_secbert:
        urls = [
            f"https://hf-mirror.com/jackaduma/SecBERT/resolve/main/{sf}",
            f"https://huggingface.co/jackaduma/SecBERT/resolve/main/{sf}",
        ]
        res = try_urls(urls, HF_DIR / sf, total_bytes, timeout=300)
        res["tag"] = "track1_secbert"
        record(res)
    for sf in optional_secbert:
        urls = [
            f"https://hf-mirror.com/jackaduma/SecBERT/resolve/main/{sf}",
            f"https://huggingface.co/jackaduma/SecBERT/resolve/main/{sf}",
        ]
        try:
            res = try_urls(urls, HF_DIR / sf, total_bytes, timeout=60)
            res["tag"] = "track1_secbert"
            record(res)
        except Exception as e:
            print(f"  Optional SecBERT file {sf} skipped: {e}", flush=True)

    # 4. HAI 20.07 real industrial dataset (inspect directory via GitHub API, download train1/train2/test1/test2)
    hai_dir_api = "https://api.github.com/repos/icsdataset/hai/contents/hai-20.07"
    print(f"Inspecting HAI directory: {hai_dir_api}", flush=True)
    hai_entries = fetch_json(hai_dir_api)
    wanted_hai = [
        e for e in hai_entries
        if e.get("name", "").endswith((".csv.gz", ".csv"))
        and any(e["name"].startswith(p) for p in ("train1", "train2", "test1", "test2"))
    ]
    if not wanted_hai:
        raise RuntimeError(f"No matching train/test files found in {hai_dir_api}")
    # Order train1, test1, train2, test2 so at least one complete train+test pair is always fetched within budget
    priority_order = {"train1": 0, "test1": 1, "train2": 2, "test2": 3}
    wanted_hai.sort(key=lambda x: min((v for k, v in priority_order.items() if x["name"].startswith(k)), default=99))
    for entry in wanted_hai:
        name = entry["name"]
        rel_path = entry["path"]
        approx_sz = int(entry.get("size") or 0)
        if approx_sz and total_bytes + approx_sz > MAX_TOTAL_BYTES - 40 * 1024 * 1024:
            print(f"  Skipping optional HAI split {name} (~{approx_sz/1024**2:.1f} MB) to reserve budget for OPA.", flush=True)
            continue
        candidate_urls = []
        if entry.get("download_url"):
            candidate_urls.append(entry["download_url"])
        candidate_urls.append(f"https://media.githubusercontent.com/media/icsdataset/hai/master/{rel_path}")
        res = try_urls(candidate_urls, HAI_DIR / name, total_bytes, timeout=300)
        res["tag"] = "track5_hai_20_07"
        record(res)

    # 5. OPA binary (opa_windows_amd64.exe)
    opa_urls = ["https://openpolicyagent.org/downloads/latest/opa_windows_amd64.exe"]
    try:
        rel_info = fetch_json("https://api.github.com/repos/open-policy-agent/opa/releases/latest")
        for asset in rel_info.get("assets", []):
            if asset.get("name") == "opa_windows_amd64.exe" and asset.get("browser_download_url"):
                opa_urls.append(asset["browser_download_url"])
    except Exception as e:
        print(f"Warning: could not query OPA GitHub releases API: {e}", flush=True)
    opa_res = try_urls(opa_urls, BIN_DIR / "opa.exe", total_bytes, timeout=180)
    opa_res["tag"] = "track6_opa"
    record(opa_res)

    manifest = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "budget_bytes": MAX_TOTAL_BYTES,
        "total_bytes": total_bytes,
        "total_mb": round(total_bytes / (1024 * 1024), 2),
        "total_gb": round(total_bytes / (1024**3), 4),
        "items": manifest_items,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"\nALL DOWNLOADS COMPLETE. Total traffic: {manifest['total_mb']:.2f} MB ({manifest['total_gb']:.4f} GB)",
        flush=True,
    )


if __name__ == "__main__":
    main()
