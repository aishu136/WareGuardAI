import os
import zipfile
from pathlib import Path
from typing import Optional
from config import KAGGLE_DOWNLOAD_DIR
import subprocess
import shutil

KAGGLE_RC_DIR = Path.home() / ".kaggle"
KAGGLE_JSON = KAGGLE_RC_DIR / "kaggle.json"

def ensure_kaggle_config() -> None:
    if not KAGGLE_JSON.exists():
        raise RuntimeError(
            "kaggle.json not found. "
            "Download from Kaggle (Account → Create New API Token) and place it at ~/.kaggle/kaggle.json (Linux/macOS) "
            "or C:\\Users\\<You>\\.kaggle\\kaggle.json (Windows). Then set file permission to owner-only."
        )
    # Best-effort set permission on *nix
    try:
        os.chmod(KAGGLE_JSON, 0o600)
    except Exception:
        pass

def download_kaggle_dataset(dataset_slug: str, out_dir: Optional[str] = None) -> str:
    """
    Download & unzip a Kaggle dataset using 'kaggle' CLI.
    Example slug: 'zoya77/warehouse-delivery-box-detection-dataset'
    """
    ensure_kaggle_config()
    out_dir = out_dir or KAGGLE_DOWNLOAD_DIR
    os.makedirs(out_dir, exist_ok=True)

    # Use subprocess to avoid dependency on internal Kaggle APIs
    zip_path = os.path.join(out_dir, "kaggle_dataset.zip")
    if os.path.exists(zip_path):
        os.remove(zip_path)

    cmd = ["kaggle", "datasets", "download", "-d", dataset_slug, "-p", out_dir]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Kaggle download failed: {proc.stderr or proc.stdout}")

    # Find the downloaded zip (Kaggle names vary)
    zips = [p for p in os.listdir(out_dir) if p.lower().endswith(".zip")]
    if not zips:
        # Sometimes Kaggle publishes files not zipped; move all into out_dir/raw
        return out_dir

    # Unzip all
    for z in zips:
        zp = os.path.join(out_dir, z)
        with zipfile.ZipFile(zp, "r") as zf:
            zf.extractall(out_dir)
        os.remove(zp)
    return out_dir

def clear_raw_dir():
    if os.path.exists(KAGGLE_DOWNLOAD_DIR):
        for p in Path(KAGGLE_DOWNLOAD_DIR).glob("*"):
            if p.is_file():
                p.unlink()
            elif p.is_dir():
                shutil.rmtree(p)
