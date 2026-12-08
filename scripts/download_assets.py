"""Download SINet-V2 official weights and NC4K dataset cleanly."""
import argparse
import os
import zipfile
from pathlib import Path
import gdown

ROOT = Path(__file__).resolve().parent.parent


def download_sinet_weights() -> None:
    out_dir = ROOT / "checkpoints" / "SINet_V2"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "Net_epoch_best.pth"
    if out_path.exists() and out_path.stat().st_size > 50_000_000:
        print(f"[OK] SINet-V2 weights already exist: {out_path} ({out_path.stat().st_size/1e6:.1f} MB)")
        return
    file_id = "1D3RKQ8Nzd0ArV_c47StVKEuaoYTwnclR"
    url = f"https://drive.google.com/uc?id={file_id}"
    print(f"[DL] Downloading SINet-V2 weights to {out_path} ...")
    gdown.download(url, str(out_path), quiet=False, fuzzy=True)
    print(f"[DONE] Saved {out_path} ({out_path.stat().st_size/1e6:.1f} MB)")


def download_nc4k() -> None:
    data_dir = ROOT / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    extract_dir = data_dir / "NC4K"
    zip_path = data_dir / "NC4K.zip"

    if extract_dir.exists() and any(extract_dir.rglob("*.jpg")):
        print(f"[OK] NC4K already extracted in {extract_dir}")
        return

    if not (zip_path.exists() and zip_path.stat().st_size > 100_000_000):
        file_id = "1kzpX_U3gbgO9MuwZIWTuRVpiB7V6yrAQ"
        url = f"https://drive.google.com/uc?id={file_id}"
        print(f"[DL] Downloading NC4K.zip to {zip_path} ...")
        gdown.download(url, str(zip_path), quiet=False, fuzzy=True)

    print(f"[UNZIP] Extracting {zip_path} ({zip_path.stat().st_size/1e6:.1f} MB) -> {extract_dir} ...")
    extract_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_dir)
    print(f"[DONE] Extracted NC4K into {extract_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", choices=["sinet", "nc4k", "all"], default="all")
    args = parser.parse_args()
    if args.only in ("sinet", "all"):
        download_sinet_weights()
    if args.only in ("nc4k", "all"):
        download_nc4k()
