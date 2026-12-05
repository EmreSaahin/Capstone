"""Download CIFAR-10 and CIFAR-10-C and generate verified 45k/5k (2.5k+2.5k) splits."""

from __future__ import annotations

import argparse
import sys
import tarfile
import urllib.request
from pathlib import Path

from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from torchvision import datasets

from src.data.cifar_splits import create_or_load_splits
from src.utils.repro import get_all_corruptions, load_config


class _TqdmDownloadHook:
    def __init__(self, desc: str) -> None:
        self.pbar: tqdm | None = None
        self.desc = desc

    def __call__(self, block_num: int, block_size: int, total_size: int) -> None:
        if self.pbar is None:
            self.pbar = tqdm(total=total_size, unit="B", unit_scale=True, desc=self.desc)
        downloaded = block_num * block_size
        if total_size > 0:
            self.pbar.update(min(downloaded, total_size) - self.pbar.n)
        if total_size > 0 and downloaded >= total_size:
            self.pbar.close()


def download_cifar10c(cfg: dict, skip_download: bool = False) -> Path:
    raw_dir = ROOT / cfg["paths"]["data_raw"]
    raw_dir.mkdir(parents=True, exist_ok=True)
    cifar10c_dir = raw_dir / "CIFAR-10-C"
    tar_path = raw_dir / "CIFAR-10-C.tar"

    expected = get_all_corruptions(cfg)
    if cifar10c_dir.exists() and all((cifar10c_dir / f"{c}.npy").exists() for c in expected) and (cifar10c_dir / "labels.npy").exists():
        print(f"[OK] CIFAR-10-C already extracted and verified at {cifar10c_dir}")
        return cifar10c_dir

    if skip_download:
        print("[SKIP] Skipping CIFAR-10-C download as requested.")
        return cifar10c_dir

    url = cfg["data"]["cifar10c_url"]
    if not tar_path.exists():
        print(f"[INFO] Downloading CIFAR-10-C (~2.9 GB) from Zenodo: {url}")
        urllib.request.urlretrieve(url, tar_path, reporthook=_TqdmDownloadHook("CIFAR-10-C.tar"))
    else:
        print(f"[INFO] Found existing archive at {tar_path}, extracting...")

    print(f"[INFO] Extracting {tar_path} -> {raw_dir}")
    with tarfile.open(tar_path, "r") as tar:
        tar.extractall(path=raw_dir)

    missing = [c for c in expected if not (cifar10c_dir / f"{c}.npy").exists()]
    if missing or not (cifar10c_dir / "labels.npy").exists():
        raise RuntimeError(f"CIFAR-10-C verification failed! Missing: {missing}")

    tar_path.unlink(missing_ok=True)
    print(f"[OK] CIFAR-10-C extracted and all 15 corruptions + labels verified!")
    return cifar10c_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare CIFAR-10, deterministic splits, and CIFAR-10-C.")
    parser.add_argument("--skip-cifar10c", action="store_true", help="Only prepare CIFAR-10 and splits.")
    parser.add_argument("--force-splits", action="store_true", help="Regenerate split file.")
    args = parser.parse_args()

    cfg = load_config()
    raw_dir = ROOT / cfg["paths"]["data_raw"]
    raw_dir.mkdir(parents=True, exist_ok=True)

    print("[1/3] Downloading / verifying CIFAR-10 (train + test)...")
    datasets.CIFAR10(root=str(raw_dir), train=True, download=True)
    datasets.CIFAR10(root=str(raw_dir), train=False, download=True)

    print("[2/3] Generating / verifying stratified 45k/5k (2.5k+2.5k) hold-out splits...")
    splits = create_or_load_splits(cfg, force=args.force_splits)
    print(f"      Counts: {splits['counts']}")
    print(f"      Train class balance: {splits['class_distribution']['train']}")
    print(f"      Cal-T class balance: {splits['class_distribution']['cal_t']}")
    print(f"      Cal-Beta class balance: {splits['class_distribution']['cal_beta']}")

    print("[3/3] Preparing CIFAR-10-C benchmark...")
    download_cifar10c(cfg, skip_download=args.skip_cifar10c)
    print("\n[DONE] Data preparation complete!")


if __name__ == "__main__":
    main()
