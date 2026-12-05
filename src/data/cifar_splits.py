"""Deterministic CIFAR-10 (45k/5k hold-out) splitting and CIFAR-10-C loaders."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import torch
from PIL import Image
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import Dataset, Subset
from torchvision import datasets, transforms

from src.utils.repro import PROJECT_ROOT


def build_transforms(
    input_size: int = 32,
    normalization: str = "cifar10",
    is_train: bool = False,
    cfg: Dict[str, Any] | None = None,
) -> transforms.Compose:
    if normalization == "imagenet":
        mean = cfg["data"]["imagenet_mean"] if cfg else [0.485, 0.456, 0.406]
        std = cfg["data"]["imagenet_std"] if cfg else [0.229, 0.224, 0.225]
    else:
        mean = cfg["data"]["cifar10_mean"] if cfg else [0.4914, 0.4822, 0.4465]
        std = cfg["data"]["cifar10_std"] if cfg else [0.2470, 0.2435, 0.2616]

    ops = []
    if input_size == 32:
        if is_train:
            ops.extend([
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(),
            ])
    else:
        if is_train:
            ops.extend([
                transforms.Resize((input_size, input_size), interpolation=transforms.InterpolationMode.BILINEAR),
                transforms.RandomHorizontalFlip(),
            ])
        else:
            ops.append(
                transforms.Resize((input_size, input_size), interpolation=transforms.InterpolationMode.BILINEAR)
            )

    ops.extend([
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])
    return transforms.Compose(ops)


def create_or_load_splits(cfg: Dict[str, Any], force: bool = False) -> Dict[str, Any]:
    """Create strict, zero-leakage stratified splits before any training:
    - 45,000 train images (backbone weights only)
    - 5,000 hold-out calibration images, further split into:
        - 2,500 cal_t (temperature fitting)
        - 2,500 cal_beta (beta regularization selection)
    """
    splits_dir = PROJECT_ROOT / cfg["paths"]["splits_dir"]
    splits_dir.mkdir(parents=True, exist_ok=True)
    seed = int(cfg["data"]["split_seed"])
    split_file = splits_dir / f"cifar10_splits_seed{seed}.json"

    if split_file.exists() and not force:
        with open(split_file, "r", encoding="utf-8") as f:
            return json.load(f)

    data_root = PROJECT_ROOT / cfg["paths"]["data_raw"]
    base_train = datasets.CIFAR10(root=str(data_root), train=True, download=True)
    targets = np.array(base_train.targets)

    sss_main = StratifiedShuffleSplit(
        n_splits=1,
        test_size=int(cfg["data"]["num_cal"]),
        random_state=seed,
    )
    train_idx, cal_idx = next(sss_main.split(np.zeros(len(targets)), targets))

    cal_targets = targets[cal_idx]
    sss_cal = StratifiedShuffleSplit(
        n_splits=1,
        test_size=int(cfg["data"]["num_cal_beta"]),
        random_state=seed + 1,
    )
    rel_t_idx, rel_beta_idx = next(sss_cal.split(np.zeros(len(cal_targets)), cal_targets))
    cal_t_idx = cal_idx[rel_t_idx]
    cal_beta_idx = cal_idx[rel_beta_idx]

    set_train = set(train_idx.tolist())
    set_cal = set(cal_idx.tolist())
    set_cal_t = set(cal_t_idx.tolist())
    set_cal_beta = set(cal_beta_idx.tolist())

    assert len(set_train) == 45000, f"Expected 45000 train, got {len(set_train)}"
    assert len(set_cal) == 5000, f"Expected 5000 cal, got {len(set_cal)}"
    assert len(set_train & set_cal) == 0, "LEAKAGE DETECTED between train and cal!"
    assert len(set_cal_t & set_cal_beta) == 0, "LEAKAGE DETECTED between cal_t and cal_beta!"
    assert (set_cal_t | set_cal_beta) == set_cal, "cal_t + cal_beta must equal cal!"

    payload = {
        "split_seed": seed,
        "counts": {
            "train": len(train_idx),
            "cal": len(cal_idx),
            "cal_t": len(cal_t_idx),
            "cal_beta": len(cal_beta_idx),
        },
        "class_distribution": {
            "train": np.bincount(targets[train_idx], minlength=10).tolist(),
            "cal": np.bincount(targets[cal_idx], minlength=10).tolist(),
            "cal_t": np.bincount(targets[cal_t_idx], minlength=10).tolist(),
            "cal_beta": np.bincount(targets[cal_beta_idx], minlength=10).tolist(),
        },
        "train_idx": sorted(train_idx.tolist()),
        "cal_idx": sorted(cal_idx.tolist()),
        "cal_t_idx": sorted(cal_t_idx.tolist()),
        "cal_beta_idx": sorted(cal_beta_idx.tolist()),
    }

    with open(split_file, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    return payload


def get_cifar10_datasets(
    cfg: Dict[str, Any],
    input_size: int = 32,
    normalization: str = "cifar10",
) -> Tuple[Dataset, Dataset, Dataset]:
    """Return (train_45k, cal_5k, test_10k) datasets with clean separation."""
    splits = create_or_load_splits(cfg, force=False)
    data_root = PROJECT_ROOT / cfg["paths"]["data_raw"]

    tf_train = build_transforms(input_size=input_size, normalization=normalization, is_train=True, cfg=cfg)
    tf_eval = build_transforms(input_size=input_size, normalization=normalization, is_train=False, cfg=cfg)

    full_train_aug = datasets.CIFAR10(root=str(data_root), train=True, download=False, transform=tf_train)
    full_train_eval = datasets.CIFAR10(root=str(data_root), train=True, download=False, transform=tf_eval)
    test_ds = datasets.CIFAR10(root=str(data_root), train=False, download=False, transform=tf_eval)

    train_ds = Subset(full_train_aug, splits["train_idx"])
    cal_ds = Subset(full_train_eval, splits["cal_idx"])
    return train_ds, cal_ds, test_ds


class CIFAR10CDataset(Dataset):
    """Dataset for a single (corruption, severity) slice of CIFAR-10-C (10,000 images)."""

    def __init__(
        self,
        cifar10c_dir: str | Path,
        corruption: str,
        severity: int,
        transform: transforms.Compose | None = None,
    ) -> None:
        assert 1 <= severity <= 5, f"Severity must be in [1, 5], got {severity}"
        c_dir = Path(cifar10c_dir)
        img_path = c_dir / f"{corruption}.npy"
        lbl_path = c_dir / "labels.npy"
        if not img_path.exists() or not lbl_path.exists():
            raise FileNotFoundError(f"Missing CIFAR-10-C files in {c_dir}: {img_path.name}")

        start = (severity - 1) * 10000
        end = severity * 10000

        imgs_mmap = np.load(img_path, mmap_mode="r")
        lbls_mmap = np.load(lbl_path, mmap_mode="r")
        self.images = np.array(imgs_mmap[start:end], copy=True)
        self.labels = np.array(lbls_mmap[start:end], dtype=np.int64, copy=True)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img = Image.fromarray(self.images[idx])
        if self.transform is not None:
            img = self.transform(img)
        return img, int(self.labels[idx])
