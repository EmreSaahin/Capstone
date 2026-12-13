from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import List

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.cifar_splits import create_or_load_splits
from src.models.backbones import build_model
from src.utils.repro import load_config


MODELS = ["resnet50", "wrn28_10", "vit_small"]
SEEDS = [42, 43, 44]
SIGMAS = [0.05, 0.10, 0.15, 0.20]


class PerturbedCalDataset(Dataset):

    def __init__(self, images_uint8: np.ndarray, labels: np.ndarray, input_size: int, mean: List[float], std: List[float]) -> None:
        self.images = images_uint8
        self.labels = labels
        ops = []
        if input_size != 32:
            ops.append(transforms.Resize((input_size, input_size), interpolation=transforms.InterpolationMode.BILINEAR))
        ops.extend([transforms.ToTensor(), transforms.Normalize(mean=mean, std=std)])
        self.transform = transforms.Compose(ops)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        return self.transform(Image.fromarray(self.images[idx])), int(self.labels[idx])


def build_perturbed_cal_arrays(base_images: np.ndarray, base_labels: np.ndarray, sigmas: List[float], seed: int = 2021):
    rng = np.random.default_rng(seed)
    all_imgs = []
    all_lbls = []
    base_f = base_images.astype(np.float32) / 255.0
    for sigma in sigmas:
        noise = rng.normal(0.0, sigma, size=base_f.shape).astype(np.float32)
        noisy = np.clip(base_f + noise, 0.0, 1.0)
        all_imgs.append(np.rint(noisy * 255.0).astype(np.uint8))
        all_lbls.append(base_labels.copy())
    return np.concatenate(all_imgs, axis=0), np.concatenate(all_lbls, axis=0)


@torch.no_grad()
def infer_logits(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    logits_list = []
    labels_list = []
    for x, y in loader:
        x = x.to(device)
        out = model(x)
        logits_list.append(out.float().cpu().numpy())
        labels_list.append(y.numpy().astype(np.int64))
    return np.concatenate(logits_list, axis=0), np.concatenate(labels_list, axis=0)


def main() -> None:
    cfg = load_config()
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    print(f"=== Caching Tomani (CVPR 2021) Perturbed cal_5k Logits | device={device} | sigmas={SIGMAS} ===")

    splits = create_or_load_splits(cfg, force=False)
    cal_idx = np.array(sorted(splits["cal_idx"]), dtype=np.int64)
    data_root = ROOT / cfg["paths"]["data_raw"]
    base_train = datasets.CIFAR10(root=str(data_root), train=True, download=False)
    cal_images = base_train.data[cal_idx]
    cal_labels = np.array(base_train.targets, dtype=np.int64)[cal_idx]

    pert_imgs, pert_lbls = build_perturbed_cal_arrays(cal_images, cal_labels, SIGMAS, seed=2021)

    ckpt_root = ROOT / cfg["paths"]["checkpoints_dir"]
    cache_root = ROOT / cfg["paths"]["cache_dir"]

    for model_key in MODELS:
        m_cfg = cfg["models"][model_key]
        input_size = int(m_cfg["input_size"])
        norm_type = m_cfg["normalization"]
        mean = cfg["data"]["imagenet_mean"] if norm_type == "imagenet" else cfg["data"]["cifar10_mean"]
        std = cfg["data"]["imagenet_std"] if norm_type == "imagenet" else cfg["data"]["cifar10_std"]
        bs = 128 if input_size > 32 else 256

        ds = PerturbedCalDataset(pert_imgs, pert_lbls, input_size=input_size, mean=mean, std=std)
        loader = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=0)

        for seed in SEEDS:
            run_id = f"{model_key}_seed{seed}"
            out_npz = cache_root / run_id / "tomani_val_perturbed.npz"
            if out_npz.exists():
                print(f"  [SKIP] {run_id} already cached -> {out_npz.name}")
                continue
            t0 = time.time()
            ckpt = torch.load(ckpt_root / run_id / "final.pt", map_location="cpu", weights_only=False)
            model = build_model(model_key, num_classes=10, pretrained=False)
            model.load_state_dict(ckpt["model_state_dict"])
            model.to(device)
            logits, labels = infer_logits(model, loader, device)
            acc = float(np.mean(np.argmax(logits, axis=1) == labels))
            np.savez(out_npz, logits=logits.astype(np.float32), labels=labels, sigmas=np.array(SIGMAS, dtype=np.float32))
            print(f"  [OK] {run_id:16s} | shape={logits.shape} | pert_val_acc={acc:.4f} | {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
