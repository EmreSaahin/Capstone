"""Single-pass forward inference to cache logits and penultimate features to disk.

Caches:
- cal_5k.npz (with cal_t_mask and cal_beta_mask for 2.5k / 2.5k dual-reg split)
- clean_test.npz (10,000 clean CIFAR-10 test images)
- cifar10c/<corruption>_s<severity>.npz (10,000 images per subset)
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.cifar_splits import CIFAR10CDataset, build_transforms, create_or_load_splits, get_cifar10_datasets
from src.models.backbones import build_model
from src.utils.repro import get_all_corruptions, get_device, load_config


@torch.no_grad()
def extract_logits_and_features(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    amp_dtype: torch.dtype | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    all_logits = []
    all_feats = []
    all_labels = []

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        if amp_dtype is not None:
            with torch.autocast(device_type=device.type, dtype=amp_dtype):
                logits, feats = model.forward_with_features(x)
        else:
            logits, feats = model.forward_with_features(x)

        all_logits.append(logits.float().cpu().numpy())
        all_feats.append(feats.float().cpu().numpy().astype(np.float16))
        all_labels.append(y.numpy().astype(np.int64))

    return (
        np.concatenate(all_logits, axis=0),
        np.concatenate(all_feats, axis=0),
        np.concatenate(all_labels, axis=0),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Cache logits & penultimate features for CIFAR-10 and CIFAR-10-C.")
    parser.add_argument("--model", type=str, required=True, choices=["resnet50", "wrn28_10", "vit_small"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ckpt", type=str, default="last.pt", help="Checkpoint filename inside checkpoints/<model>_seed<seed>/")
    parser.add_argument("--mode", type=str, default="all", choices=["pilot", "all"], help="'pilot' (5 corruptions) or 'all' (15 corruptions)")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", type=str, default=None, choices=["mps", "cuda", "cpu"])
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    cfg = load_config()
    mcfg = cfg["models"][args.model]
    device = get_device(args.device)
    amp_dtype = torch.float16 if (args.amp and device.type in ("cuda", "mps")) else None

    ckpt_path = ROOT / cfg["paths"]["checkpoints_dir"] / f"{args.model}_seed{args.seed}" / args.ckpt
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    cache_dir = ROOT / cfg["paths"]["cache_dir"] / f"{args.model}_seed{args.seed}"
    c10c_cache_dir = cache_dir / "cifar10c"
    c10c_cache_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== Caching {args.model} (seed={args.seed}) from {ckpt_path.name} | device={device} | mode={args.mode} ===")

    model = build_model(args.model, num_classes=int(cfg["data"]["num_classes"]), pretrained=False).to(device)
    state = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(state["model_state_dict"])
    model.eval()

    input_size = int(mcfg["input_size"])
    norm_type = str(mcfg["normalization"])
    eval_bs = min(args.batch_size, 128) if input_size >= 224 else args.batch_size
    pin = device.type == "cuda"

    splits = create_or_load_splits(cfg, force=False)
    _, cal_ds, test_ds = get_cifar10_datasets(cfg, input_size=input_size, normalization=norm_type)

    t0 = time.time()

    cal_out = cache_dir / "cal_5k.npz"
    if args.overwrite or not cal_out.exists():
        print("[1/3] Caching clean 5,000 hold-out calibration set...")
        cal_loader = DataLoader(cal_ds, batch_size=eval_bs, shuffle=False, num_workers=args.num_workers, pin_memory=pin)
        logits, feats, labels = extract_logits_and_features(model, cal_loader, device, amp_dtype)
        cal_t_set = set(splits["cal_t_idx"])
        cal_t_mask = np.array([idx in cal_t_set for idx in splits["cal_idx"]], dtype=bool)
        cal_beta_mask = ~cal_t_mask
        assert int(np.sum(cal_t_mask)) == 2500 and int(np.sum(cal_beta_mask)) == 2500
        np.savez(cal_out, logits=logits, features=feats, labels=labels, cal_t_mask=cal_t_mask, cal_beta_mask=cal_beta_mask)
        acc = float(np.mean(np.argmax(logits, axis=1) == labels))
        print(f"      Saved {cal_out.name} | cal_acc={acc:.4f} | logits={logits.shape} feats={feats.shape}")
    else:
        print(f"[1/3] Already cached: {cal_out.name}")

    test_out = cache_dir / "clean_test.npz"
    if args.overwrite or not test_out.exists():
        print("[2/3] Caching clean 10,000 test set...")
        test_loader = DataLoader(test_ds, batch_size=eval_bs, shuffle=False, num_workers=args.num_workers, pin_memory=pin)
        logits, feats, labels = extract_logits_and_features(model, test_loader, device, amp_dtype)
        np.savez(test_out, logits=logits, features=feats, labels=labels)
        acc = float(np.mean(np.argmax(logits, axis=1) == labels))
        print(f"      Saved {test_out.name} | clean_test_acc={acc:.4f}")
    else:
        print(f"[2/3] Already cached: {test_out.name}")

    corruptions = cfg["corruptions"]["pilot_subset"] if args.mode == "pilot" else get_all_corruptions(cfg)
    severities = cfg["corruptions"]["severities"]
    cifar10c_dir = ROOT / cfg["paths"]["data_raw"] / "CIFAR-10-C"
    tf_eval = build_transforms(input_size=input_size, normalization=norm_type, is_train=False, cfg=cfg)

    pairs = [(c, s) for c in corruptions for s in severities]
    print(f"[3/3] Caching {len(pairs)} CIFAR-10-C subsets ({len(corruptions)} corruptions × {len(severities)} severities)...")

    for c, s in tqdm(pairs, desc="CIFAR-10-C caching"):
        out_path = c10c_cache_dir / f"{c}_s{s}.npz"
        if not args.overwrite and out_path.exists():
            continue
        ds = CIFAR10CDataset(cifar10c_dir, corruption=c, severity=s, transform=tf_eval)
        loader = DataLoader(ds, batch_size=eval_bs, shuffle=False, num_workers=args.num_workers, pin_memory=pin)
        logits, feats, labels = extract_logits_and_features(model, loader, device, amp_dtype)
        np.savez(out_path, logits=logits, features=feats, labels=labels)

    elapsed = (time.time() - t0) / 60.0
    print(f"\n[DONE] Logit & feature caching complete in {elapsed:.2f} min -> {cache_dir}")


if __name__ == "__main__":
    main()
