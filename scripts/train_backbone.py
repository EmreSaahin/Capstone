"""Train CIFAR-10 backbones strictly on the 45,000-image training split.

Strictly follows Table 2 of the approved proposal:
- resnet50:  32x32, scratch, SGD (mom=0.9, wd=5e-4, Cosine LR=0.1), 200 epochs, batch 128
- wrn28_10:  32x32, scratch, SGD (mom=0.9, wd=5e-4, Cosine LR=0.1), 200 epochs, batch 128
- vit_small: 224x224, ImageNet-1k pretrained, AdamW (wd=0.05, Cosine LR=1e-4), 30 epochs, batch 64
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.cifar_splits import get_cifar10_datasets
from src.models.backbones import build_model
from src.utils.repro import get_device, load_config, set_seed


@torch.no_grad()
def evaluate_accuracy_loss(model: nn.Module, loader: DataLoader, device: torch.device, amp_dtype: torch.dtype | None) -> tuple[float, float]:
    model.eval()
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    correct = 0
    total = 0

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        if amp_dtype is not None:
            with torch.autocast(device_type=device.type, dtype=amp_dtype):
                logits = model(x)
                loss = criterion(logits, y)
        else:
            logits = model(x)
            loss = criterion(logits, y)
        total_loss += float(loss.item()) * x.size(0)
        preds = logits.argmax(dim=1)
        correct += int((preds == y).sum().item())
        total += x.size(0)

    return correct / max(total, 1), total_loss / max(total, 1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a CIFAR-10 backbone on the 45k train split.")
    parser.add_argument("--model", type=str, required=True, choices=["resnet50", "wrn28_10", "vit_small"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=None, help="Override config epochs.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override config batch size.")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", type=str, default=None, choices=["mps", "cuda", "cpu"])
    parser.add_argument("--amp", action="store_true", help="Enable mixed precision (fp16/bf16 on MPS/CUDA).")
    parser.add_argument("--resume", action="store_true", help="Resume from last checkpoint if present.")
    args = parser.parse_args()

    cfg = load_config()
    mcfg = cfg["models"][args.model]
    set_seed(args.seed)
    device = get_device(args.device)

    epochs = args.epochs if args.epochs is not None else int(mcfg["epochs"])
    batch_size = args.batch_size if args.batch_size is not None else int(mcfg["batch_size"])
    input_size = int(mcfg["input_size"])
    norm_type = str(mcfg["normalization"])

    amp_dtype = None
    if args.amp and device.type == "cuda":
        amp_dtype = torch.float16
    elif args.amp and device.type == "mps":
        amp_dtype = torch.bfloat16

    print(f"=== Training {args.model} | seed={args.seed} | device={device} | epochs={epochs} | bs={batch_size} | amp={amp_dtype} ===")

    train_ds, cal_ds, test_ds = get_cifar10_datasets(cfg, input_size=input_size, normalization=norm_type)
    print(f"Datasets ready: train={len(train_ds)} (45k), hold-out cal={len(cal_ds)} (5k - UNTOUCHED during training), test={len(test_ds)}")

    pin = device.type == "cuda"
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=pin, persistent_workers=args.num_workers > 0)
    test_loader = DataLoader(test_ds, batch_size=batch_size * 2, shuffle=False, num_workers=args.num_workers, pin_memory=pin, persistent_workers=args.num_workers > 0)

    model = build_model(args.model, num_classes=int(cfg["data"]["num_classes"]), pretrained=bool(mcfg["pretrained"])).to(device)
    criterion = nn.CrossEntropyLoss()

    if mcfg["optimizer"] == "sgd":
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=float(mcfg["lr"]),
            momentum=float(mcfg["momentum"]),
            weight_decay=float(mcfg["weight_decay"]),
        )
    elif mcfg["optimizer"] == "adamw":
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=float(mcfg["lr"]),
            weight_decay=float(mcfg["weight_decay"]),
        )
    else:
        raise ValueError(f"Unsupported optimizer: {mcfg['optimizer']}")

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.cuda.amp.GradScaler() if (args.amp and device.type == "cuda") else None

    ckpt_dir = ROOT / cfg["paths"]["checkpoints_dir"] / f"{args.model}_seed{args.seed}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    last_ckpt_path = ckpt_dir / "last.pt"
    final_ckpt_path = ckpt_dir / "final.pt"
    log_csv_path = ckpt_dir / "train_log.csv"

    start_epoch = 1
    best_test_acc = 0.0
    last_test_acc = 0.0
    if args.resume and last_ckpt_path.exists():
        state = torch.load(last_ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(state["model_state_dict"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        scheduler.load_state_dict(state["scheduler_state_dict"])
        start_epoch = int(state["epoch"]) + 1
        best_test_acc = float(state.get("best_test_acc", 0.0))
        print(f"[RESUME] Resuming from epoch {start_epoch} (logged best_test_acc={best_test_acc:.4f})")

    if start_epoch == 1:
        with open(log_csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["epoch", "lr", "train_loss", "train_acc", "test_loss", "test_acc", "epoch_sec"])

    t_start_all = time.time()
    for epoch in range(start_epoch, epochs + 1):
        t0 = time.time()
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch:03d}/{epochs}", leave=False)
        for x, y in pbar:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            if amp_dtype is not None:
                with torch.autocast(device_type=device.type, dtype=amp_dtype):
                    logits = model(x)
                    loss = criterion(logits, y)
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()
            else:
                logits = model(x)
                loss = criterion(logits, y)
                loss.backward()
                optimizer.step()

            running_loss += float(loss.item()) * x.size(0)
            correct += int((logits.argmax(dim=1) == y).sum().item())
            total += x.size(0)

        current_lr = optimizer.param_groups[0]["lr"]
        scheduler.step()

        train_loss = running_loss / max(total, 1)
        train_acc = correct / max(total, 1)

        should_eval = (epochs <= 40) or (epoch % 5 == 0) or (epoch > epochs - 10) or (epoch == 1)
        if should_eval:
            test_acc, test_loss = evaluate_accuracy_loss(model, test_loader, device, amp_dtype)
        else:
            test_acc, test_loss = float("nan"), float("nan")

        dt = time.time() - t0
        epochs_done = epoch - start_epoch + 1
        avg_epoch_sec = (time.time() - t_start_all) / max(epochs_done, 1)
        eta_min = (epochs - epoch) * avg_epoch_sec / 60.0
        if should_eval:
            print(
                f"Epoch {epoch:03d}/{epochs} | lr={current_lr:.5f} | "
                f"train_loss={train_loss:.4f} acc={train_acc:.4f} | "
                f"test_loss={test_loss:.4f} acc={test_acc:.4f} | {dt:.1f}s | ETA: {eta_min:.1f}m",
                flush=True,
            )
        else:
            print(
                f"Epoch {epoch:03d}/{epochs} | lr={current_lr:.5f} | "
                f"train_loss={train_loss:.4f} acc={train_acc:.4f} | {dt:.1f}s | ETA: {eta_min:.1f}m",
                flush=True,
            )

        with open(log_csv_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([epoch, f"{current_lr:.6f}", f"{train_loss:.5f}", f"{train_acc:.5f}", f"{test_loss:.5f}", f"{test_acc:.5f}", f"{dt:.2f}"])

        if should_eval:
            last_test_acc = test_acc
            if test_acc >= best_test_acc:
                best_test_acc = test_acc

        ckpt_payload = {
            "model_name": args.model,
            "seed": args.seed,
            "epoch": epoch,
            "last_test_acc": last_test_acc,
            "best_test_acc": best_test_acc,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "config": mcfg,
        }
        torch.save(ckpt_payload, last_ckpt_path)

    torch.save(ckpt_payload, final_ckpt_path)

    total_min = (time.time() - t_start_all) / 60.0
    summary = {
        "model": args.model,
        "seed": args.seed,
        "epochs": epochs,
        "final_clean_test_acc": last_test_acc,
        "peak_logged_test_acc": best_test_acc,
        "total_minutes": round(total_min, 2),
        "device": str(device),
    }
    with open(ckpt_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\n[DONE] Finished {args.model} seed={args.seed} in {total_min:.2f} min | Final clean test acc = {last_test_acc:.4f}")


if __name__ == "__main__":
    main()
