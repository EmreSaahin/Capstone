"""Generate a publication-grade visual showcase of CIFAR-10-C corruptions across severities 1-5."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from torchvision import datasets

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.repro import load_config


CLASS_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]


def main() -> None:
    cfg = load_config()
    raw_dir = ROOT / cfg["paths"]["data_raw"]
    c10c_dir = raw_dir / "CIFAR-10-C"
    figs_dir = ROOT / cfg["paths"]["results_dir"] / "figures"
    figs_dir.mkdir(parents=True, exist_ok=True)

    test_ds = datasets.CIFAR10(root=str(raw_dir), train=False, download=False)
    sample_idx = 6
    clean_img = np.array(test_ds.data[sample_idx])
    clean_lbl = CLASS_NAMES[int(test_ds.targets[sample_idx])]

    pilot_corrs = [
        ("gaussian_noise", "Noise: Gaussian"),
        ("motion_blur", "Blur: Motion"),
        ("fog", "Weather: Fog"),
        ("contrast", "Digital: Contrast"),
        ("jpeg_compression", "Digital: JPEG"),
    ]

    fig, axes = plt.subplots(len(pilot_corrs), 6, figsize=(11.5, 9.2))
    col_titles = ["Clean (S0)", "Severity 1", "Severity 2", "Severity 3", "Severity 4", "Severity 5"]

    for r, (corr_key, corr_label) in enumerate(pilot_corrs):
        arr = np.load(c10c_dir / f"{corr_key}.npy", mmap_mode="r")
        for c in range(6):
            ax = axes[r, c]
            if c == 0:
                ax.imshow(clean_img)
            else:
                img = arr[(c - 1) * 10000 + sample_idx]
                ax.imshow(img)
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(col_titles[c], fontsize=10.5, fontweight="bold", pad=6)
            if c == 0:
                ax.set_ylabel(corr_label, fontsize=9.5, fontweight="bold", rotation=0, labelpad=62, va="center")

    fig.suptitle(
        f"CIFAR-10-C Progressive Distribution Shift Showcase (Test Sample #{sample_idx}: '{clean_lbl}')",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0.08, 0.0, 1.0, 0.95])
    out_path = figs_dir / "cifar10c_visual_grid.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"[DONE] Saved {out_path}")


if __name__ == "__main__":
    main()
