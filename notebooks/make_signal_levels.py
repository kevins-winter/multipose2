"""Make reduced-transcript test sets for signal_reduction_comparison.ipynb.

Each transcript image is rendered spots on a black background. A spot (a
connected group of non-zero pixels, any channel) is one detected transcript, so
keeping a random fraction of spots simulates capturing fewer transcripts. Every
spot draws one random number, shared across levels, and is kept at level p when
that number is below p/100: the 25% set is a subset of the 50% set, and level
100 is an exact copy of the original.

Usage (on the machine with the data):
    python notebooks/make_signal_levels.py \
        --source /path/Multipose_Data/UnremovedTranscripts/Test \
        --out    /path/Multipose_Data/SignalReduction

Writes <out>/<level>/<original stem>.tif for every image in --source (masks,
_seg files and non-images are skipped), a per-level table of what was kept, and
<out>/signal_levels_check.png showing one tile at every level.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import tifffile
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from multipose2 import io  # noqa: E402

IMAGE_EXTENSIONS = (".tif", ".tiff", ".png", ".jpg", ".jpeg")


def spots(img):
    # label connected non-zero regions; img is HxW or HxWxC
    on = np.any(img != 0, axis=-1) if img.ndim == 3 else img != 0
    labels, n = ndimage.label(on, structure=np.ones((3, 3), bool))
    return labels, n


def thin(img, labels, draws, level):
    # keep spot k (1-based) when draws[k-1] < level/100
    if level >= 100:
        return img.copy()
    keep = np.concatenate([[False], draws < level / 100.0])
    mask = keep[labels]
    out = img.copy()
    out[~mask] = 0
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--source", type=Path, required=True,
                    help="full-signal transcript test images")
    ap.add_argument("--out", type=Path, required=True,
                    help="output root; one subfolder per level")
    ap.add_argument("--levels", type=float, nargs="+",
                    default=[100, 50, 25, 10, 5, 2],
                    help="percent of spots kept (default: 100 50 25 10 5 2)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mask-filter", default="_masks.png")
    args = ap.parse_args(argv)

    files = sorted(p for p in args.source.iterdir()
                   if p.is_file() and io._is_training_image_file(p, args.mask_filter, IMAGE_EXTENSIONS))
    if not files:
        raise SystemExit(f"no images in {args.source}")
    levels = sorted(set(args.levels), reverse=True)
    if 100 not in levels:
        levels = [100.0] + levels
    for lv in levels:
        (args.out / f"{lv:g}").mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(args.seed)
    n_spots, big, kept_px = [], [], {lv: [] for lv in levels}
    for f in files:
        img = np.asarray(io.imread(str(f)))
        labels, n = spots(img)
        draws = rng.random(n)
        n_spots.append(n)
        area = np.bincount(labels.ravel())[1:] if n else np.zeros(0)
        on_px = max(int(area.sum()), 1)
        big.append(area.max() / on_px if n else 0.0)
        for lv in levels:
            out = thin(img, labels, draws, lv)
            tifffile.imwrite(args.out / f"{lv:g}" / f"{f.stem}.tif", out, compression="zlib")
            kept_px[lv].append(np.count_nonzero(np.any(out != 0, axis=-1) if out.ndim == 3 else out) / on_px)

    print(f"{len(files)} tiles from {args.source}")
    print(f"spots per tile: median {np.median(n_spots):.0f}, min {min(n_spots)}, max {max(n_spots)}")
    empty = [f.name for f, n in zip(files, n_spots) if n == 0]
    if empty:
        print(f"  no transcript signal at all (same at every level): {empty}")
    print(f"largest spot, share of a tile's signal pixels: median {np.median(big):.1%}, max {max(big):.1%}")
    if max(big) > 0.2:
        print("  WARNING: some tiles have one spot holding >20% of the signal (spots merge);"
              " thinning is coarse on those tiles.")
    print(f"\n{'level':>7}  {'signal px kept (median)':>24}")
    for lv in levels:
        print(f"{lv:>7g}  {np.median(kept_px[lv]):>24.1%}")
    print(f"\nwrote {args.out}/<level>/ for levels {[f'{lv:g}' for lv in levels]}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        # a typical tile: spot count closest to the median of tiles with signal
        has = [i for i, n in enumerate(n_spots) if n > 0] or [0]
        med = np.median([n_spots[i] for i in has])
        f = files[min(has, key=lambda i: abs(n_spots[i] - med))]
        ims = {lv: tifffile.imread(args.out / f"{lv:g}" / f"{f.stem}.tif") for lv in levels}
        fig, axes = plt.subplots(1, len(levels), figsize=(2.6 * len(levels), 2.9))
        for ax, lv in zip(np.atleast_1d(axes), levels):
            im = ims[lv].astype(np.float32)
            hi = np.percentile(ims[100][ims[100] > 0], 99) if np.any(ims[100] > 0) else 1.0
            ax.imshow(np.clip(im / max(hi, 1e-6), 0, 1).squeeze())
            ax.set_title(f"{lv:g}% of spots", fontsize=10)
            ax.axis("off")
        fig.suptitle(f"{f.name} (typical tile, {n_spots[files.index(f)]} spots)", fontsize=9)
        fig.tight_layout()
        fig.savefig(args.out / "signal_levels_check.png", dpi=150)
        print(f"wrote {args.out / 'signal_levels_check.png'}")
    except ImportError:
        pass


if __name__ == "__main__":
    main()
