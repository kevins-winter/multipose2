"""Turn ROI-polygon CSVs into Cellpose masks, then build SynthesizedMultimodal.

Run it twice:

    # 1. look at both X/Y orientations and decide
    python notebooks/prepare_gt_masks.py --data-root /path/to/Multipose_Data --check

    # 2. convert with the orientation you chose, synthesize and verify
    python notebooks/prepare_gt_masks.py --data-root /path/to/Multipose_Data --swap-xy true

Inputs under data root (Train/Test subfolders are optional for GT_Masks):
    GT_Masks/              ROI CSVs with columns Name, X, Y (one polygon per Name)
    H&EStain/<split>/      H&E tiles
    UnremovedTranscripts/<split>/   transcript tiles

Outputs:
    GT_Masks_png/          <csv stem>_masks.png, uint16, one number per ROI
    SynthesizedMultimodal/<split>/  fused 6-channel tiles plus copied masks
    mask_orientation_check.png      (with --check)

Tiles are paired by DRG number and tile coordinates (sample_id_regex). Files
that are not CSVs, and any _masks.png already in the H&E or transcript folders,
are ignored. --swap-xy true reproduces the original conversion notebook, which
passed points to OpenCV as (Y, X).
"""

import argparse
import csv as csvlib
import re
import sys
from pathlib import Path

import cv2
import numpy as np

from multipose2 import io

SAMPLE_ID_REGEX = r"(DRG_\d+)_.*_(\d+_\d+)"
IMAGE_EXTENSIONS = (".tif", ".tiff", ".png", ".jpg", ".jpeg")
MASK_FILTER = "_masks.png"
MODALITIES = {"he": "H&EStain", "transcripts": "UnremovedTranscripts"}
SPLITS = ("Train", "Test")


def sample_id(stem):
    m = re.search(SAMPLE_ID_REGEX, stem)
    return "_".join(m.groups()) if m else None


def index_images(folder):
    """{sample id: path} for every image under folder, masks excluded."""
    out = {}
    for p in sorted(Path(folder).rglob("*")):
        if (p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
                and "_masks" not in p.name):
            s = sample_id(p.stem)
            if s:
                out.setdefault(s, p)
    return out


def _read_rows(csv):
    with open(csv, newline="", encoding="utf-8-sig") as f:
        reader = csvlib.DictReader(f)
        cols = [c.strip() for c in (reader.fieldnames or [])]
        rows = [{k.strip(): v for k, v in r.items() if k is not None} for r in reader]
    return cols, rows


def _name_key(name):
    # pandas groupby order, which the old notebook used: numeric names sort
    # as numbers, anything else as text
    try:
        return (0, float(name), "")
    except ValueError:
        return (1, 0., name)


def read_polygons(csv, swap_xy):
    cols, rows = _read_rows(csv)
    missing = [c for c in ("Name", "X", "Y") if c not in cols]
    if missing:
        raise SystemExit(f"{csv}: no column(s) {missing}; columns are "
                         f"{cols}. Is this an ROI table?")
    groups = {}
    for r in rows:
        groups.setdefault(r["Name"], []).append((float(r["X"]), float(r["Y"])))
    polys = []
    for name in sorted(groups, key=_name_key):
        x, y = np.array(groups[name]).T
        pts = np.stack([y, x] if swap_xy else [x, y], 1)
        polys.append(np.round(pts).astype(np.int32))
    return polys


def n_rois(csv):
    return len({r.get("Name") for r in _read_rows(csv)[1]})


def rasterize(polys, h, w):
    mask = np.zeros((h, w), np.uint16)
    for k, pts in enumerate(polys, start=1):
        one = np.zeros((h, w), np.uint8)
        cv2.fillPoly(one, [pts.reshape(-1, 1, 2)], 1)
        mask[one > 0] = k                     # later ROI wins on overlap, as before
    return mask


def find_csvs(gt_dir):
    csvs = sorted(Path(gt_dir).rglob("*.csv"))
    if not csvs:
        raise SystemExit(f"no .csv files under {gt_dir}")
    return csvs


def check_orientation(root, n_tiles):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    he = index_images(root / MODALITIES["he"])
    tx = index_images(root / MODALITIES["transcripts"])
    tiles = []
    for csv in find_csvs(root / "GT_Masks"):
        s = sample_id(csv.stem)
        if s in he and s in tx and n_rois(csv) > 0:
            tiles.append((s, csv))
        if len(tiles) == n_tiles:
            break
    if not tiles:
        raise SystemExit("no tile has a CSV, an H&E image and a transcript image")

    def to_rgb(img):
        img = np.asarray(img, float)
        img = np.repeat(img[..., None], 3, -1) if img.ndim == 2 else img[..., :3]
        lo, hi = np.percentile(img, [0.5, 99.5])
        return np.clip((img - lo) / max(hi - lo, 1e-6), 0, 1)

    fig, axes = plt.subplots(len(tiles), 4, figsize=(16, 4 * len(tiles)), squeeze=False)
    ratios = {True: [], False: []}
    for r, (s, csv) in enumerate(tiles):
        h_img, t_img = io.imread(str(he[s])), io.imread(str(tx[s]))
        h, w = h_img.shape[:2]
        t_gray = np.asarray(t_img, float).reshape(h, w, -1).mean(-1)
        for c0, swap in ((0, True), (2, False)):
            m = rasterize(read_polygons(csv, swap), h, w)
            # share of all transcript signal that falls inside the outlines
            total = t_gray.sum()
            ratio = t_gray[m > 0].sum() / total if total > 0 else float("nan")
            ratios[swap].append(ratio)
            for c, img, name in ((c0, h_img, "H&E"), (c0 + 1, t_img, "transcripts")):
                ax = axes[r, c]
                ax.imshow(to_rgb(img), interpolation="nearest")
                if m.max() > 0:
                    ax.contour(m > 0, levels=[0.5], colors="#00e05a", linewidths=1.2)
                ax.set_xticks([])
                ax.set_yticks([])
                tag = "--swap-xy true (old notebook)" if swap else "--swap-xy false"
                extra = f"  {ratio:.0%} of signal inside" if name == "transcripts" else ""
                ax.set_title(f"{s}  {name}\n{tag}{extra}", fontsize=9, loc="left")
    fig.suptitle("Green = ground-truth outlines. The correct pair puts them on "
                 "neurons in both images.", fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    out = root / "mask_orientation_check.png"
    fig.savefig(out, dpi=110, bbox_inches="tight")
    print(f"saved {out}")
    for swap in (True, False):
        vals = "  ".join(f"{v:.0%}" for v in ratios[swap])
        print(f"--swap-xy {str(swap).lower():<5}  share of transcript signal inside "
              f"outlines: {vals}   median {np.nanmedian(ratios[swap]):.0%}")
    print("Higher is more likely correct; confirm by eye in the image.")


def convert(root, swap_xy):
    src, dst = root / "GT_Masks", root / "GT_Masks_png"
    he = index_images(root / MODALITIES["he"])
    done, no_he, rois_by_id = 0, [], {}
    for csv in find_csvs(src):
        s = sample_id(csv.stem)
        if s not in he:
            no_he.append(csv.name)
            continue
        h, w = io.imread(str(he[s])).shape[:2]
        polys = read_polygons(csv, swap_xy)
        mask = rasterize(polys, h, w)
        out = dst / csv.parent.relative_to(src) / f"{csv.stem}{MASK_FILTER}"
        out.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(out), mask):
            raise SystemExit(f"could not write {out}")
        rois_by_id[s] = len(polys)
        done += 1
    print(f"converted {done} CSVs into {dst} (swap_xy={swap_xy})")
    if no_he:
        print(f"  skipped {len(no_he)} CSVs with no matching H&E tile, "
              f"e.g. {no_he[:3]}")
    return dst, rois_by_id


def synthesize(root, label_root, overwrite):
    outs = {}
    for split in SPLITS:
        dirs = {name: root / folder / split for name, folder in MODALITIES.items()}
        if not all(d.is_dir() for d in dirs.values()):
            print(f"{split}: skipped, missing {[str(d) for d in dirs.values() if not d.is_dir()]}")
            continue
        label_dir = label_root / split if (label_root / split).is_dir() else label_root
        out = io.synthesize_multimodal_training_dir(
            modality_dirs=dirs,
            output_dir=root / "SynthesizedMultimodal" / split,
            label_dir=label_dir,
            mask_filter=MASK_FILTER,
            modality_channel_axes={name: -1 for name in MODALITIES},
            image_extensions=IMAGE_EXTENSIONS,
            sample_id_regex=SAMPLE_ID_REGEX,
            overwrite=overwrite,
        )
        n = len([p for p in out.glob("*.tif") if "_masks" not in p.name])
        print(f"{split}: {n} fused tiles in {out} (masks from {label_dir})")
        outs[split] = out
    return outs


def verify(outs, rois_by_id):
    """Every synthesized mask has as many cells as its CSV had ROIs."""
    bad, n = [], 0
    for split, out in outs.items():
        for p in sorted(out.glob(f"*{MASK_FILTER}")):
            s = p.name[:-len(MASK_FILTER)]     # synthesis names files by sample id
            if s not in rois_by_id:
                continue
            n += 1
            cells = len(np.unique(io.imread(str(p)))) - 1
            if cells != rois_by_id[s]:
                bad.append(f"{split}/{p.name}: {cells} cells, CSV had {rois_by_id[s]} ROIs")
    print(f"verified {n} synthesized masks against their CSVs")
    if bad:
        print(f"  {len(bad)} differ (an ROI fully covered by another, or outside "
              "the tile, loses its number):")
        for b in bad[:10]:
            print("   ", b)
    if n == 0:
        raise SystemExit("no synthesized mask matched a converted CSV; the masks "
                         "in SynthesizedMultimodal did not come from GT_Masks_png")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", required=True, type=Path)
    ap.add_argument("--check", action="store_true",
                    help="only draw both orientations and exit")
    ap.add_argument("--n-tiles", type=int, default=4)
    ap.add_argument("--swap-xy", choices=("true", "false"),
                    help="required to convert; true = the old notebook's (Y, X)")
    ap.add_argument("--keep-existing", action="store_true",
                    help="do not rebuild tiles already in SynthesizedMultimodal")
    args = ap.parse_args(argv)

    root = args.data_root
    if not root.is_dir():
        raise SystemExit(f"data root does not exist: {root}")
    if args.check:
        check_orientation(root, args.n_tiles)
        return
    if args.swap_xy is None:
        raise SystemExit("pass --swap-xy true or --swap-xy false (run --check first)")
    label_root, rois_by_id = convert(root, args.swap_xy == "true")
    outs = synthesize(root, label_root, overwrite=not args.keep_existing)
    verify(outs, rois_by_id)
    print("\nNotebook config: set train_label_dir / test_label_dir (and the "
          f"signal-reduction label_dir) to {label_root}"
          + (" / <split>" if (label_root / "Train").is_dir() else ""))


if __name__ == "__main__":
    sys.exit(main())
