"""Figure: example test crops with each trained model's outlines.

Rows are test crops. Columns are H&E, transcripts, ground truth, then the
H&E-only, transcripts-only and H&E + transcripts models of section 6c, each
drawn over the H&E: blue = predicted neuron matched to a true one (IoU >= 0.5),
orange = false positive, black = true neuron the model missed.

One figure per signal level. Level 100 uses the full-signal run
(SynthesizedMultimodal/Train/models/<trial>.json); other levels use the
matched per-level runs (SynthesizedMultimodal_L<level>/...). Transcripts come
from SignalReduction/<level>, which make_signal_levels.py writes (100 is an
exact copy of the original).

Usage:
    python notebooks/plot_qualitative_panel.py --data-root /path/Multipose_Data
    python notebooks/plot_qualitative_panel.py --data-root ... --levels 100 10 --ids DRG_1_0_1000 DRG_2_500_0

Without --ids it shows the crops with the most annotated neurons and prints
every crop's per-model F1, so you can pick others. The same crops are used at
every level.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment

ARMS = {"he": "H&E only", "transcripts": "Transcripts only", "combo": "H&E + transcripts"}
MATCHED, FALSE_POS, MISSED = "#257de0", "#f47230", "#000000"
TEXT, MUTED = "#1f1f1f", "#5f5f5f"
IOU = 0.5


# ---------------------------------------------------------------- matching

def match(gt, pred, iou_min=IOU):
    """(matched pred labels, false-positive pred labels, missed gt labels)."""
    g_ids = np.unique(gt[gt > 0])
    p_ids = np.unique(pred[pred > 0])
    if len(g_ids) == 0 or len(p_ids) == 0:
        return set(), set(p_ids.tolist()), set(g_ids.tolist())
    g_idx = np.searchsorted(g_ids, gt)
    p_idx = np.searchsorted(p_ids, pred)
    both = (gt > 0) & (pred > 0)
    inter = np.zeros((len(g_ids), len(p_ids)))
    np.add.at(inter, (g_idx[both], p_idx[both]), 1)
    g_area = np.bincount(g_idx[gt > 0], minlength=len(g_ids))
    p_area = np.bincount(p_idx[pred > 0], minlength=len(p_ids))
    iou = inter / (g_area[:, None] + p_area[None, :] - inter)
    rows, cols = linear_sum_assignment(-iou)
    ok = iou[rows, cols] >= iou_min
    tp_p = set(p_ids[cols[ok]].tolist())
    tp_g = set(g_ids[rows[ok]].tolist())
    return tp_p, set(p_ids.tolist()) - tp_p, set(g_ids.tolist()) - tp_g


def f1(n_tp, n_fp, n_fn):
    d = 2 * n_tp + n_fp + n_fn
    return 2 * n_tp / d if d else float("nan")


# ---------------------------------------------------------------- drawing

def outline(labels, keep, width=3):
    """Boolean outline pixels of the labels in `keep`."""
    if not keep:
        return np.zeros(labels.shape, bool)
    sel = np.isin(labels, list(keep))
    edge = sel & ~ndimage.binary_erosion(sel, iterations=1)
    # also split touching neurons: a pixel whose neighbour has another label
    lab = np.where(sel, labels, 0)
    for ax in (0, 1):
        diff = np.diff(lab, axis=ax) != 0
        pad = [(0, 0), (0, 0)]
        pad[ax] = (0, 1)
        edge |= np.pad(diff, pad) & sel
    return ndimage.binary_dilation(edge, iterations=width - 1) if width > 1 else edge


def display_rgb(img):
    """Channels-last image -> RGB float in [0, 1], stretched per crop."""
    img = np.asarray(img, float)
    if img.ndim == 2:
        img = img[..., None]
    img = img[..., :3]
    if img.shape[-1] < 3:
        img = np.concatenate([img] * 3, -1)[..., :3]
    lo, hi = np.percentile(img, 0.5), np.percentile(img, 99.5)
    if hi <= lo:
        hi = lo + 1
    return np.clip((img - lo) / (hi - lo), 0, 1)


def transcripts_rgb(img):
    """Sparse dots on black; scaled by the crop's max so faint dots show."""
    img = np.asarray(img, float)[..., :3]
    m = img.max()
    out = img / m if m > 0 else img
    # thicken single-pixel dots so they survive downsampling in the figure
    return np.clip(ndimage.grey_dilation(out, size=(3, 3, 1)), 0, 1)


def paint(rgb, mask, color):
    c = np.array([int(color[i:i + 2], 16) / 255 for i in (1, 3, 5)])
    rgb[mask] = c
    return rgb


def draw(panels, ids, level, out_base, n_gt):
    """panels[sid] = {"he", "tx", "gt", "pred": {arm: masks}}; writes PNG + PDF."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    cols = ["H&E", f"Transcripts ({level:g}% of spots)", "Ground truth"] + list(ARMS.values())
    fig, axes = plt.subplots(len(ids), len(cols), figsize=(2.6 * len(cols), 2.75 * len(ids)),
                             dpi=150, squeeze=False)
    summary = {}
    for r, sid in enumerate(ids):
        p = panels[sid]
        he = display_rgb(p["he"])
        axes[r, 0].imshow(he)
        axes[r, 1].imshow(transcripts_rgb(p["tx"]))
        g = he.copy()
        axes[r, 2].imshow(paint(g, outline(p["gt"], set(np.unique(p["gt"][p["gt"] > 0]).tolist())), MISSED))
        axes[r, 2].set_title(f"{n_gt[sid]} neurons", fontsize=8, color=MUTED)
        summary[sid] = {}
        for c, arm in enumerate(ARMS, start=3):
            pred = p["pred"][arm]
            tp, fp, fn = match(p["gt"], pred)
            img = he.copy()
            img = paint(img, outline(p["gt"], fn), MISSED)
            img = paint(img, outline(pred, fp), FALSE_POS)
            img = paint(img, outline(pred, tp), MATCHED)
            axes[r, c].imshow(img)
            score = f1(len(tp), len(fp), len(fn))
            summary[sid][arm] = {"tp": len(tp), "fp": len(fp), "missed": len(fn), "f1": score}
            axes[r, c].set_title(f"F1 {score:.2f}  ({len(tp)} found, {len(fp)} false, {len(fn)} missed)",
                                 fontsize=7, color=MUTED)
        axes[r, 0].set_ylabel(sid, fontsize=8, color=TEXT)
    for c, name in enumerate(cols):
        axes[0, c].annotate(name, (0.5, 1.22), xycoords="axes fraction", ha="center",
                            fontsize=10, color=TEXT, weight="bold")
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
    fig.legend(handles=[Patch(color=MATCHED, label=f"found (IoU ≥ {IOU})"),
                        Patch(color=FALSE_POS, label="false positive"),
                        Patch(color=MISSED, label="missed neuron (ground truth outline in column 3)")],
               loc="lower left", bbox_to_anchor=(0.01, -0.02), ncol=3, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    out_base.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out_base.with_suffix(f".{ext}"), bbox_inches="tight")
    plt.close(fig)
    out_base.with_suffix(".json").write_text(json.dumps(
        {"level": level, "crops": ids, "iou": IOU, "per_crop": summary}, indent=1))
    return summary


# ---------------------------------------------------------------- data + models

def trial_json(data_root, level, trial):
    sub = "SynthesizedMultimodal" if level == 100 else f"SynthesizedMultimodal_L{level:g}"
    return Path(data_root) / sub / "Train" / "models" / trial


def load_level(args, level):
    """Images, masks and per-arm predictions for every test crop at one level."""
    import torch
    from multipose2 import core, io, models, transforms
    from multipose2.modality_norm import ModalityNormalizer
    from multipose2.signal_levels import index_images

    root = Path(args.data_root)
    meta_path = trial_json(root, level, args.trial)
    meta = json.loads(meta_path.read_text())
    norm = ModalityNormalizer.from_dict(meta["normalization"])
    layout = {s.name: list(s.channels) for s in norm.specs}
    order = sorted(layout, key=lambda n: layout[n][0])

    exts = (".tif", ".tiff", ".png", ".jpg", ".jpeg")
    dirs = {"he": root / "H&EStain" / "Test", "transcripts": root / "SignalReduction" / f"{level:g}"}
    index = {m: index_images(d, args.sample_id_regex, exts, args.mask_filter) for m, d in dirs.items()}
    label_dir = root / "GT_Masks_png" / "Test"
    ids, labels = [], {}
    for sid in sorted(index["he"]):
        if sid not in index["transcripts"]:
            continue
        try:
            labels[sid] = io._find_matching_label_file(label_dir, sid, args.mask_filter,
                                                       sample_id_regex=args.sample_id_regex)
        except FileNotFoundError:
            continue
        ids.append(sid)
    if not ids:
        raise SystemExit(f"level {level:g}: no test crop has H&E, transcripts and a mask")

    def load(p):
        return transforms.convert_image(io.imread(str(p)), channel_axis=-1, do_3D=False)

    imgs = {m: {s: load(index[m][s]) for s in ids} for m in order}
    gts = {}
    for s in ids:
        g = np.asarray(io.imread(str(labels[s])))
        gts[s] = g[0] if g.ndim == 3 else g

    use_gpu = core.use_gpu()
    preds = {}
    for arm in ARMS:
        # result keys are "<arm>/<seed>", the seed written as "0" or "s0"
        path = next((r.get("path") for k, r in meta["results"].items()
                     if k.split("/")[0] == arm
                     and k.split("/")[1].lstrip("s") == str(args.seed).lstrip("s")), None)
        if not path:
            raise SystemExit(f"{meta_path}: no checkpoint for {arm}, seed {args.seed}; "
                             f"keys: {sorted(meta['results'])}")
        mods = order if arm == "combo" else [arm]
        chans = [c for m in order if m in mods for c in layout[m]]
        model = models.CellposeModel(gpu=use_gpu, pretrained_model="cpsam",
                                     nchan=len(chans), adapter_type="linear")
        model.net.load_model(path, device=model.device)
        x = [np.ascontiguousarray(np.concatenate([imgs[m][s] for m in mods], -1).astype(np.float32))
             for s in ids]
        masks = model.eval(x, batch_size=8, channel_axis=-1, normalize=norm.subset(chans))[0]
        preds[arm] = dict(zip(ids, masks))
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f"  level {level:g}: {ARMS[arm]} predicted ({path})")
    return ids, imgs, gts, preds


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--levels", type=float, nargs="+", default=[100, 10])
    ap.add_argument("--seed", default="0", help="which trained seed to show")
    ap.add_argument("--ids", nargs="+", help="sample ids to show (default: most neurons)")
    ap.add_argument("--n-crops", type=int, default=3)
    ap.add_argument("--trial", default="trial_full2.json")
    ap.add_argument("--sample-id-regex", default=r"(DRG_\d+)_.*_(\d+_\d+)")
    ap.add_argument("--mask-filter", default="_masks.png")
    ap.add_argument("--out", help="output folder (default: <data-root>/SignalReduction_results)")
    args = ap.parse_args()
    out_dir = Path(args.out) if args.out else Path(args.data_root) / "SignalReduction_results"

    chosen = None
    for level in args.levels:
        ids, imgs, gts, preds = load_level(args, level)
        n_gt = {s: len(np.unique(gts[s][gts[s] > 0])) for s in ids}
        if chosen is None:
            if args.ids:
                missing = [s for s in args.ids if s not in ids]
                if missing:
                    raise SystemExit(f"unknown ids {missing}; available: {ids}")
                chosen = list(args.ids)
            else:
                chosen = sorted(ids, key=lambda s: (-n_gt[s], s))[:args.n_crops]
        print(f"\nlevel {level:g}, seed {args.seed}: per-crop loose F1 (found / false / missed)")
        print(f"{'crop':<20}{'neurons':>8}" + "".join(f"{ARMS[a]:>22}" for a in ARMS))
        for s in sorted(ids, key=lambda s: (-n_gt[s], s)):
            cells = []
            for a in ARMS:
                tp, fp, fn = match(gts[s], preds[a][s])
                cells.append(f"{f1(len(tp), len(fp), len(fn)):.2f} ({len(tp)}/{len(fp)}/{len(fn)})")
            mark = " *" if s in chosen else ""
            print(f"{s:<20}{n_gt[s]:>8}" + "".join(f"{c:>22}" for c in cells) + mark)
        panels = {s: {"he": imgs["he"][s], "tx": imgs["transcripts"][s], "gt": gts[s],
                      "pred": {a: preds[a][s] for a in ARMS}} for s in chosen}
        base = out_dir / f"qualitative_L{level:g}"
        draw(panels, chosen, level, base, n_gt)
        print(f"* = shown. wrote {base}.png, .pdf and .json")


if __name__ == "__main__":
    main()
