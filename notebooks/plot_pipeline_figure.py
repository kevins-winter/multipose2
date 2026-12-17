"""Figure 1 in picture form: one real test crop going through the dual model.

    H&E crop + transcript crop -> six-channel stack -> the trained linear 1x1
    adapter (its 3 x 6 weights drawn as a grid) -> the three channels the
    backbone receives -> Cellpose-SAM -> predicted neuron outlines.

Everything shown is computed: the adapter weights and the backbone input come
from the trained dual model (section 6c, full signal, one seed), and the
outlines are that model's prediction on the crop.

Usage (needs the data and the trained checkpoint, so run where they live):
    python notebooks/plot_pipeline_figure.py --data-root /path/Multipose_Data
    python notebooks/plot_pipeline_figure.py --data-root ... --id DRG_1_500_2000

Without --id it picks the crop the dual model segments best among crops with at
least --min-neurons annotated neurons, and prints every crop's F1 so you can
choose another.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_qualitative_panel import (display_rgb, f1, match, outline,  # noqa: E402
                                    transcripts_rgb, trial_json)

TEXT, MUTED, EDGE = "#1f1f1f", "#5f5f5f", "#a3a3a3"
ADAPTER, BACKBONE, OUTLINE = "#257de0", "#3a8f3a", "#f2c12e"


def adapter_output(xn, weight, bias):
    """What the backbone receives: the 1x1 adapter applied to a normalized crop.

    xn: (H, W, C) normalized input; weight: (3, C); bias: (3,).
    """
    return np.einsum("hwc,oc->hwo", xn, weight) + bias


def draw(he, tx, backbone_in, weight, col_names, pred, out_base, title_note=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch

    fig = plt.figure(figsize=(14, 4.4), dpi=150)

    def image_ax(x, y, w, h, img, label, frame=None):
        ax = fig.add_axes([x, y, w, h])
        ax.imshow(img, interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_edgecolor(frame or EDGE)
            s.set_linewidth(1.5 if frame else 0.8)
        if label:
            ax.set_title(label, fontsize=9, color=TEXT, pad=4)
        return ax

    def arrow(x0, x1, y, label=None):
        fig.add_artist(matplotlib.patches.FancyArrowPatch(
            (x0, y), (x1, y), transform=fig.transFigure, arrowstyle="-|>",
            mutation_scale=14, color=TEXT, linewidth=1.4))
        if label:
            fig.text((x0 + x1) / 2, y - 0.04, label, ha="center", va="top",
                     fontsize=8, color=TEXT, linespacing=1.2)

    he_rgb, tx_rgb = display_rgb(he), transcripts_rgb(tx)
    # inputs
    image_ax(0.010, 0.53, 0.115, 0.37, tx_rgb, "Transcripts (UCHL1, FABP7)")
    image_ax(0.010, 0.07, 0.115, 0.37, he_rgb, "H&E")
    arrow(0.130, 0.185, 0.48, "align\nand stack")

    # six-channel stack: H&E behind, transcripts in front
    image_ax(0.205, 0.20, 0.110, 0.50, he_rgb, None)
    image_ax(0.190, 0.12, 0.110, 0.50, tx_rgb, None)
    fig.text(0.252, 0.78, "Six-channel stack", ha="center", fontsize=9, color=TEXT)
    fig.text(0.252, 0.05, "3 H&E + 3 transcript channels", ha="center", fontsize=8, color=MUTED)
    arrow(0.322, 0.372, 0.48)

    # adapter weights
    ax = fig.add_axes([0.385, 0.30, 0.155, 0.32])
    lim = float(np.abs(weight).max()) or 1.0
    ax.imshow(weight, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
    for (r, c), v in np.ndenumerate(weight):
        ax.text(c, r, f"{v:.2f}", ha="center", va="center", fontsize=7,
                color="white" if abs(v) > 0.6 * lim else TEXT)
    ax.set_xticks(range(weight.shape[1]), col_names, fontsize=7)
    ax.set_yticks(range(weight.shape[0]), [f"out {i + 1}" for i in range(weight.shape[0])], fontsize=7)
    ax.tick_params(length=0, colors=MUTED)
    for s in ax.spines.values():
        s.set_edgecolor(ADAPTER)
        s.set_linewidth(2)
    fig.text(0.4625, 0.78, "Linear 1×1 adapter (6 → 3)", ha="center", fontsize=9,
             color=ADAPTER, weight="bold")
    fig.text(0.4625, 0.66, "learned weights", ha="center", fontsize=8, color=MUTED)
    arrow(0.548, 0.588, 0.48)

    # what the backbone receives
    image_ax(0.600, 0.25, 0.115, 0.46, display_rgb(backbone_in), "Backbone input (3 channels)")
    arrow(0.722, 0.752, 0.48)

    # Cellpose-SAM
    fig.add_artist(FancyBboxPatch((0.758, 0.36), 0.075, 0.24, transform=fig.transFigure,
                                  boxstyle="round,pad=0.005", facecolor="#e6f2e3",
                                  edgecolor=BACKBONE, linewidth=2))
    fig.text(0.7955, 0.48, "Cellpose-SAM\n(fine-tuned)", ha="center", va="center",
             fontsize=9, color=TEXT, weight="bold")
    arrow(0.840, 0.868, 0.48)

    # prediction
    canvas = np.zeros(pred.shape + (3,))
    canvas = np.where(outline(pred, set(np.unique(pred[pred > 0]).tolist()))[..., None],
                      np.array([int(OUTLINE[i:i + 2], 16) / 255 for i in (1, 3, 5)]), canvas)
    image_ax(0.878, 0.25, 0.115, 0.46, canvas, "Predicted neurons")
    if title_note:
        fig.text(0.935, 0.18, title_note, ha="center", fontsize=8, color=MUTED)

    out_base.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out_base.with_suffix(f".{ext}"), bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--id", help="sample id to show (default: best-segmented crop)")
    ap.add_argument("--min-neurons", type=int, default=15)
    ap.add_argument("--seed", default="0")
    ap.add_argument("--trial", default="trial_full2.json")
    ap.add_argument("--sample-id-regex", default=r"(DRG_\d+)_.*_(\d+_\d+)")
    ap.add_argument("--mask-filter", default="_masks.png")
    ap.add_argument("--out", help="output folder (default: <data-root>/SignalReduction_results)")
    args = ap.parse_args()

    import torch
    from multipose2 import core, io, models, transforms
    from multipose2.modality_norm import ModalityNormalizer
    from multipose2.signal_levels import index_images

    root = Path(args.data_root)
    meta_path = trial_json(root, 100, args.trial)
    meta = json.loads(meta_path.read_text())
    norm = ModalityNormalizer.from_dict(meta["normalization"])
    layout = {s.name: list(s.channels) for s in norm.specs}
    order = sorted(layout, key=lambda n: layout[n][0])
    chans = [c for m in order for c in layout[m]]
    short = {"he": "H&E", "transcripts": "Tx"}
    col_names = [f"{short.get(m, m)} {c - layout[m][0] + 1}" for m in order for c in layout[m]]

    exts = (".tif", ".tiff", ".png", ".jpg", ".jpeg")
    dirs = {"he": root / "H&EStain" / "Test", "transcripts": root / "UnremovedTranscripts" / "Test"}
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
    if args.id and args.id not in ids:
        raise SystemExit(f"unknown id {args.id}; available: {ids}")

    def load(p):
        return transforms.convert_image(io.imread(str(p)), channel_axis=-1, do_3D=False)

    imgs = {m: {s: load(index[m][s]) for s in ids} for m in order}
    gts = {}
    for s in ids:
        g = np.asarray(io.imread(str(labels[s])))
        gts[s] = g[0] if g.ndim == 3 else g

    path = next((r.get("path") for k, r in meta["results"].items()
                 if k.split("/")[0] == "combo" and k.split("/")[1].lstrip("s") == str(args.seed).lstrip("s")),
                None)
    if not path:
        raise SystemExit(f"{meta_path}: no combo checkpoint for seed {args.seed}")
    model = models.CellposeModel(gpu=core.use_gpu(), pretrained_model="cpsam",
                                 nchan=len(chans), adapter_type="linear")
    model.net.load_model(path, device=model.device)
    x = {s: np.ascontiguousarray(np.concatenate([imgs[m][s] for m in order], -1).astype(np.float32))
         for s in ids}
    masks = dict(zip(ids, model.eval([x[s] for s in ids], batch_size=8, channel_axis=-1,
                                     normalize=norm.subset(chans))[0]))

    n_gt = {s: len(np.unique(gts[s][gts[s] > 0])) for s in ids}
    score = {}
    print(f"dual model, seed {args.seed}, full signal: per-crop loose F1 (found / false / missed)")
    for s in sorted(ids, key=lambda s: (-n_gt[s], s)):
        tp, fp, fn = match(gts[s], masks[s])
        score[s] = f1(len(tp), len(fp), len(fn))
        print(f"  {s:<20}{n_gt[s]:>4} neurons  F1 {score[s]:.2f} ({len(tp)}/{len(fp)}/{len(fn)})")
    if args.id:
        sid = args.id
    else:
        pool = [s for s in ids if n_gt[s] >= args.min_neurons] or ids
        sid = max(pool, key=lambda s: (score[s], n_gt[s]))
    print(f"showing {sid}")

    proj = model.net.input_adapter.proj
    weight = proj.weight.detach().float().cpu().numpy()[:, :, 0, 0]
    bias = proj.bias.detach().float().cpu().numpy()
    xn = norm.subset(chans)(x[sid], channel_axis=-1)
    backbone_in = adapter_output(xn, weight, bias)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    out_dir = Path(args.out) if args.out else root / "SignalReduction_results"
    base = out_dir / "pipeline_figure"
    tp, fp, fn = match(gts[sid], masks[sid])
    draw(imgs["he"][sid], imgs["transcripts"][sid],
         backbone_in, weight, col_names, masks[sid], base,
         title_note=f"{sid}: F1 {score[sid]:.2f} ({len(tp)} of {n_gt[sid]} found)")
    base.with_suffix(".json").write_text(json.dumps({
        "crop": sid, "seed": args.seed, "checkpoint": path, "f1": score[sid],
        "found": len(tp), "false_positives": len(fp), "missed": len(fn), "neurons": n_gt[sid],
        "adapter_weight": weight.tolist(), "adapter_bias": bias.tolist(), "columns": col_names,
    }, indent=1))
    print(f"wrote {base}.png, .pdf and .json")


if __name__ == "__main__":
    main()
