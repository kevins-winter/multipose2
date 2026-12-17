"""Figure 5 in picture form: the planned per-modality branch model.

Same style as plot_pipeline_figure.py (Figure 1), on the same kind of real test
crop, but for the model in multipose2/roles.py that is implemented and not yet
trained, so the modules are drawn rather than computed:

    main path    H&E + transcripts -> six-channel stack -> linear 1x1 adapter
                 -> Cellpose-SAM -> base prediction (cell probability, flows)
    new branches each modality's own channels -> a small multiscale branch
                 (dilated convolutions at full resolution), optionally
                 conditioned on backbone features -> weighted corrections,
                 one learned coefficient per modality
    output       base prediction + corrections -> neuron masks

Only the two input crops are real images; no model or GPU is needed.

Usage:
    python notebooks/plot_planned_figure.py --data-root /path/Multipose_Data --id DRG_1_500_2000
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_qualitative_panel import display_rgb, transcripts_rgb  # noqa: E402

TEXT, MUTED, EDGE = "#1f1f1f", "#5f5f5f", "#a3a3a3"
ADAPTER, BACKBONE, NEW = "#257de0", "#3a8f3a", "#e0731f"


def draw(he, tx, out_base, crop_name=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Ellipse, FancyArrowPatch, FancyBboxPatch, Rectangle

    fig = plt.figure(figsize=(14, 6.2), dpi=150)
    T = fig.transFigure
    aspect = 14 / 6.2      # figure-fraction units: x is this much longer than y

    def image_ax(x, y, w, h, img, label=None):
        ax = fig.add_axes([x, y, w, h])
        ax.imshow(img, interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_edgecolor(EDGE)
            s.set_linewidth(0.8)
        if label:
            ax.set_title(label, fontsize=9, color=TEXT, pad=4)

    def box(x, y, w, h, title, lines=(), color=EDGE, fill="white", bold=True):
        fig.add_artist(FancyBboxPatch((x, y), w, h, transform=T, boxstyle="round,pad=0.004",
                                      facecolor=fill, edgecolor=color, linewidth=2 if color != EDGE else 1.2))
        n = len(lines)
        cy = y + h / 2 + 0.022 * n / 2
        fig.text(x + w / 2, cy, title, ha="center", va="center", fontsize=9, color=TEXT,
                 weight="bold" if bold else "normal")
        for i, line in enumerate(lines):
            fig.text(x + w / 2, cy - 0.04 * (i + 1), line, ha="center", va="center",
                     fontsize=7.5, color=MUTED)

    def arrow(*pts, dashed=False, color=TEXT):
        if len(pts) > 2:
            xs, ys = zip(*pts[:-1])
            fig.add_artist(matplotlib.lines.Line2D(xs, ys, transform=T, color=color, linewidth=1.3,
                                                   linestyle=(0, (4, 3)) if dashed else "-"))
        fig.add_artist(FancyArrowPatch(pts[-2], pts[-1], transform=T, arrowstyle="-|>",
                                       mutation_scale=13, color=color, linewidth=1.3,
                                       linestyle=(0, (4, 3)) if dashed else "-"))

    def kernels(x, y, color):
        """Five 3x3 kernels at dilation 1, 2, 4, 8, 16: the receptive field widens."""
        for i, d in enumerate((1, 2, 4, 8, 16)):
            size = 0.005 + 0.0028 * i          # half-width in x
            cx = x + 0.022 + i * 0.044
            fig.add_artist(Rectangle((cx - size, y - size * aspect), 2 * size, 2 * size * aspect,
                                     transform=T, fill=False, edgecolor=EDGE, linewidth=0.6))
            for a in (-1, 0, 1):
                for b in (-1, 0, 1):
                    fig.add_artist(Ellipse((cx + a * size * 0.8, y + b * size * 0.8 * aspect),
                                           0.0028, 0.0028 * aspect, transform=T, color=color))
            fig.text(cx, y - size * aspect - 0.03, f"d={d}", ha="center", fontsize=6.5, color=MUTED)

    he_rgb, tx_rgb = display_rgb(he), transcripts_rgb(tx)
    r1, r2, r3 = 0.80, 0.50, 0.19        # main path, transcript branch, H&E branch

    fig.text(0.01, 0.985, "Planned: per-modality branches correct the base prediction (implemented, not yet trained)",
             fontsize=11, color=TEXT, weight="bold", va="top")
    image_ax(0.010, 0.56, 0.105, 0.33, tx_rgb, "Transcripts (UCHL1, FABP7)")
    image_ax(0.010, 0.05, 0.105, 0.33, he_rgb, "H&E")
    if crop_name:
        fig.text(0.0625, 0.015, crop_name, ha="center", fontsize=7, color=MUTED)

    # main path (as in Figure 1)
    image_ax(0.175, 0.70, 0.065, 0.18, he_rgb)
    image_ax(0.165, 0.68, 0.065, 0.18, tx_rgb)
    fig.text(0.205, 0.905, "Six-channel stack", ha="center", fontsize=8.5, color=TEXT)
    arrow((0.118, 0.80), (0.158, 0.80))
    arrow((0.118, 0.30), (0.140, 0.30), (0.140, 0.74), (0.158, 0.74))
    box(0.265, r1 - 0.07, 0.10, 0.14, "Linear 1×1", ["adapter (6 → 3)"], color=ADAPTER, fill="#eaf2fc")
    arrow((0.240, r1), (0.262, r1))
    box(0.395, r1 - 0.07, 0.10, 0.14, "Cellpose-SAM", ["(fine-tuned)"], color=BACKBONE, fill="#e6f2e3")
    arrow((0.368, r1), (0.392, r1))
    box(0.525, r1 - 0.07, 0.12, 0.14, "Base prediction", ["cell probability", "and flows"])
    arrow((0.498, r1), (0.522, r1))

    # per-modality branches (new)
    for y, name, src_y in ((r2, "Transcript branch", 0.66), (r3, "H&E branch", 0.21)):
        box(0.265, y - 0.11, 0.23, 0.22, "", [], color=NEW, fill="#fdf0e6")
        fig.text(0.38, y + 0.08, name, ha="center", va="center", fontsize=9, color=TEXT, weight="bold")
        kernels(0.272, y + 0.005, NEW)
        fig.text(0.38, y - 0.095, "dilated convolutions at full resolution", ha="center",
                 fontsize=7, color=MUTED)
    arrow((0.118, 0.66), (0.150, 0.66), (0.150, r2), (0.262, r2), color=NEW)
    arrow((0.118, 0.12), (0.150, 0.12), (0.150, r3), (0.262, r3), color=NEW)
    fig.text(0.205, r2 + 0.015, "own channels", ha="center", fontsize=7.5, color=NEW)
    fig.text(0.205, r3 + 0.015, "own channels", ha="center", fontsize=7.5, color=NEW)

    # optional conditioning on backbone features
    arrow((0.445, r1 - 0.072), (0.445, r2 + 0.112), dashed=True, color=MUTED)
    fig.text(0.452, 0.665, "backbone features\n(optional)", ha="left", va="center", fontsize=7, color=MUTED)

    # weighted corrections and the sum
    box(0.525, 0.24, 0.12, 0.25, "Weighted", ["corrections", "× learned weight", "per modality"],
        color=NEW, fill="#fdf0e6")
    arrow((0.497, r2), (0.522, r2 - 0.08), color=NEW)
    arrow((0.497, r3), (0.522, r3 + 0.13), color=NEW)
    fig.add_artist(Ellipse((0.700, r1), 0.04, 0.04 * aspect, transform=T, facecolor="white",
                           edgecolor=TEXT, linewidth=1.3))
    fig.text(0.700, r1, "+", ha="center", va="center", fontsize=14, color=TEXT)
    arrow((0.648, r1), (0.679, r1))
    arrow((0.648, 0.365), (0.700, 0.365), (0.700, r1 - 0.046), color=NEW)
    fig.text(0.708, 0.56, "added to cell\nprobability and flows", ha="left", va="center", fontsize=7, color=NEW)
    box(0.760, r1 - 0.07, 0.15, 0.14, "Corrected prediction", ["→ neuron masks"])
    arrow((0.721, r1), (0.757, r1))

    # key
    fig.text(0.76, 0.30, "■ new in the planned model", color=NEW, fontsize=8)
    fig.text(0.76, 0.25, "■ as in the current model (Figure 1)", color=ADAPTER, fontsize=8)
    fig.text(0.76, 0.20, "Training with random modality dropout\nis planned so the model can segment\nfrom H&E alone.",
             color=MUTED, fontsize=7.5, va="top")

    out_base.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out_base.with_suffix(f".{ext}"), bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--id", required=True, help="sample id of the test crop to show (e.g. the Figure 1 crop)")
    ap.add_argument("--sample-id-regex", default=r"(DRG_\d+)_.*_(\d+_\d+)")
    ap.add_argument("--mask-filter", default="_masks.png")
    ap.add_argument("--out", help="output folder (default: <data-root>/SignalReduction_results)")
    args = ap.parse_args()

    from multipose2 import io, transforms
    from multipose2.signal_levels import index_images

    root = Path(args.data_root)
    exts = (".tif", ".tiff", ".png", ".jpg", ".jpeg")
    dirs = {"he": root / "H&EStain" / "Test", "transcripts": root / "UnremovedTranscripts" / "Test"}
    index = {m: index_images(d, args.sample_id_regex, exts, args.mask_filter) for m, d in dirs.items()}
    missing = [m for m in dirs if args.id not in index[m]]
    if missing:
        raise SystemExit(f"{args.id} not found in {[str(dirs[m]) for m in missing]}")

    def load(p):
        return transforms.convert_image(io.imread(str(p)), channel_axis=-1, do_3D=False)

    out_dir = Path(args.out) if args.out else root / "SignalReduction_results"
    base = out_dir / "planned_figure"
    draw(load(index["he"][args.id]), load(index["transcripts"][args.id]), base, crop_name=args.id)
    print(f"wrote {base}.png and .pdf")


if __name__ == "__main__":
    main()
