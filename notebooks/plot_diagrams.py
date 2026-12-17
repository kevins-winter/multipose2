"""Draw the two architecture diagrams of the progress report.

    Figure 1  the model used for every result: H&E and transcripts stacked into
              six channels, a linear 1x1 adapter to three, Cellpose-SAM.
    Figure 5  the planned model: the same path plus one multiscale branch per
              modality whose weighted corrections are added to the base
              prediction (multipose2/roles.py; implemented, not yet trained).

No data or GPU needed. Layout is in units of a 760-wide canvas, y downwards.

Usage:
    python notebooks/plot_diagrams.py --out figures
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

W = 760              # canvas width in layout units
INCH = 7.6           # figure width in inches
PT = 72 * INCH / W   # points per layout unit
TEXT, QUIET, EDGE = "#1f1f1f", "#5f5f5f", "#a3a3a3"
ACCENT = "#257de0"


class Canvas:
    def __init__(self, height):
        self.h = height
        self.fig = plt.figure(figsize=(INCH, INCH * height / W))
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set_xlim(0, W)
        self.ax.set_ylim(height, 0)
        self.ax.axis("off")

    def text(self, x, y, s, size=13, weight="normal", color=TEXT, ha="center"):
        self.ax.text(x, y, s, fontsize=size * PT, fontweight=weight, color=color,
                     ha=ha, va="baseline")

    def box(self, x, y, w, h, name=None, lines=(), accent=False, inner=False):
        face = ACCENT if accent else "none"
        self.ax.add_patch(FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0,rounding_size=8",
            facecolor=face, alpha=None, edgecolor=ACCENT if accent else EDGE,
            linewidth=(2 if accent else 1.25) * PT, zorder=1 if inner else 0))
        if accent:   # a light tint under a strong outline
            self.ax.patches[-1].set_facecolor((0.145, 0.49, 0.878, 0.08))
        cx = x + w / 2
        if name:
            self.text(cx, y + 24, name, weight="bold")
        for i, line in enumerate(lines):
            self.text(cx, y + 42 + 16 * i, line, size=11.5, color=QUIET)

    def arrow(self, *points, dashed=False):
        xs, ys = zip(*points)
        if len(points) > 2:
            self.ax.plot(xs[:-1], ys[:-1], color=EDGE, linewidth=1.25 * PT,
                         linestyle=(0, (4, 4)) if dashed else "-", solid_capstyle="butt")
        self.ax.annotate("", xy=points[-1], xytext=points[-2],
                         arrowprops=dict(arrowstyle="-|>", color=EDGE, lw=1.25 * PT,
                                         linestyle="--" if dashed else "-",
                                         shrinkA=0, shrinkB=0, mutation_scale=9))

    def save(self, base):
        base.parent.mkdir(parents=True, exist_ok=True)
        for ext in (".png", ".pdf"):
            self.fig.savefig(base.with_suffix(ext), dpi=200)
        plt.close(self.fig)


def figure1(base):
    c = Canvas(496)
    cx, lx, rx = 380, 220, 540
    A, B, C, D, E = 64, 152, 240, 328, 416
    c.text(24, 28, "Both modalities enter Cellpose-SAM through one linear adapter",
           size=15, weight="bold", ha="left")
    c.text(24, 48, "Single-modality arms follow the same path with only their own three channels.",
           size=11.5, color=QUIET, ha="left")
    c.box(72, A, 296, 56, "H&E", ["3 channels, per-crop percentile normalization"])
    c.box(392, A, 296, 56, "Rendered transcripts", ["3 channels, fixed range fitted on training set"])
    c.box(210, B, 340, 56, "Six-channel stack", ["500 × 500 crop, channels concatenated"])
    c.box(210, C, 340, 56, "Linear input adapter (6 → 3)",
          ["learned, at 100× the backbone learning rate"], accent=True)
    c.box(210, D, 340, 56, "Cellpose-SAM", ["ViT encoder and flow head, whole model fine-tuned"])
    c.box(210, E, 340, 56, "Neuron instance masks", ["flows and cell probability turned into masks"])
    c.arrow((lx, A + 56), (lx, A + 72), (cx - 60, A + 72), (cx - 60, B))
    c.arrow((rx, A + 56), (rx, A + 72), (cx + 60, A + 72), (cx + 60, B))
    for y0, y1 in ((B, C), (C, D), (D, E)):
        c.arrow((cx, y0 + 56), (cx, y1))
    c.save(base)


def figure5(base):
    c = Canvas(600)
    lx, bx = 170, 548
    A, B, C, D, E, F = 64, 152, 240, 328, 416, 520
    c.text(24, 28, "Planned: per-modality branches correct the base prediction",
           size=15, weight="bold", ha="left")
    c.text(24, 48, "Highlighted parts are new; the rest is the current model. Implemented, not yet trained.",
           size=11.5, color=QUIET, ha="left")
    c.box(24, A, 712, 56, "Six-channel stack: H&E (3 channels) + transcripts (3 channels)",
          ["500 × 500 crop"])
    c.text(bx + 10, 186, "each modality’s own channels", size=11.5, color=QUIET, ha="left")
    c.box(24, B, 292, 56, "Linear input adapter (6 → 3)", ["as in the current model"])
    c.box(24, C, 292, 56, "Cellpose-SAM", ["ViT encoder and flow head"])
    c.box(24, D, 292, 56, "Base prediction", ["cell probability and flows"])
    c.box(360, C, 376, 144, accent=True)
    c.text(bx, C + 22, "Multiscale branches, one per modality", weight="bold")
    c.box(376, C + 32, 164, 72, "H&E branch", ["dilated convolutions", "at full resolution"], inner=True)
    c.box(556, C + 32, 164, 72, "Transcript branch", ["dilated convolutions", "at full resolution"],
          inner=True)
    c.text(bx, C + 128, "optionally conditioned on backbone features (dashed)", size=11.5, color=QUIET)
    c.box(360, E, 376, 72, "Weighted corrections",
          ["added to the cell-probability logit and to the flows",
           "each modality’s terms scaled by a learned coefficient"], accent=True)
    c.box(24, F, 712, 56, "Corrected prediction → neuron masks", ["base prediction plus the corrections"])
    c.arrow((lx, A + 56), (lx, B))
    c.arrow((bx, A + 56), (bx, C))
    c.arrow((lx, B + 56), (lx, C))
    c.arrow((lx, C + 56), (lx, D))
    c.arrow((bx, C + 144), (bx, E))
    c.arrow((lx, D + 56), (lx, F))
    c.arrow((bx, E + 72), (bx, F))
    c.arrow((316, C + 28), (360, C + 28), dashed=True)
    c.save(base)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, default=Path("figures"))
    args = ap.parse_args(argv)
    figure1(args.out / "fig1_model")
    figure5(args.out / "fig5_planned_model")
    print(f"wrote {args.out}/fig1_model and fig5_planned_model (.png, .pdf)")


if __name__ == "__main__":
    main()
