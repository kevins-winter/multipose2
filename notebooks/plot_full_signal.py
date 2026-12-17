"""Figure of the full-signal trial: each arm's score and the paired differences.

Reads the trial JSON that section 6c of train_multipose2_multimodal_adapters
writes (trial_full2.json) and redraws its numbers:

    A. loose and strict F1 of every arm, including the two ablations of the
       combined model (H&E zeroed, transcripts zeroed). Bars are the mean of
       the seeds, as in 6c's table; dots are the individual seeds; error bars
       are 95% bootstrap intervals over test crops with the seeds pooled.
    B. combined model minus each other arm, with 95% paired bootstrap
       intervals. The draws follow 6c exactly (one generator, seed 0, the same
       comparison order), so the intervals match 6c's printout.

Usage:
    python notebooks/plot_full_signal.py --data-root /path/Multipose_Data
"""
import argparse
import json
from pathlib import Path

import numpy as np

STRICT_FROM = 0.75   # strict F1 averages IoU thresholds >= this
ARMS = {
    "he": "H&E only",
    "transcripts": "transcripts only",
    "combo": "H&E + transcripts",
    "combo_without_he": "H&E + transcripts, H&E zeroed",
    "combo_without_transcripts": "H&E + transcripts, transcripts zeroed",
}
# 6c's comparison order; the shared generator makes the order matter
COMPARISONS = ["he", "transcripts", "combo_without_he", "combo_without_transcripts"]
METRICS = {"f1_50": "loose F1 (IoU 0.5)", "f1_strict": "strict F1 (IoU 0.75-0.95)"}
SHOWN = ("f1_50", "f1_strict", "precision", "recall")
# same slots as the per-level figures; ablations reuse the combo colour
COLOR = {"he": "#008a17", "transcripts": "#00b894", "combo": "#ee7fac",
         "combo_without_he": "#ee7fac", "combo_without_transcripts": "#ee7fac"}
HATCH = {"combo_without_he": "///", "combo_without_transcripts": "xxx"}
TEXT, GRID, MUTED = "#1f1f1f", "#e6e6e6", "#5f5f5f"


def thresholds(n):
    # metrics.F1_THRESHOLDS: 0.50 to 0.95 in steps of 0.05
    t = np.round(np.arange(0.5, 0.951, 0.05), 2)
    if len(t) != n:
        raise ValueError(f"counts have {n} IoU thresholds, expected {len(t)}")
    return t


def summarize(tp, fp, fn):
    """The scores 6c's summarize() returns, from per-crop counts."""
    TP, FP, FN = tp.sum(0), fp.sum(0), fn.sum(0)
    d = 2 * TP + FP + FN
    f1 = np.divide(2 * TP, d, where=d > 0, out=np.zeros(TP.shape, float))
    return {"f1_50": f1[0],
            "f1_strict": f1[thresholds(len(f1)) >= STRICT_FROM].mean(),
            "precision": TP[0] / max(TP[0] + FP[0], 1),
            "recall": TP[0] / max(TP[0] + FN[0], 1),
            "fp": FP[0], "fn": FN[0]}


def load(path):
    meta = json.loads(Path(path).read_text())
    out = {}
    for key, r in meta["results"].items():
        arm, seed = key.split("/")
        out.setdefault(arm, {})[int(seed.lstrip("s"))] = [np.asarray(c, float) for c in r["counts"]]
    return meta, out


def analyse(trial, seeds, n_boot):
    n_img = trial["combo"][seeds[0]][0].shape[0]
    pooled = {a: [np.concatenate([trial[a][s][k] for s in seeds]) for k in range(3)] for a in trial}

    def rows(pick):
        return np.concatenate([pick + j * n_img for j in range(len(seeds))])

    mean, per_seed, ci = {}, {}, {}
    for a in trial:
        per = [summarize(*trial[a][s]) for s in seeds]
        per_seed[a] = {m: [p[m] for p in per] for m in per[0]}
        mean[a] = {m: float(np.mean(v)) for m, v in per_seed[a].items()}

    # intervals for single arms come from their own generator, so they do not
    # disturb the draws that reproduce 6c's paired intervals
    rng_arm = np.random.default_rng(1)
    picks = [rows(rng_arm.choice(n_img, n_img)) for _ in range(n_boot)]
    for a in trial:
        b = np.array([[summarize(*(x[r] for x in pooled[a]))[m] for m in SHOWN] for r in picks])
        lo, hi = np.percentile(b, [2.5, 97.5], axis=0)
        ci[a] = {m: (float(lo[i]), float(hi[i])) for i, m in enumerate(SHOWN)}

    rng = np.random.default_rng(0)
    diff = {}
    for other in COMPARISONS:
        if other not in pooled:
            continue
        d = []
        for _ in range(n_boot):
            r = rows(rng.choice(n_img, n_img))
            sa = summarize(*(x[r] for x in pooled["combo"]))
            sb = summarize(*(x[r] for x in pooled[other]))
            d.append([sa[m] - sb[m] for m in SHOWN])
        sa, sb = summarize(*pooled["combo"]), summarize(*pooled[other])
        lo, hi = np.percentile(np.array(d), [2.5, 97.5], axis=0)
        diff[other] = {m: (float(sa[m] - sb[m]), float(lo[i]), float(hi[i]))
                       for i, m in enumerate(SHOWN)}
    return n_img, mean, per_seed, ci, diff


def draw(arms, seeds, n_img, mean, per_seed, ci, diff, out_base):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), dpi=130,
                             gridspec_kw={"width_ratios": [1.35, 1]})

    def style(ax, title, ylabel):
        ax.set_title(title, loc="left", color=TEXT, fontsize=11)
        ax.set_ylabel(ylabel, color=TEXT)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors=MUTED)

    ax = axes[0]
    width = 0.8 / len(arms)
    for g, m in enumerate(METRICS):
        for i, a in enumerate(arms):
            x = g + (i - (len(arms) - 1) / 2) * width
            y = mean[a][m]
            lo, hi = ci[a][m]
            ax.bar(x, y, width * 0.92, color=COLOR[a], alpha=0.35 if a in HATCH else 0.85,
                   hatch=HATCH.get(a), edgecolor=COLOR[a], linewidth=1)
            ax.errorbar(x, y, yerr=[[max(y - lo, 0)], [max(hi - y, 0)]], color=TEXT,
                        linewidth=1, capsize=3)
            ax.scatter(np.full(len(seeds), x), per_seed[a][m], s=10, color=TEXT, zorder=3)
            if max(per_seed[a][m]) == 0:
                ax.text(x, 0.02, "no predictions", rotation=90, ha="center", va="bottom",
                        fontsize=7.5, color=MUTED)
    ax.set_xticks(range(len(METRICS)), ["loose F1 (IoU 0.5)", "strict F1 (IoU 0.75-0.95)"])
    ax.set_ylim(0, 1)
    style(ax, "A. Score of each arm at full signal", "F1")
    handles = [Patch(facecolor=COLOR[a], alpha=0.35 if a in HATCH else 0.85,
                     hatch=HATCH.get(a), edgecolor=COLOR[a], label=ARMS[a]) for a in arms]

    ax = axes[1]
    shown = [o for o in COMPARISONS if o in diff and o != "combo_without_transcripts"]
    width = 0.8 / max(len(shown), 1)
    for g, m in enumerate(METRICS):
        for i, o in enumerate(shown):
            x = g + (i - (len(shown) - 1) / 2) * width
            v, lo, hi = diff[o][m]
            ax.errorbar(x, v, yerr=[[v - lo], [hi - v]], color=COLOR[o], marker="o",
                        markersize=6, capsize=3, linewidth=2,
                        markerfacecolor="white" if o in HATCH else COLOR[o])
            ax.text(x, hi + 0.012, f"{v:+.3f}{'*' if lo > 0 or hi < 0 else ''}",
                    ha="center", va="bottom", fontsize=7.5, color=TEXT)
    ax.axhline(0, color="#9c9c9c", linewidth=1)
    tops = [diff[o][m][2] for o in shown for m in METRICS]
    bottoms = [diff[o][m][1] for o in shown for m in METRICS]
    if tops:
        span = max(tops) - min(min(bottoms), 0)
        ax.set_ylim(min(min(bottoms), 0) - 0.05 * span, max(tops) + 0.15 * span)
    ax.set_xticks(range(len(METRICS)), ["loose F1", "strict F1"])
    style(ax, "B. H&E + transcripts minus each other arm", "difference in F1")
    handles += [plt.Line2D([], [], color=COLOR[o], marker="o", linewidth=2,
                           markerfacecolor="white" if o in HATCH else COLOR[o],
                           label=f"B: minus {ARMS[o]}") for o in shown]

    fig.legend(handles, [h.get_label() for h in handles], frameon=False, fontsize=8,
               ncol=3, loc="upper left", bbox_to_anchor=(0.01, 0.0))
    note = ("Bars: mean of seeds; dots: individual seeds. Error bars: 95% bootstrap over "
            f"{n_img} test crops, seeds {seeds} pooled; B is paired (* = interval excludes zero).")
    if "combo_without_transcripts" in diff:
        v = diff["combo_without_transcripts"]["f1_50"][0]
        note += f" Minus transcripts zeroed ({v:+.3f} loose F1) is off the scale and left out of B."
    fig.text(0.01, -0.2, note, fontsize=8, color=MUTED)
    fig.tight_layout()
    out_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_base.with_suffix(".png"), bbox_inches="tight")
    fig.savefig(out_base.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--trial", type=Path, default=None,
                    help="trial JSON; default <data-root>/SynthesizedMultimodal/Train/models/trial_full2.json")
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--out", type=Path, default=None,
                    help="output folder; default <data-root>/SignalReduction_results")
    args = ap.parse_args(argv)

    path = args.trial or args.data_root / "SynthesizedMultimodal" / "Train" / "models" / "trial_full2.json"
    meta, trial = load(path)
    if "combo" not in trial:
        raise SystemExit(f"{path} has no combo arm")
    seeds = sorted(set.intersection(*(set(v) for v in trial.values())))
    arms = [a for a in ARMS if a in trial]
    n_img, mean, per_seed, ci, diff = analyse({a: trial[a] for a in arms}, seeds, args.bootstrap)

    print(f"{path}\nseeds {seeds}, {n_img} test crops\n")
    print(f"{'arm':<40}{'loose F1':>10}{'strict F1':>11}{'precision':>11}{'recall':>9}"
          f"{'false +':>9}{'missed':>8}   mean of seeds")
    for a in arms:
        v = mean[a]
        print(f"{ARMS[a]:<40}{v['f1_50']:>10.3f}{v['f1_strict']:>11.3f}{v['precision']:>11.3f}"
              f"{v['recall']:>9.3f}{v['fp']:>9.0f}{v['fn']:>8.0f}")
    print("\npaired difference, H&E + transcripts minus each arm (* = interval excludes zero)")
    for o, by in diff.items():
        print(f"  minus {ARMS[o]}")
        for m in SHOWN:
            v, lo, hi = by[m]
            print(f"      {m:<10} {v:+.3f}  [{lo:+.3f}, {hi:+.3f}]{'  *' if lo > 0 or hi < 0 else ''}")

    out_dir = args.out or args.data_root / "SignalReduction_results"
    base = out_dir / "full_signal"
    draw(arms, seeds, n_img, mean, per_seed, ci, diff, base)
    base.with_suffix(".json").write_text(json.dumps({
        "trial_json": str(path), "seeds": seeds, "n_crops": n_img,
        "mean_of_seeds": mean, "per_seed": per_seed, "ci": ci, "combo_minus": diff,
    }, indent=2, default=float))
    print(f"\nwrote {base}.png, .pdf and .json")


if __name__ == "__main__":
    main()
