"""Figure: models trained at each signal level vs. models trained at full signal.

Reads the section 6c trial JSON of every per-level run
(SynthesizedMultimodal_L<level>/Train/models/<trial>.json), the full-signal run
(SynthesizedMultimodal/Train/models/<trial>.json) as level 100, and, if present,
SignalReduction_results/signal_reduction.json for the models trained once at
full signal and tested at every level.

With signal_reduction.json the figure has four panels:
    A. each arm trained and tested at each level
    B. dual minus each single modality, trained at each level
    C. models trained once at 100%, tested at each level, with fitted and
       per-crop normalization (the H&E-only model as reference)
    D. gain from retraining: trained at the level minus trained at 100%
Without it, only A and B.

Usage:
    python notebooks/plot_matched_levels.py --data-root /path/Multipose_Data
    python notebooks/plot_matched_levels.py --data-root ... --metric f1_strict

Only seeds present at every level are used, so every level has the same number
of models. Intervals are 95% bootstraps over test crops; differences are paired
(the same resample for both arms).
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np

STRICT_FROM = 0.75   # strict F1 averages IoU thresholds >= this
ARMS = {"he": "H&E only", "transcripts": "transcripts only", "combo": "H&E + transcripts"}
MISMATCHED = {"transcripts": "Trained transcripts, fitted norm",
              "combo": "Multipose H&E+transcripts, fitted norm"}
# rows of signal_reduction.json: (arm, normalization) -> row name
TRANSFER = {("transcripts", "fitted"): "Trained transcripts, fitted norm",
            ("transcripts", "per-crop"): "Trained transcripts, per-crop norm",
            ("combo", "fitted"): "Multipose H&E+transcripts, fitted norm",
            ("combo", "per-crop"): "Multipose H&E+transcripts, per-crop norm",
            ("he", "fitted"): "Trained H&E only"}
# default categorical palette, the same slots as the signal-reduction figure
COLOR = {"he": "#008a17", "transcripts": "#00b894", "combo": "#ee7fac"}
MARKER = {"he": "s", "transcripts": "^", "combo": "o"}
TEXT, GRID, MUTED = "#1f1f1f", "#e6e6e6", "#5f5f5f"


def thresholds(n):
    # metrics.F1_THRESHOLDS: 0.50 to 0.95 in steps of 0.05
    t = np.round(np.arange(0.5, 0.951, 0.05), 2)
    if len(t) != n:
        raise ValueError(f"counts have {n} IoU thresholds, expected {len(t)}")
    return t


def summarize(tp, fp, fn, metric):
    TP, FP, FN = tp.sum(0), fp.sum(0), fn.sum(0)
    d = 2 * TP + FP + FN
    f1 = np.divide(2 * TP, d, where=d > 0, out=np.zeros(TP.shape, float))
    if metric == "f1_50":
        return f1[0]
    if metric == "f1_strict":
        return f1[thresholds(len(f1)) >= STRICT_FROM].mean()
    if metric == "precision":
        return TP[0] / max(TP[0] + FP[0], 1)
    if metric == "recall":
        return TP[0] / max(TP[0] + FN[0], 1)
    raise ValueError(metric)


def load_trial(path):
    meta = json.loads(Path(path).read_text())
    out = {}   # out[arm][seed] = [tp, fp, fn] arrays (crops x thresholds)
    for key, r in meta["results"].items():
        arm, seed = key.split("/")
        out.setdefault(arm, {})[int(seed.lstrip("s"))] = [np.asarray(c, float) for c in r["counts"]]
    return out


def pooled(trial, arm, seeds):
    return [np.concatenate([trial[arm][s][k] for s in seeds]) for k in range(3)]


def boot_rows(n_img, n_rep, picks):
    return [np.concatenate([p + j * n_img for j in range(n_rep)]) for p in picks]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--trial", default="trial_full2.json", help="trial JSON name in each models/ folder")
    ap.add_argument("--metric", default="f1_50", choices=["f1_50", "f1_strict", "precision", "recall"])
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--out", type=Path, default=None, help="default: <data-root>/SignalReduction_results")
    args = ap.parse_args(argv)
    root, metric = args.data_root, args.metric
    out_dir = args.out or root / "SignalReduction_results"

    paths = {100.0: root / "SynthesizedMultimodal" / "Train" / "models" / args.trial}
    for d in root.glob("SynthesizedMultimodal_L*"):
        m = re.fullmatch(r"SynthesizedMultimodal_L(\d+(?:\.\d+)?)", d.name)
        p = d / "Train" / "models" / args.trial
        if m and p.exists():
            paths[float(m.group(1))] = p
    missing = [str(p) for p in paths.values() if not p.exists()]
    if missing:
        raise SystemExit(f"missing trial JSON: {missing}")
    levels = sorted(paths)
    trials = {lv: load_trial(paths[lv]) for lv in levels}
    print("levels found:", [f"{lv:g}" for lv in levels])

    arms = [a for a in ARMS if all(a in trials[lv] for lv in levels)]
    seeds = sorted(set.intersection(*(set(trials[lv][a]) for lv in levels for a in arms)))
    if not seeds:
        raise SystemExit("no seed is present for every arm at every level")
    n_img = {lv: trials[lv][arms[0]][seeds[0]][0].shape[0] for lv in levels}
    if len(set(n_img.values())) != 1:
        raise SystemExit(f"levels have different test-set sizes: {n_img}")
    n_img = n_img[levels[0]]
    print(f"arms {arms}, seeds {seeds} (only seeds present at every level), {n_img} test crops")

    rng = np.random.default_rng(0)
    rows = boot_rows(n_img, len(seeds), [rng.choice(n_img, n_img) for _ in range(args.bootstrap)])

    score, ci, diff = {a: {} for a in arms}, {a: {} for a in arms}, {}
    for lv in levels:
        c = {a: pooled(trials[lv], a, seeds) for a in arms}
        b = {a: np.array([summarize(*(x[r] for x in c[a]), metric) for r in rows]) for a in arms}
        for a in arms:
            score[a][lv] = summarize(*c[a], metric)
            ci[a][lv] = np.percentile(b[a], [2.5, 97.5])
        if "combo" in arms:
            for other in (a for a in arms if a != "combo"):
                d = b["combo"] - b[other]
                diff.setdefault(other, {})[lv] = (score["combo"][lv] - score[other][lv],
                                                  *np.percentile(d, [2.5, 97.5]))

    # trained once at full signal, tested at every level (signal-reduction notebook)
    mis, tr, tr_ci, gain = {}, {}, {}, {}
    sr = root / "SignalReduction_results" / "signal_reduction.json"
    if sr.exists():
        srj = json.loads(sr.read_text())
        # its counts are per crop, summed over seeds; sum the matched runs the
        # same way so the two can be paired crop by crop
        rng_t = np.random.default_rng(1)
        picks = [rng_t.choice(n_img, n_img) for _ in range(args.bootstrap)]
        for key, name in TRANSFER.items():
            if name not in srj["counts"]:
                continue
            by = {float(k): [np.asarray(x, float) for x in v] for k, v in srj["counts"][name].items()}
            if any(by[lv][0].shape[0] % n_img for lv in by):
                raise SystemExit(f"{sr}: {name} rows are not a multiple of {n_img} crops")
            # seeds are stacked along the crop axis (all crops of one seed,
            # then the next); sum them so row i is crop i
            by = {lv: [x.reshape(-1, n_img, x.shape[1]).sum(0) for x in v] for lv, v in by.items()}
            tr[key] = {lv: summarize(*by[lv], metric) for lv in levels if lv in by}
            tr_ci[key] = {lv: np.percentile([summarize(*(x[p] for x in by[lv]), metric) for p in picks],
                                            [2.5, 97.5]) for lv in levels if lv in by}
            arm, norm = key
            if norm == "fitted" and arm in arms and arm != "he":
                gain[arm] = {}
                for lv in levels:
                    if lv not in by:
                        continue
                    m = [sum(trials[lv][arm][s][k] for s in seeds) for k in range(3)]
                    d = [summarize(*(x[p] for x in m), metric) - summarize(*(x[p] for x in by[lv]), metric)
                         for p in picks]
                    gain[arm][lv] = (summarize(*m, metric) - summarize(*by[lv], metric),
                                     *np.percentile(d, [2.5, 97.5]))
        for a, name in MISMATCHED.items():
            if name in srj["counts"]:
                by = {float(k): [np.asarray(x, float) for x in v] for k, v in srj["counts"][name].items()}
                mis[a] = {lv: summarize(*by[lv], metric) for lv in levels if lv in by}
        print(f"trained-at-full-signal curves from {sr}")

    lab = {"f1_50": "loose F1 (IoU 0.5)", "f1_strict": "strict F1 (IoU 0.75-0.95)",
           "precision": "precision", "recall": "recall"}[metric]
    print(f"\n{lab}, trained and tested at the same level, seeds {seeds}")
    print(f"{'arm':<40}" + "".join(f"{lv:>20g}" for lv in levels))
    for a in arms:
        print(f"{ARMS[a]:<40}" + "".join(
            f"{score[a][lv]:.3f} [{ci[a][lv][0]:.2f}, {ci[a][lv][1]:.2f}]".rjust(20) for lv in levels))
    for a, by in mis.items():
        print(f"{ARMS[a] + ', trained at 100% only':<40}" + "".join(f"{by.get(lv, np.nan):>20.3f}" for lv in levels))
    print("\npaired difference, dual minus single (* = interval excludes zero)")
    for other, by in diff.items():
        cells = []
        for lv in levels:
            v, lo, hi = by[lv]
            cells.append(f"{v:+.3f}{'*' if lo > 0 or hi < 0 else ' '} [{lo:+.2f}, {hi:+.2f}]")
        print(f"{'combo - ' + other:<40}" + "".join(c.rjust(24) for c in cells))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = np.arange(len(levels))
    four = bool(tr)
    fig, axes = plt.subplots(2 if four else 1, 2, figsize=(12.5, 9.4 if four else 4.6), dpi=130)
    axes = axes.ravel()

    def style(ax, title, ylabel):
        ax.set_title(title, loc="left", color=TEXT, fontsize=11)
        ax.set_ylabel(ylabel, color=TEXT)
        ax.set_xticks(x, [f"{lv:g}" for lv in levels])
        ax.set_xlabel("transcript spots kept (% of original)", color=TEXT)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors=MUTED)

    handles = []
    # with transfer data the panels run from no retraining to retraining:
    # A trained at 100% only, B retrained at each level, C dual minus single
    # (retrained), D gain from retraining
    slot = ({"transfer": 0, "matched": 1, "diff": 2, "gain": 3} if four
            else {"matched": 0, "diff": 1})
    tag = {k: "ABCD"[v] for k, v in slot.items()}
    ax = axes[slot["matched"]]
    for a in arms:
        y = np.array([score[a][lv] for lv in levels])
        lo, hi = np.array([ci[a][lv] for lv in levels]).T
        handles.append(ax.errorbar(
            x, y, yerr=[np.clip(y - lo, 0, None), np.clip(hi - y, 0, None)],
            color=COLOR[a], marker=MARKER[a], linestyle="-", linewidth=2,
            markersize=6, capsize=3, label=f"{tag['matched']}: {ARMS[a]}, retrained at each level"))
    for a, by in ({} if four else mis).items():
        lv_ok = [i for i, lv in enumerate(levels) if lv in by]
        handles += ax.plot(x[lv_ok], [by[levels[i]] for i in lv_ok], color=COLOR[a],
                           marker=MARKER[a], markerfacecolor="white", linestyle=":",
                           linewidth=1.5, markersize=6, label=f"{ARMS[a]}, trained at 100% only")
    style(ax, f"{tag['matched']}. Retrained at each level", lab)
    ax.set_ylim(0, 1)

    ax = axes[slot["diff"]]
    for other, by in diff.items():
        y = np.array([by[lv][0] for lv in levels])
        lo = np.array([by[lv][1] for lv in levels])
        hi = np.array([by[lv][2] for lv in levels])
        handles.append(ax.errorbar(
            x, y, yerr=[y - lo, hi - y], color=COLOR[other], marker=MARKER[other],
            linestyle="-", linewidth=2, markersize=6, capsize=3,
            label=f"{tag['diff']}: H&E + transcripts minus {ARMS[other]}"))
    ax.axhline(0, color="#9c9c9c", linewidth=1)
    style(ax, f"{tag['diff']}. Dual minus single modality, retrained at each level", f"difference in {lab}")

    if four:
        ax = axes[slot["transfer"]]
        for (a, norm), by in tr.items():
            lv_ok = [i for i, lv in enumerate(levels) if lv in by]
            y = np.array([by[levels[i]] for i in lv_ok])
            lo, hi = np.array([tr_ci[(a, norm)][levels[i]] for i in lv_ok]).T
            fitted = norm == "fitted"
            label = (f"{tag['transfer']}: {ARMS[a]}, trained at 100% only" + ("" if a == "he" else f", {norm} normalization"))
            handles.append(ax.errorbar(
                x[lv_ok], y, yerr=[np.clip(y - lo, 0, None), np.clip(hi - y, 0, None)],
                color=COLOR[a], marker=MARKER[a], markerfacecolor=COLOR[a] if fitted else "white",
                linestyle="-" if fitted and a != "he" else "--", linewidth=2 if fitted else 1.5,
                markersize=6, capsize=3, alpha=1 if fitted else 0.8, label=label))
        style(ax, f"{tag['transfer']}. Trained once at 100%, tested at each level (no retraining)", lab)
        ax.set_ylim(0, 1)

        ax = axes[slot["gain"]]
        for a, by in gain.items():
            y = np.array([by[lv][0] for lv in levels if lv in by])
            lo = np.array([by[lv][1] for lv in levels if lv in by])
            hi = np.array([by[lv][2] for lv in levels if lv in by])
            xs = x[[i for i, lv in enumerate(levels) if lv in by]]
            handles.append(ax.errorbar(
                xs, y, yerr=[y - lo, hi - y], color=COLOR[a], marker=MARKER[a],
                linestyle="-", linewidth=2, markersize=6, capsize=3,
                label=f"{tag['gain']}: {ARMS[a]}, retrained minus trained at 100%"))
        ax.axhline(0, color="#9c9c9c", linewidth=1)
        style(ax, f"{tag['gain']}. Gain from retraining at each level", f"difference in {lab}")

    handles.sort(key=lambda h: h.get_label()[:2])   # legend in panel order
    fig.legend(handles, [h.get_label() for h in handles], frameon=False, fontsize=8,
               ncol=3, loc="upper left", bbox_to_anchor=(0.01, 0.0))
    paired = f"{tag['diff']} and {tag['gain']}" if four else tag["diff"]
    note = (f"Error bars: 95% bootstrap over {n_img} test crops, seeds {seeds} pooled; {paired} paired by crop. "
            + (f"{tag['transfer']}: trained at full signal, tested on thinned transcripts. "
               f"{tag['matched']}, {tag['diff']}: trained and tested at the same level."
               if four else "Test transcripts thinned to the same level as training."))
    fig.text(0.01, -0.12 if four else -0.2, note, fontsize=8, color=MUTED)
    fig.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"matched_levels_{metric}"
    fig.savefig(out_dir / f"{stem}.png", bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight")
    (out_dir / f"{stem}.json").write_text(json.dumps({
        "metric": metric, "levels": levels, "seeds": seeds, "n_crops": n_img,
        "trial_jsons": {f"{lv:g}": str(p) for lv, p in paths.items()},
        "score": {a: {f"{lv:g}": float(v) for lv, v in d.items()} for a, d in score.items()},
        "ci": {a: {f"{lv:g}": [float(u) for u in v] for lv, v in d.items()} for a, d in ci.items()},
        "combo_minus": {o: {f"{lv:g}": [float(u) for u in v] for lv, v in d.items()} for o, d in diff.items()},
        "trained_at_100": {a: {f"{lv:g}": float(v) for lv, v in d.items()} for a, d in mis.items()},
        "transfer": {f"{a}/{n}": {f"{lv:g}": [float(v), *map(float, tr_ci[(a, n)][lv])] for lv, v in d.items()}
                     for (a, n), d in tr.items()},
        "retraining_gain": {a: {f"{lv:g}": [float(u) for u in v] for lv, v in d.items()} for a, d in gain.items()},
    }, indent=2))
    print(f"\nwrote {out_dir / stem}.png, .pdf and .json")


if __name__ == "__main__":
    main()
