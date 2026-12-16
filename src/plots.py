"""step 19: figures for the report, from results/stress/*.json and per_query.npz.

recall_vs_latency.png  required plot: one curve per encoder x index (index setting swept)
shuffle.png            recall@10 before / after shuffling the query's words
length_buckets.png     recall@10 by query length: encoders, and lstm poolings
scaling.png            brute force vs hnsw from 10k to 538k questions

run from the repo root: python src/plots.py
"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from paths import RESULTS  # noqa: E402

STRESS = RESULTS.parent / "stress"
OUT = RESULTS.parent / "plots"

# fixed categorical order (validated default palette, light mode); colour follows the encoder
COLORS = {"bow": "#257de0", "rnn": "#f47230", "lstm": "#00b894", "gru": "#f2a600",
          "transformer": "#ee7fac", "last": "#ec4647", "mean": "#00b894", "max": "#6a4ce2"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
ENCODERS = ["bow", "rnn", "lstm", "gru", "transformer"]
BUCKETS = [(1, 5), (6, 8), (9, 11), (12, 15), (16, 20), (21, 40)]

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "lines.linewidth": 2, "lines.markersize": 5, "savefig.dpi": 200, "savefig.bbox": "tight",
})


def load(name):
    return json.loads((STRESS / f"{name}.json").read_text())


def recall_vs_latency():
    rows = load("curves")
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), sharey=True)
    for ax, (index, label, key) in zip(axes, [("hnsw", "HNSW (ef_search 16 → 256)", "ef_search"),
                                              ("faiss_ivf", "IVF (nprobe 1 → 64)", "nprobe"),
                                              ("lsh", "LSH (bits × tables)", None)]):
        for enc in ENCODERS:
            pts = [r for r in rows if r["encoder"] == enc and r["index"] == index]
            pts.sort(key=lambda r: r["latency_ms"])
            if not pts:
                continue
            ax.plot([r["latency_ms"] for r in pts], [r["recall"] for r in pts], "-o",
                    color=COLORS[enc], label=enc, markeredgecolor="white", markeredgewidth=0.8)
            brute = [r for r in rows if r["encoder"] == enc and r["index"] == "brute_force"]
            if brute:
                ax.plot(brute[0]["latency_ms"], brute[0]["recall"], marker="*", markersize=9,
                        color=COLORS[enc], markeredgecolor=INK, markeredgewidth=0.5, linestyle="none")
        ax.axvline(50, color=INK2, linestyle="--", linewidth=1)
        ax.text(50, 0.02, " 50 ms budget", color=INK2, fontsize=7, rotation=90, va="bottom")
        ax.set_xscale("log")
        ax.set_title(label, color=INK, fontsize=9)
        ax.set_xlabel("latency, ms (log)")  # short: three panels side by side
    axes[0].set_ylabel("recall@10 (test)")
    axes[0].set_ylim(0, 0.9)
    handles, labels = axes[0].get_legend_handles_labels()
    star = plt.Line2D([], [], marker="*", color=INK2, linestyle="none", markersize=9, label="brute force")
    fig.legend(handles + [star], labels + ["brute force (exact)"], loc="lower center", ncol=6,
               bbox_to_anchor=(0.5, -0.14))
    fig.savefig(OUT / "recall_vs_latency.png")
    plt.close(fig)


def shuffle():
    s = load("shuffle")
    names = ENCODERS
    fig, ax = plt.subplots(figsize=(5, 2.6))
    y = np.arange(len(names))
    for i, n in enumerate(names):
        a, b = s[n]["recall"], s[n]["shuffled"]
        ax.plot([b, a], [i, i], color=GRID, linewidth=4, solid_capstyle="round", zorder=1)
        ax.plot(a, i, "o", color=COLORS[n], markersize=7, zorder=2)
        ax.plot(b, i, "o", color="white", markeredgecolor=COLORS[n], markeredgewidth=2, markersize=7, zorder=2)
        ax.text(max(a, b) + 0.008, i, f"−{s[n]['drop']:.3f}" if s[n]["drop"] > 0.0005 else "±0.000",
                va="center", color=INK, fontsize=8)
    ax.set_yticks(y, names)
    ax.invert_yaxis()
    ax.set_xlabel("recall@10 (test): ● original order   ○ words shuffled")
    ax.set_xlim(min(s[n]["shuffled"] for n in names) - 0.03, max(s[n]["recall"] for n in names) + 0.05)
    fig.savefig(OUT / "shuffle.png")
    plt.close(fig)


def length_buckets():
    pq = np.load(STRESS / "per_query.npz")
    lengths = pq["lengths"]
    masks = [(lengths >= lo) & (lengths <= hi) for lo, hi in BUCKETS]
    ticks = [f"{lo}–{hi}\n(n={m.sum():,})" for (lo, hi), m in zip(BUCKETS, masks)]
    x = np.arange(len(BUCKETS))
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2), sharey=True)
    for ax, series, title in [(axes[0], [(e, e) for e in ENCODERS], "encoders (mean pooling)"),
                              (axes[1], [("lstm_last", "last"), ("lstm", "mean"), ("lstm_max", "max")],
                               "LSTM: last state vs mean vs max")]:
        for key, label in series:
            vals = [pq[key][m].mean() for m in masks]
            ax.plot(x, vals, "-o", color=COLORS[label], label=label, markeredgecolor="white", markeredgewidth=0.8)
        ax.set_xticks(x, ticks, fontsize=7)
        ax.set_xlabel("query length in tokens")
        ax.set_title(title, color=INK, fontsize=9)
        ax.legend(loc="lower left", fontsize=8, ncol=2)
    axes[0].set_ylabel("recall@10 (test)")
    fig.savefig(OUT / "length_buckets.png")
    plt.close(fig)


def scaling():
    rows = load("scaling")
    n = [r["n"] for r in rows]
    fig, axes = plt.subplots(1, 3, figsize=(10, 2.9))
    for ax, (bkey, hkey, title) in zip(axes, [("brute_ms", "hnsw_ms", "search latency per query, ms"),
                                              ("brute_build_s", "hnsw_build_s", "index build time, s"),
                                              ("brute_mb", "hnsw_mb", "index memory, MB")]):
        ax.plot(n, [r[bkey] for r in rows], "-o", color=COLORS["bow"], label="brute force")
        ax.plot(n, [r[hkey] for r in rows], "-o", color=COLORS["rnn"], label="HNSW")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(title, color=INK, fontsize=9)
        ax.set_xlabel("corpus size (questions)")
    axes[0].legend(fontsize=8)
    fig.savefig(OUT / "scaling.png")
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name, fn in [("shuffle", shuffle), ("per_query", length_buckets), ("scaling", scaling),
                     ("curves", recall_vs_latency)]:
        path = STRESS / (f"{name}.npz" if name == "per_query" else f"{name}.json")
        if path.exists():
            fn()
            print(f"saved {fn.__name__}.png")
        else:
            print(f"skip {fn.__name__}: {path} not there yet")


if __name__ == "__main__":
    main()
