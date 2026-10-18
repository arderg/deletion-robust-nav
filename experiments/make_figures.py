"""Figures + markdown tables from results/*.json (light theme, slide-ready PNGs)."""
import glob
import json
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from common import RESULTS  # noqa: E402

FIG = os.path.join(RESULTS, "figures")
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
METHOD_COLOR = {"random": SERIES[0], "nearest": SERIES[1], "nearest_deficit": SERIES[2],
                "greedy": SERIES[3], "greedy_load": SERIES[6], "exact": SERIES[5]}
METHOD_LABEL = {"random": "random", "nearest": "nearest (all sources)",
                "nearest_deficit": "nearest (deficit sources)", "greedy": "greedy capped-witness",
                "greedy_load": "greedy, load-weighted", "exact": "exact optimum of H"}

plt.rcParams.update({
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
    "axes.titlesize": 11, "axes.titleweight": "bold", "legend.frameon": False,
    "lines.linewidth": 2, "lines.markersize": 6,
})


def load(name):
    p = os.path.join(RESULTS, name)
    return json.load(open(p)) if os.path.exists(p) else None


def fig_problem_size(rows):
    graphs_ = ["knn8", "mrng16", "nsg16", "hnsw8"]
    labels = {"knn8": "8-NN", "mrng16": "MRNG-pruned", "nsg16": "Faiss NSG R=16", "hnsw8": "Faiss HNSW M=8 (L0)"}
    cases = list(dict.fromkeys((r["dataset"], r["n"]) for r in rows))
    x = np.arange(len(cases))
    w = 0.2
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for gi, g in enumerate(graphs_):
        vals = [next((100 * r["exact_min_add_f1"] / r["edges"] for r in rows
                      if (r["dataset"], r["n"]) == c and r["graph"] == g), np.nan) for c in cases]
        axes[0].bar(x + (gi - 1.5) * w, vals, w - 0.03, color=SERIES[gi], label=labels[g])
        vals = [next((100 * r["cert_f1"]["violating_frac"] for r in rows
                      if (r["dataset"], r["n"]) == c and r["graph"] == g), np.nan) for c in cases]
        axes[1].bar(x + (gi - 1.5) * w, vals, w - 0.03, color=SERIES[gi], label=labels[g])
    for ax in axes:
        ax.set_xticks(x, [f"{d}\nn={n}" for d, n in cases])
        ax.grid(axis="x", visible=False)
    axes[0].set_title("Oracle cost of full 1-deletion robustness")
    axes[0].set_ylabel("exact min. added edges (% of base edges)")
    axes[1].set_title("Source-target pairs violating the f=1 certificate")
    axes[1].set_ylabel("% of ordered pairs")
    axes[1].legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig1_problem_size.png"), dpi=160)
    plt.close(fig)


def agg(rows, key):
    """mean over seeds, keyed by (case, method, frac)."""
    d = defaultdict(list)
    for r in rows:
        d[(r["dataset"], r["n"], r["graph"], r["method"], r["frac"])].append(r[key])
    return {k: float(np.mean(v)) for k, v in d.items()}


def fig_budget(rows, key, ylabel, fname, title, normalise=False):
    cases = list(dict.fromkeys((r["dataset"], r["n"], r["graph"]) for r in rows))
    if normalise:
        for r in rows:
            r["_norm"] = r["residual_deficit"] / max(r["initial_deficit"], 1)
        key = "_norm"
    A = agg(rows, key)
    fig, axes = plt.subplots(1, len(cases), figsize=(3.4 * len(cases), 3.6), sharey=normalise)
    axes = np.atleast_1d(axes)
    for ax, (ds, n, g) in zip(axes, cases):
        base = A.get((ds, n, g, "none", 0.0))
        for m in METHOD_COLOR:
            pts = sorted((fr, v) for (d_, n_, g_, m_, fr), v in A.items() if (d_, n_, g_, m_) == (ds, n, g, m))
            if not pts:
                continue
            xs, ys = zip(*([(0.0, base)] + pts))
            ax.plot(np.array(xs) * 100, ys, marker="o", color=METHOD_COLOR[m], label=METHOD_LABEL[m])
        ax.set_title(f"{ds} n={n}, {g}", fontsize=10)
        ax.set_xlabel("added edges (% of base)")
    axes[0].set_ylabel(ylabel)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=6, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(title, fontweight="bold")
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(os.path.join(FIG, fname), dpi=160)
    plt.close(fig)


REF_STYLE = {"ref:logical": ("#8a8a8a", ":"), "ref:repair": ("#555555", "--"), "ref:rebuild": ("#222222", "-.")}


def retrieval_style(v):
    """Augmentation method -> its fig2 colour; budget 0.1 hollow / 0.25 filled; references in greys."""
    if v in REF_STYLE:
        c, ls = REF_STYLE[v]
        return dict(color=c, linestyle=ls, marker="s", markersize=5)
    if v == "none":
        return dict(color="#000000", linestyle="-", linewidth=2.5, marker="o")
    method, b = v.split("@")
    c = METHOD_COLOR[method]
    return dict(color=c, marker="o", markerfacecolor="white" if b == "0.1" else c,
                linestyle="-" if b == "0.25" else (0, (4, 2)))


def fig_retrieval(rows, tag="", L=32):
    r0 = rows[0]
    name = "SIFT10K" if "data" not in r0 or r0["data"] == "siftsmall" else f"{r0['data'].upper()} n={r0['n']:,}"
    for g in sorted({r["graph"] for r in rows}):
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
        for ax, kind in zip(axes, ["random", "attack"]):
            variants = list(dict.fromkeys(r["variant"] for r in rows if r["graph"] == g))
            for v in variants:
                pts = defaultdict(list)
                for r in rows:
                    if r["graph"] == g and r["variant"] == v and (r["deletion"] in (kind, "none")):
                        pts[r["del_frac"]].append(r[f"recall@{L}"])
                if len(pts) < 2:
                    continue
                xs = sorted(pts)
                ax.plot(np.array(xs) * 100, [np.mean(pts[x]) for x in xs], label=v, **retrieval_style(v))
            ax.set_title(f"{'random' if kind == 'random' else 'load-weighted attack'} deletions")
            ax.set_xlabel("deleted vertices (%)")
        axes[0].set_ylabel(f"recall@10 (beam L={L})")
        h, lab = axes[0].get_legend_handles_labels()
        fig.legend(h, lab, loc="lower center", ncol=5, fontsize=8, frameon=False)
        fig.suptitle(f"{name}, {g}: physical deletion, 100 held-out queries", fontweight="bold")
        fig.tight_layout(rect=(0, 0.12, 1, 1))
        fig.savefig(os.path.join(FIG, f"fig4_retrieval{tag}_{g}.png"), dpi=160)
        plt.close(fig)


def main():
    os.makedirs(FIG, exist_ok=True)
    r1, r2 = load("exp1_problem_size.json"), load("exp2_budget.json")
    if r1:
        fig_problem_size(r1)
    if r2:
        fig_budget(r2, None, "residual deficit / initial", "fig2_budget_deficit.png",
                   "Residual certificate deficit at equal edge budget (mean of 3 seeds)", normalise=True)
        fig_budget(r2, "fail_random_1del", "failing pairs after 1 random deletion", "fig3a_budget_random.png",
                   "Observed greedy-routing failures, random single deletion")
        fig_budget(r2, "fail_load_attack_1del", "failing pairs after worst-predicted deletion",
                   "fig3b_budget_attack.png", "Observed greedy-routing failures, load-weighted single-deletion attack")
    for f in sorted(glob.glob(os.path.join(RESULTS, "exp3_retrieval*.json"))):
        fig_retrieval(load(os.path.basename(f)), os.path.basename(f)[len("exp3_retrieval"):-len(".json")])


if __name__ == "__main__":
    main()
