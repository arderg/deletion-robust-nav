"""Figures for the final report and talk, from results/final_summary.json (summarize_final.py).

fig_pg_cost_quality.png   real PostgreSQL: total VACUUM time vs recall, one panel per trace
fig_sim_equal_work.png    simulation: recall vs distance computations per query (L sweep)
fig_sim_control.png       simulation: traffic-ranked vs random order at the same budget
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RES = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", "results")
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(RES, "figures")
os.makedirs(OUT, exist_ok=True)
S = json.load(open(os.path.join(RES, "final_summary.json")))

INK, BODY, MUTED, GRID, PAPER = "#14213D", "#4A5568", "#8A94A6", "#E2DED3", "#FFFFFF"
# validated default categorical palette, fixed order (dataviz references/palette.md)
SLOT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": BODY,
                     "xtick.color": BODY, "ytick.color": BODY, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "figure.facecolor": PAPER,
                     "axes.facecolor": PAPER, "savefig.dpi": 220, "savefig.bbox": "tight"})

FAM = {"osu50k": "osu! 50K, steady", "osu50k_td": "osu! 50K, takedowns", "sift50k": "SIFT 50K, steady",
       "sift50k_td": "SIFT 50K, takedowns"}
NAME = {"search": "stock (search)", "stock": "stock", "cut": "cut", "borrow": "borrow", "borrow_add": "borrow add-only",
        "greator": "Greator", "fresh": "FreshDiskANN", "cleann": "CleANN", "payg": "payg (ledger notes)",
        "payg_hot": "pay-as-you-go", "payg_rand": "payg, random", "payg_hot_rand": "random order", "tomb": "tombstones",
        "local": "local+back-links"}


def label(st):
    if st in NAME:
        return NAME[st]
    return st.replace("payg", "payg ").replace("_", " ")


def fig_pg():
    """real PG, mean over the 4 50K traces x 3 seeds: VACUUM time relative to stock vs recall@10 at ef 20 and 40"""
    pg = S.get("pg", {})
    show = [("stock", "stock pgvector", INK, (-6, -3)), ("payg25_stock", "stock repair,\nhottest 25%", INK, (6, -14)),
            ("fresh", "FreshDiskANN", INK, (4, 5)), ("greator", "Greator", INK, (-5, 5)),
            ("payg25", "pay-as-you-go 25%", SLOT[0], (-6, -11)), ("payg25_rand", "random order", MUTED, (6, -3)),
            ("cut", "cut only", INK, (6, -3))]
    fig, axs = plt.subplots(1, 2, figsize=(6.8, 2.6))
    for ax, ef in zip(axs, ("20", "40")):
        for st, lab, c, off in show:
            xs, ys = [], []
            for base in ("osu50k", "osu50k_td", "sift50k", "sift50k_td"):
                for k in range(3):
                    T = pg.get(f"{base}_s{k}", {})
                    if st in T and "stock" in T:
                        xs.append(T[st]["vacuum_s"] / T["stock"]["vacuum_s"])
                        ys.append(100 * T[st]["eval"][ef][0])
            if not xs:
                continue
            x, y = sum(xs) / len(xs), sum(ys) / len(ys)
            ax.scatter(x, y, s=34 if st == "payg25" else 22, color=c, zorder=3, edgecolor="white", linewidth=0.8)
            ax.annotate(lab, (x, y), xytext=off, textcoords="offset points", fontsize=6.5, color=BODY,
                        ha="right" if off[0] < 0 else "left")
        ax.set_xscale("log")
        ax.set_xlim(0.02, 2.5)
        ax.set_title(f"ef_search {ef}", fontsize=9, color=INK, loc="left")
        ax.set_xlabel("VACUUM time relative to stock (log)")
    axs[0].set_ylabel("recall@10 (%)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_pg_cost_quality.png"))
    plt.close(fig)


def fig_sim_curves():
    sim = S.get("sim", {})
    fams = [f for f in ["osu50k", "osu50k_td", "sift50k", "sift50k_td"] if f in sim]
    if not fams:
        return
    show = ["payg_hot", "search", "greator", "borrow_add", "cut", "cleann"]
    fig, axs = plt.subplots(1, len(fams), figsize=(3.0 * len(fams), 2.8), squeeze=False)
    for ax, f in zip(axs.flat, fams):
        R = sim[f]["rows"]
        for i, st in enumerate(show):
            if st not in R or not R[st]["curve"]:
                continue
            cs = R[st]["curve"]
            # mean curve over seeds (same L grid)
            k = min(len(c) for c in cs)
            xs = [sum(c[j][0] for c in cs) / len(cs) for j in range(k)]
            ys = [sum(c[j][1] for c in cs) / len(cs) for j in range(k)]
            ax.plot(xs, ys, color=SLOT[i], lw=2 if st == "payg_hot" else 1.4, marker="o", ms=3, zorder=3 if i == 0 else 2,
                    label=label(st))
        ax.axvline(sim[f]["work_ref"], color=MUTED, lw=0.8, ls=":")
        ax.set_xscale("log")
        ax.set_title(FAM[f] + f"  ({len(sim[f]['seeds'])} seeds)", fontsize=9, color=INK, loc="left")
        ax.set_xlabel("distance computations per query (log)")
    axs.flat[0].set_ylabel("recall@10 of trace searches")
    h, lab, seen = [], [], set()
    for ax in axs.flat:
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in seen:
                seen.add(ll)
                h.append(hh)
                lab.append(ll)
    fig.legend(h, lab, loc="lower center", ncol=len(lab), frameon=False, bbox_to_anchor=(0.5, -0.06), fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_sim_equal_work.png"))
    plt.close(fig)


def fig_sim_control():
    """worst-window recall: traffic-ranked vs random order at the same budget, with references"""
    sim = S.get("sim", {})
    fams = [f for f in ["osu50k", "osu50k_td", "sift50k", "sift50k_td"] if f in sim]
    bars = [("payg_hot", "pay-as-you-go (traffic-ranked)", SLOT[0]), ("payg_hot_rand", "same budget, random order", MUTED),
            ("greator", "Greator", SLOT[2]), ("search", "stock (search)", INK)]
    if not fams:
        return
    fig, ax = plt.subplots(figsize=(6.6, 2.6))
    w = 0.2
    lo = 1.0
    for j, f in enumerate(fams):
        R = sim[f]["rows"]
        for m, (st, lab, c) in enumerate(bars):
            if st not in R:
                continue
            v, e = R[st]["worst_window"]
            lo = min(lo, v - e)
            ax.bar(j + (m - 1.5) * w, v, w * 0.9, color=c, yerr=e, ecolor=BODY, capsize=1.5, label=lab if j == 0 else None)
    ax.set_xticks(range(len(fams)))
    ax.set_xticklabels([FAM[f] for f in fams])
    ax.set_ylim(max(0.0, lo - 0.03), None)
    ax.set_ylabel("recall@10, worst window")
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, fontsize=7.5, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_sim_control.png"))
    plt.close(fig)


if __name__ == "__main__":
    fig_pg()
    fig_sim_curves()
    fig_sim_control()
    print("figures in", OUT)
