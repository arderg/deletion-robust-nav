"""LaTeX tables for the final report from results/final_summary.json.

table_pg.tex   real PostgreSQL: VACUUM time vs stock and recall@10 at ef 10/20/40, per trace
table_sim.tex  simulation: traffic-ranked vs random order at the same budget (+ baselines)
"""
import json
import os
import sys

RES = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", "results")
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(RES, "tables")
os.makedirs(OUT, exist_ok=True)
S = json.load(open(os.path.join(RES, "final_summary.json")))

PG_FAMS = [("osu50k", "osu!"), ("osu50k_td", "osu!+TD"), ("sift50k", "SIFT"), ("sift50k_td", "SIFT+TD")]
PG_ROWS = [("stock", "Stock pgvector"), ("payg25_stock", "Stock repair, hottest 25\\%"),
           ("fresh", "FreshDiskANN"), ("greator", "Greator"), ("payg25", "\\payg{} 25\\%"),
           ("payg25_rand", "\\quad same, random order"), ("payg10", "\\payg{} 10\\%"),
           ("cut", "Cut only"), ("tomb", "Tombstones (no VACUUM)")]


def pg_cells(base, st):
    """per-seed (time ratio vs stock, recall@ef20, eval dict) for a trace family"""
    pg = S["pg"]
    out = []
    for k in range(3):
        T = pg.get(f"{base}_s{k}", {})
        if st in T and "stock" in T:
            out.append((T[st]["vacuum_s"] / T["stock"]["vacuum_s"], T[st]["recall"], T[st]["eval"]))
    return out


def pg_table():
    fams = [(f, n) for f, n in PG_FAMS if pg_cells(f, "stock")]
    L = ["\\begin{tabular}{l" + "rr" * len(fams) + "}", "\\toprule",
         " & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{n}}}" for _, n in fams) + " \\\\",
         " ".join(f"\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(fams))),
         "Rule & " + " & ".join("time & R@20" for _ in fams) + " \\\\", "\\midrule"]
    seeds = {}
    for st, name in PG_ROWS:
        cells = []
        for f, _ in fams:
            c = pg_cells(f, st)
            seeds[(f, st)] = len(c)
            if not c:
                cells += ["--", "--"]
                continue
            x = sum(a for a, _, _ in c) / len(c)
            r = sum(b for _, b, _ in c) / len(c)
            cells += ["--" if st == "tomb" else (f"{x:.2f}" if x < 0.995 else "1"), f"{100 * r:.2f}"]
        if any(c != "--" for c in cells):
            L.append(name + " & " + " & ".join(cells) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(OUT, "table_pg.tex"), "w").write("\n".join(L) + "\n")
    print("PG seeds per cell:", {k: v for k, v in seeds.items() if v != 3})
    # means over traces and seeds, for the text
    for st, name in PG_ROWS:
        c = [x for f, _ in fams for x in pg_cells(f, st)]
        if c:
            ev = {e: 100 * sum(x[2][e][0] for x in c) / len(c) for e in ("10", "20", "40", "80")}
            print(f"{st:14s} n={len(c):2d} time x{sum(a for a, _, _ in c) / len(c):.3f} "
                  + " ".join(f"ef{e}={v:.2f}" for e, v in ev.items()))


SIM_FAMS = [("osu50k", "osu!"), ("osu50k_td", "osu!+TD"), ("sift50k", "SIFT"), ("sift50k_td", "SIFT+TD")]
SIM_ROWS = [("search", "Stock (search)"), ("greator", "Greator"), ("borrow_add", "Borrow, add-only"),
            ("cleann", "CleANN (repair on read)"), ("payg_hot", "\\payg{} 10\\%"),
            ("payg_hot_rand", "\\quad same, random order"), ("cut", "Cut only")]


def sim_table():
    sim = S["sim"]
    fams = [(f, n) for f, n in SIM_FAMS if f in sim]
    L = ["\\begin{tabular}{l" + "rr" * len(fams) + "}", "\\toprule",
         " & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{n}}}" for _, n in fams) + " \\\\",
         " ".join(f"\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(fams))),
         "Rule & " + " & ".join("worst & eq.w." for _ in fams) + " \\\\", "\\midrule"]
    for st, name in SIM_ROWS:
        cells = []
        for f, _ in fams:
            R = sim[f]["rows"]
            if st not in R:
                cells += ["--", "--"]
                continue
            w = R[st]["worst_window"][0]
            e = R[st]["eq_work"][0]
            cells += [f"{100 * w:.1f}", "--" if e is None else f"{100 * e:.1f}"]
        L.append(name + " & " + " & ".join(cells) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(OUT, "table_sim.tex"), "w").write("\n".join(L) + "\n")
    for f, n in fams:
        print(f, "seeds", sim[f]["n_seeds"])


SCALE = [("sift1m_td_s0", "SIFT 1M+TD"), ("osu480k_s0", "osu! 480K")]
SCALE_ROWS = [("stock", "Stock pgvector"), ("payg25_stock", "Stock, hottest 25\\%"), ("fresh", "FreshDiskANN"),
              ("greator", "Greator"), ("payg25", "\\payg{} 25\\%"), ("payg25_rand", "\\quad random order"),
              ("cut", "Cut only")]


def scale_table():
    pg = S["pg"]
    fams = [(f, n) for f, n in SCALE if "stock" in pg.get(f, {})]
    if not fams:
        return
    L = ["\\begin{tabular}{l" + "rrr" * len(fams) + "}", "\\toprule",
         " & " + " & ".join(f"\\multicolumn{{3}}{{c}}{{{n}}}" for _, n in fams) + " \\\\",
         " ".join(f"\\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(len(fams))),
         "Rule & " + " & ".join("s & R@20 & R@10" for _ in fams) + " \\\\", "\\midrule"]
    for st, name in SCALE_ROWS:
        cells = []
        for f, _ in fams:
            T = pg[f]
            if st not in T:
                cells += ["--"] * 3
                continue
            cells += [f"{T[st]['vacuum_s']:.0f}", f"{100 * T[st]['eval']['20'][0]:.2f}", f"{100 * T[st]['eval']['10'][0]:.2f}"]
        if any(c != "--" for c in cells):
            L.append(name + " & " + " & ".join(cells) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(OUT, "table_scale.tex"), "w").write("\n".join(L) + "\n")
    for f, n in fams:
        T = pg[f]
        print(n, {st: (round(T[st]["vacuum_s"]), round(T[st]["vacuum_s"] / T["stock"]["vacuum_s"], 3),
                       round(100 * T[st]["eval"]["20"][0], 2), round(100 * T[st]["eval"]["10"][0], 2)) for st, _ in SCALE_ROWS if st in T})


if __name__ == "__main__":
    pg_table()
    sim_table()
    scale_table()
    print("tables in", OUT)
