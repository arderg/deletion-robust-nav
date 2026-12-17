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

PG_FAMS = [("osu50k_s0", "osu!"), ("osu50k_td_s0", "osu!+TD"), ("sift50k_s0", "SIFT"), ("sift50k_td_s0", "SIFT+TD")]
PG_ROWS = [("stock", "Stock pgvector"), ("payg25_stock", "Stock repair, hottest 25\\%"),
           ("fresh", "FreshDiskANN"), ("greator", "Greator"), ("payg25", "\\payg{} 25\\%"),
           ("payg25_rand", "\\quad same, random order"), ("payg10", "\\payg{} 10\\%"),
           ("cut", "Cut only"), ("tomb", "Tombstones (no VACUUM)")]


def pg_table():
    pg = S["pg"]
    fams = [(f, n) for f, n in PG_FAMS if f in pg]
    L = ["\\begin{tabular}{l" + "rr" * len(fams) + "}", "\\toprule",
         " & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{n}}}" for _, n in fams) + " \\\\",
         " ".join(f"\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(fams))),
         "Rule & " + " & ".join("time & R@ef20" for _ in fams) + " \\\\", "\\midrule"]
    for st, name in PG_ROWS:
        if not any(st in pg[f] for f, _ in fams):
            continue
        cells = []
        for f, _ in fams:
            T = pg[f]
            if st not in T:
                cells += ["--", "--"]
                continue
            x = T[st]["vacuum_s"] / T["stock"]["vacuum_s"]
            cells += ["--" if st == "tomb" else (f"{x:.2f}" if x < 0.995 else "1"), f"{100 * T[st]['recall']:.2f}"]
        L.append(name + " & " + " & ".join(cells) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(OUT, "table_pg.tex"), "w").write("\n".join(L) + "\n")
    # ef-sweep means over traces, for the text
    for st, name in PG_ROWS:
        v = [pg[f][st]["eval"] for f, _ in fams if st in pg[f]]
        if v:
            print(f"{st:14s}", " ".join(f"ef{e}={100 * sum(x[e][0] for x in v) / len(v):.2f}" for e in ("10", "20", "40", "80")),
                  f"n={len(v)}")


SIM_FAMS = [("osu50k", "osu!"), ("osu50k_td", "osu!+TD"), ("sift50k", "SIFT"), ("sift50k_td", "SIFT+TD")]
SIM_ROWS = [("search", "Stock (search)"), ("greator", "Greator"), ("borrow_add", "Borrow, add-only"),
            ("cleann", "CleANN (repair on read)"), ("payg_hot", "\\payg{} 10\\%"),
            ("payg_hot_rand", "\\quad same, random order"), ("cut", "Cut only"), ("tomb", "Tombstones")]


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


if __name__ == "__main__":
    pg_table()
    sim_table()
    print("tables in", OUT)
