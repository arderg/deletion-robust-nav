"""Scale table (report Table 3) straight from the exp11 result files: per rule, the mean over the
traces that have a run of total VACUUM time and recall@10 at ef 20 / 10. The first window (before
any VACUUM) and windows with no scored searches are left out.
usage: python scale_table.py <results dir> <out .tex>"""
import json
import os
import sys

import numpy as np

R, OUT = sys.argv[1], sys.argv[2]
FAMS = [("sift1m_td", "SIFT 1M+TD", (0, 1, 2)), ("osu480k", "osu! 480K", (0,))]
ROWS = [("stock", "Stock pgvector"), ("greator", "Greator"), ("payg25", "\\payg{} 25\\%"),
        ("payg25_rand", "\\quad random order"), ("cut", "Cut only")]


def run(fam, s, st):
    f = os.path.join(R, f"exp11_{fam}_s{s}_ef20_{st}.json")
    if not os.path.exists(f):
        return None
    rows = json.load(open(f))["rows"]
    w = [x for x in rows[1:] if x["eval"]["40"][0] > 0]
    return (sum(x["vacuum_s"] for x in rows), 100 * np.mean([x["eval"]["20"][0] for x in w]),
            100 * np.mean([x["eval"]["10"][0] for x in w]))


L = ["\\begin{tabular}{l" + "rrr" * len(FAMS) + "}", "\\toprule",
     " & " + " & ".join(f"\\multicolumn{{3}}{{c}}{{{n}}}" for _, n, _ in FAMS) + " \\\\",
     " ".join(f"\\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(len(FAMS))),
     "Rule & " + " & ".join("s & R@20 & R@10" for _ in FAMS) + " \\\\", "\\midrule"]
for st, name in ROWS:
    cells = []
    for fam, n, seeds in FAMS:
        rs = [r for s in seeds if (r := run(fam, s, st))]
        if len(rs) < len(seeds):
            cells += ["--"] * 3
            print(f"{n} {st}: {len(rs)}/{len(seeds)} runs, left out")
            continue
        m = np.mean(rs, axis=0)
        cells += [f"{m[0]:.0f}", f"{m[1]:.2f}", f"{m[2]:.2f}"]
        print(f"{n:11s} {st:12s} n={len(rs)} vacuum {m[0]:6.0f}s  R@20 {m[1]:.2f}  R@10 {m[2]:.2f}"
              + (f"  (per trace R@20 {', '.join(f'{r[1]:.2f}' for r in rs)})" if len(rs) > 1 else ""))
    L.append(name + " & " + " & ".join(cells) + " \\\\")
L += ["\\bottomrule", "\\end{tabular}"]
open(OUT, "w").write("\n".join(L) + "\n")
