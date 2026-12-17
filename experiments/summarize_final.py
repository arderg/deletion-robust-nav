"""Summaries for the final report: exp10b (simulated trace replays, seeds x datasets x traces) and
exp11 (real PostgreSQL trace replays). Writes results/final_summary.json and prints tables.

Equal-work recall: each run scores the eval searches at several L (exp10) / ef_search (exp11);
recall is interpolated (linear in log work) at a common work level per trace family, so a rule
cannot win by just keeping more links.
"""
import glob
import json
import os
import re
import sys
from collections import defaultdict

import numpy as np

RES = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", "results")
SIM = ["search", "cut", "borrow", "borrow_add", "greator", "cleann", "payg", "payg_rand", "payg_hot",
       "payg_hot_rand", "tomb"]
TAG = os.environ.get("SIMTAG", "_h64")   # exp10 output tag: _h64 = hub entry points (upper-layer stand-in)


def interp(points, x):
    """recall at work x from (work, recall) points, linear in log work; None if out of range."""
    p = sorted(points)
    w = np.log([a for a, _ in p])
    r = [b for _, b in p]
    lx = np.log(x)
    if lx < w[0] or lx > w[-1]:
        return None
    return float(np.interp(lx, w, r))


def sim_runs():
    runs = defaultdict(dict)   # (family, seed) -> strategy -> rows
    for f in glob.glob(os.path.join(RES, f"exp10_*_L16_*{TAG}.json")):
        m = re.match(r"exp10_(\w+?)_s(\d)_L16_(\w+?)" + re.escape(TAG) + r"\.json", os.path.basename(f))
        if not m or m.group(3) not in SIM:
            continue
        rows = json.load(open(f))
        if rows and "evalL" in rows[0]:
            runs[(m.group(1), int(m.group(2)))][m.group(3)] = rows
    return runs


def sim_table(runs):
    out = {}
    fams = sorted({f for f, _ in runs})
    for fam in fams:
        seeds = sorted(s for f, s in runs if f == fam)
        # common work level: the median over strategies of the L=16 work in seed runs
        per = defaultdict(lambda: defaultdict(list))
        for s in seeds:
            R = runs[(fam, s)]
            if "search" not in R:
                continue
            base = R["search"][-1]["repair"]
            n = len(R["search"])
            for st, rows in R.items():
                if len(rows) < n:          # still running
                    continue
                rows = rows[:n]
                m = lambda k: float(np.mean([r[k] for r in rows]))
                per[st]["trace"].append(m("recall_trace"))
                per[st]["uniform"].append(m("recall_uniform"))
                per[st]["dists"].append(m("query_dists"))
                per[st]["repair_x"].append(rows[-1]["repair"] / base)
                per[st]["read_repair_x"].append(rows[-1].get("read_repair", 0) / base)
                per[st]["read_writes"].append(rows[-1].get("read_writes", 0))
                per[st]["degree"].append(m("degree"))
                per[st]["worst_window"].append(min(r["recall_trace"] for r in rows[1:]))
                pts = defaultdict(list)
                for r in rows:
                    for L, (rec, d) in r["evalL"].items():
                        pts[int(L)].append((d, rec))
                curve = [(float(np.mean([d for d, _ in v])), float(np.mean([x for _, x in v]))) for L, v in sorted(pts.items())]
                per[st]["curve"].append(curve)
        if not per:
            continue
        ref = float(np.median([np.mean(per[st]["dists"]) for st in per if st != "tomb"]))
        for st in per:
            per[st]["eq_work"] = [interp(c, ref) for c in per[st]["curve"]]
        out[fam] = {"seeds": seeds, "n_seeds": {st: len(d["trace"]) for st, d in per.items()}, "work_ref": ref,
                    "rows": {st: {k: (v if k == "curve" else
                                      [float(np.mean([x for x in v if x is not None])) if any(x is not None for x in v) else None,
                                       float(np.std([x for x in v if x is not None])) if any(x is not None for x in v) else None])
                                  for k, v in d.items()} for st, d in per.items()}}
    return out


def print_sim(tab):
    for fam, t in tab.items():
        print(f"\n== sim {fam}  seeds {t['seeds']}  equal-work ref {t['work_ref']:.0f} dists/q")
        print(f"{'strategy':14s} {'trace':>12s} {'uniform':>12s} {'dists/q':>8s} {'eq-work rec':>12s} "
              f"{'repair x':>9s} {'read rep x':>10s} {'deg':>5s} {'worst':>6s}")
        for st in SIM:
            if st not in t["rows"]:
                continue
            r = t["rows"][st]
            f = lambda k, p=3: "   -   " if r[k][0] is None else f"{r[k][0]:.{p}f}±{r[k][1]:.{p}f}"
            print(f"{st:10s}{t['n_seeds'][st]:>3d}s {f('trace'):>12s} {f('uniform'):>12s} {r['dists'][0]:8.0f} {f('eq_work'):>12s} "
                  f"{r['repair_x'][0]:9.3f} {r['read_repair_x'][0]:10.3f} {r['degree'][0]:5.1f} {r['worst_window'][0]:6.3f}")


def pg_runs():
    runs = defaultdict(dict)
    for f in glob.glob(os.path.join(RES, "exp11_*_ef20_*.json")):
        m = re.match(r"exp11_(\w+?)_ef20_(\w+)\.json", os.path.basename(f))
        if not m or m.group(2).endswith("smoke"):
            continue
        d = json.load(open(f))
        if d["rows"]:
            runs[m.group(1)][m.group(2)] = d
    return runs


def pg_table(runs):
    out = {}
    for tr, R in sorted(runs.items()):
        n = max(len(d["rows"]) for d in R.values())
        tab = {}
        for st, d in R.items():
            if len(d["rows"]) < n:         # still running
                continue
            rows = d["rows"][:n]
            m = lambda k: float(np.mean([r[k] for r in rows]))
            ev = defaultdict(list)
            for r in rows:
                for e, (rec, ms) in r["eval"].items():
                    ev[int(e)].append((rec, ms))
            tab[st] = {"vacuum_s": float(sum(r["vacuum_s"] for r in rows)), "recall": m("recall_trace"),
                       "ms_q": m("ms_per_query"), "p95": m("ms_p95"),
                       "eval": {e: [float(np.mean([a for a, _ in v])), float(np.mean([b for _, b in v]))] for e, v in sorted(ev.items())},
                       "index_mb": rows[-1]["index_bytes"] / 2 ** 20, "table_mb": rows[-1]["table_bytes"] / 2 ** 20,
                       "worst": min(r["recall_trace"] for r in rows), "n_vacuum": n, "build_s": d["build_s"]}
        out[tr] = tab
    return out


def print_pg(tab):
    for tr, T in tab.items():
        base = T.get("stock", {}).get("vacuum_s") or 1
        print(f"\n== PostgreSQL {tr}  ({next(iter(T.values()))['n_vacuum']} VACUUMs)")
        print(f"{'strategy':16s} {'VACUUM s':>9s} {'x stock':>8s} {'rec ef20':>8s} {'worst':>6s} "
              + " ".join(f"{'ef' + str(e):>6s}" for e in next(iter(T.values()))["eval"]) + f" {'ms/q':>6s} {'p95':>6s} {'idx MB':>7s}")
        for st, r in sorted(T.items(), key=lambda kv: -kv[1]["vacuum_s"]):
            print(f"{st:16s} {r['vacuum_s']:9.1f} {r['vacuum_s'] / base:8.3f} {r['recall']:8.4f} {r['worst']:6.3f} "
                  + " ".join(f"{v[0]:6.4f}" for v in r["eval"].values())
                  + f" {r['ms_q']:6.3f} {r['p95']:6.3f} {r['index_mb']:7.1f}")


if __name__ == "__main__":
    s = sim_table(sim_runs())
    print_sim(s)
    p = pg_table(pg_runs())
    print_pg(p)
    with open(os.path.join(RES, "final_summary.json"), "w") as fh:
        json.dump({"sim": s, "pg": p}, fh, indent=1)
