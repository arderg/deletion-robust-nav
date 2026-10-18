"""Experiment 5 -- feasibility of certificate-guided (lazy) repair.

After a physical deletion batch, every survivor drops its dead out-edges. Strategies then
differ only in WHICH touched survivors (>= 1 deleted out-neighbour) get repaired; the
repair itself is the same FreshDiskANN-style merge + RobustPrune (alpha=1.2, degree R):
  none       repair nobody
  full       repair every touched survivor (pgvector VACUUM / FreshDiskANN scope)
  cert@|T|   repair survivors newly stuck for some sampled surviving target (|T| = 1000, 100)
  local      repair u if some deleted neighbour x has no surviving neighbour v of u with
             d(v,x) < d(u,x) -- the deleted vertices themselves are the targets (O(deg) test)
  random@cert, random@local   same number of repairs as cert@1000 / local, chosen at random
Pass: a selective strategy keeps recall within ~0.005 of `full` with clearly fewer repairs,
and beats its random control.
"""
import argparse
import time

import numpy as np

from common import base_graph, save, vectors
from drnav import graphs
from drnav.core import Instance, sole_witness_counts, sqdist
from drnav.simulate import exact_knn
from exp3_retrieval import entry_for, run_queries

LS = [32, 64]
SCENARIOS = [("random", 0.01), ("random", 0.05), ("random", 0.10), ("attack", 0.05), ("attack", 0.10)]


def repaired(X, adj, alive, R, which, alpha=1.2):
    out = [nb[alive[nb]] if alive[u] else np.zeros(0, np.int64) for u, nb in enumerate(adj)]
    for u in np.flatnonzero(which):
        nb = adj[u]
        c = set(nb[alive[nb]].tolist())
        for p in nb[~alive[nb]]:
            c.update(v for v in adj[p].tolist() if alive[v])
        out[u] = graphs.robust_prune(X, u, list(c), alpha, R)
    return out


def stuck(inst, adj, alive, touched, D0, cols):
    """Touched survivors with a sampled surviving target newly lacking any improving neighbour."""
    out = np.zeros(len(adj), bool)
    for u in np.flatnonzero(touched):
        nb = adj[u][alive[adj[u]]]
        out[u] = ((inst.deficit_row(u, nb, 1) > 0) & ~D0[u] & cols).any()
    return out


def local_test(X, adj, alive, touched):
    """u fails if a deleted neighbour x has no surviving neighbour of u strictly closer to x."""
    out = np.zeros(len(adj), bool)
    for u in np.flatnonzero(touched):
        nb = adj[u]
        dead, live = nb[~alive[nb]], nb[alive[nb]]
        if len(live) == 0:
            out[u] = True
            continue
        du = sqdist(X[u:u + 1], X[dead])[0]
        dv = sqdist(X[live], X[dead])
        out[u] = bool(((dv < du[None, :]).sum(0) == 0).any())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="sift", choices=["siftsmall", "sift", "glove", "gist"])
    ap.add_argument("--n", type=int, default=100000)
    ap.add_argument("--graphs", default="hnsw16,nsg32")
    args = ap.parse_args()
    X, Q = vectors(args.data, args.n)
    n = len(X)
    tag = "" if args.data == "siftsmall" else f"_{args.data}{n // 1000}k"
    rng = np.random.default_rng(0)
    T = np.sort(rng.choice(n, 1000, replace=False))
    insts = {1000: Instance(X, targets=T), 100: Instance(X, targets=np.sort(rng.choice(T, 100, replace=False)))}
    rows = []
    for gname in args.graphs.split(","):
        adj, entry0, _ = base_graph(gname, X)
        R = max(len(a) for a in adj)
        D0 = {k: inst.deficits(adj, 0) > 0 for k, inst in insts.items()}
        crit = sole_witness_counts(insts[1000], adj)
        for kind, p in SCENARIOS:
            m = int(round(p * n))
            dele = (np.argsort(-crit, kind="stable")[:m] if kind == "attack"
                    else np.random.default_rng(1000).choice(n, m, replace=False))
            alive = np.ones(n, bool)
            alive[dele] = False
            gt = exact_knn(X, alive, Q, 10)
            ent = entry_for(X, entry0, alive)
            touched = np.array([alive[u] and not alive[adj[u]].all() for u in range(n)])
            sel, test_s = {"none": np.zeros(n, bool), "full": touched}, {}
            for k, inst in insts.items():
                t0 = time.perf_counter()
                sel[f"cert@{k}"] = stuck(inst, adj, alive, touched, D0[k], alive[inst.targets])
                test_s[f"cert@{k}"] = time.perf_counter() - t0
            t0 = time.perf_counter()
            sel["local"] = local_test(X, adj, alive, touched)
            test_s["local"] = time.perf_counter() - t0
            r2 = np.random.default_rng(7)
            for src in ["cert@1000", "local"]:
                pick = np.zeros(n, bool)
                pick[r2.choice(np.flatnonzero(touched), int(sel[src].sum()), replace=False)] = True
                sel[f"random@{src}"] = pick
            for sname, which in sel.items():
                t0 = time.perf_counter()
                radj = repaired(X, adj, alive, R, which)
                rep_s = time.perf_counter() - t0
                row = {"data": args.data, "n": n, "graph": gname, "deletion": kind, "del_frac": p,
                       "strategy": sname, "touched": int(touched.sum()), "repairs": int(which.sum()),
                       "repair_frac_of_touched": which.sum() / max(1, touched.sum()),
                       "test_seconds": test_s.get(sname, 0.0), "repair_seconds": rep_s}
                for L in LS:
                    rec, nd = run_queries(X, radj, Q, gt, alive, alive, ent, L)
                    row[f"recall@{L}"], row[f"ndist@{L}"] = rec, nd
                rows.append(row)
                print(f"[{gname}] {kind:6s} p={p:.2f} {sname:17s} repairs={row['repairs']:6d} "
                      f"({row['repair_frac_of_touched']:.2f} of touched) "
                      + " ".join(f"R@L{L}={row[f'recall@{L}']:.3f}" for L in LS)
                      + f" test={row['test_seconds']:.0f}s", flush=True)
            save(f"exp5_lazy_repair{tag}.json", rows)


if __name__ == "__main__":
    main()
