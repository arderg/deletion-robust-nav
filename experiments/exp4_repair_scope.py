"""Experiment 4 -- how much of the graph does delete-repair touch, and how much is broken?

pgvector's HNSW VACUUM (RepairGraph in src/hnswvacuum.c) re-runs a neighbour search for
every live element that has a deleted neighbour; FreshDiskANN-style consolidation also
visits every such vertex. For each deletion set this reports
  * touched: survivors with >= 1 deleted out-neighbour (what those repairs process);
  * broken:  survivors that, after deletion, have a sampled surviving target with no
             direct edge and no improving surviving neighbour although they had one
             before (strict greedy routing newly stuck at the first step).
`broken` is the headroom for certificate-guided lazy repair. Sampled targets |T|=1000.
"""
import argparse
import time

import numpy as np

from common import base_graph, save, vectors
from drnav import augment
from drnav.core import Instance, add_edges, sole_witness_counts

DEL_FRACS = [0.01, 0.05, 0.10, 0.20]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="sift", choices=["siftsmall", "sift", "glove", "gist"])
    ap.add_argument("--n", type=int, default=100000)
    ap.add_argument("--targets", type=int, default=1000)
    ap.add_argument("--graphs", default="hnsw16,nsg32")
    args = ap.parse_args()
    X, _ = vectors(args.data, args.n)
    n = len(X)
    tag = "" if args.data == "siftsmall" else f"_{args.data}{n // 1000}k"
    rng = np.random.default_rng(0)
    T = np.sort(rng.choice(n, args.targets, replace=False))
    inst = Instance(X, targets=T)
    rows = []
    for gname in args.graphs.split(","):
        adj0, _, _ = base_graph(gname, X)
        E = sum(len(a) for a in adj0)
        C = augment.candidates(inst, adj0, "knn", k=32, extra_2hop=False)
        B = int(0.10 * E)
        variants = {"none": adj0,
                    "random@0.1": add_edges(adj0, augment.random_edges(C, B, np.random.default_rng(10))),
                    "greedy@0.1": add_edges(adj0, augment.greedy_capped(inst, adj0, 1, C, B)[0])}
        for vname, adj in variants.items():
            D0 = inst.deficits(adj, 0) > 0
            crit = sole_witness_counts(inst, adj)
            for kind in ["random", "attack"]:
                for p in DEL_FRACS:
                    t0 = time.perf_counter()
                    m = int(round(p * n))
                    dele = (np.argsort(-crit, kind="stable")[:m] if kind == "attack"
                            else np.random.default_rng(1000).choice(n, m, replace=False))
                    alive = np.ones(n, bool)
                    alive[dele] = False
                    touched = np.array([alive[u] and not alive[adj[u]].all() for u in range(n)])
                    cols = alive[T]
                    broken = np.zeros(n, bool)
                    bpairs = 0
                    for u in np.flatnonzero(touched):
                        nb = adj[u][alive[adj[u]]]
                        d = inst.deficit_row(u, nb, 1) > 0
                        newly = d & ~D0[u] & cols
                        broken[u] = newly.any()
                        bpairs += int(newly.sum())
                    surv = int(alive.sum())
                    row = {"data": args.data, "n": n, "graph": gname, "variant": vname, "edges": sum(len(a) for a in adj),
                           "deletion": kind, "del_frac": p, "survivors": surv,
                           "touched": int(touched.sum()), "broken": int(broken.sum()),
                           "broken_pairs": bpairs, "broken_pairs_frac": bpairs / (surv * cols.sum()),
                           "touched_frac": touched.sum() / surv, "broken_frac": broken.sum() / surv,
                           "seconds": time.perf_counter() - t0}
                    rows.append(row)
                    print(f"[{gname}] {vname:11s} {kind:6s} p={p:.2f} touched={row['touched_frac']:.3f} "
                          f"broken={row['broken_frac']:.4f} pairs={row['broken_pairs_frac']:.5f} [{row['seconds']:.0f}s]", flush=True)
            save(f"exp4_repair_scope{tag}.json", rows)


if __name__ == "__main__":
    main()
