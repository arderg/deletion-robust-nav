"""Experiment 2 -- equal-budget comparison of augmentation methods.

Same base graph, same admissible candidate set C, same edge budget B for every method.
Budgets are fractions of the base edge count. Three dataset seeds per geometry.
"""
import sys
import time

import numpy as np

from common import base_graph, dataset, save
from drnav import augment
from drnav.core import Instance, add_edges, degree_stats, sole_witness_counts
from drnav.simulate import failures_after, load_weighted_criticality, padded, routing_load

FRACS = [0.05, 0.10, 0.20, 0.40]
CASES = [  # dataset, n, graph, candidate mode, run exact?
    ("two_clusters", 150, "nsg16", "all", True),
    ("bridge", 150, "knn8", "all", True),
    ("gauss16", 300, "nsg16", "knn", True),
    ("sift", 1000, "nsg16", "knn", True),
    ("sift", 1000, "hnsw8", "knn", False),
]


def evaluate(inst, adj, f, rng, n_del):
    D = inst.deficits(adj, f)
    A = padded(adj)
    xs = rng.choice(inst.n, n_del, replace=False)
    tf = tp = 0
    for x in xs:
        a, b = failures_after(inst.DT, adj, [int(x)], A=A)
        tf += a
        tp += b
    xa = int(sole_witness_counts(inst, adj).argmax())
    fa, pa = failures_after(inst.DT, adj, [xa], A=A)
    xw = int(load_weighted_criticality(inst, adj).argmax())
    fw, pw = failures_after(inst.DT, adj, [xw], A=A)
    return {"residual_deficit": int(D.sum()), "violating_pairs": int((D > 0).sum()),
            "fail_random_1del": tf / tp, "fail_attack_1del": fa / pa, "fail_load_attack_1del": fw / pw,
            **degree_stats(adj)}


def main(seeds=(0, 1, 2)):
    rows = []
    for ds, n, gname, mode, do_exact in CASES:
        for seed in seeds:
            X = dataset(ds, n, seed)
            inst = Instance(X)
            adj, _, label = base_graph(gname, X)
            E = sum(len(a) for a in adj)
            C = augment.candidates(inst, adj, mode, k=32)
            D0 = int(inst.deficits(adj, 1).sum())
            budgets = [max(1, int(round(fr * E))) for fr in FRACS]
            n_del = min(n, 40)
            base = evaluate(inst, adj, 1, np.random.default_rng(seed + 100), n_del)
            rows.append({"dataset": ds, "n": n, "graph": gname, "seed": seed, "method": "none",
                         "budget": 0, "frac": 0.0, "initial_deficit": D0, **base})
            W = routing_load(inst, adj)
            pv = None
            if do_exact:
                t0 = time.perf_counter()
                pv = augment.exact_per_vertex(inst, adj, 1, C, kmax=max(budgets))
                exact_prep = time.perf_counter() - t0
            for B, fr in zip(budgets, FRACS):
                rng = np.random.default_rng(seed * 1000 + B)
                defmask = inst.deficits(adj, 1).sum(1) > 0
                methods = {}
                t0 = time.perf_counter(); methods["random"] = (augment.random_edges(C, B, rng), time.perf_counter() - t0)
                t0 = time.perf_counter(); methods["nearest"] = (augment.nearest_rr(inst, C, B, rng), time.perf_counter() - t0)
                t0 = time.perf_counter(); methods["nearest_deficit"] = (augment.nearest_rr(inst, C, B, rng, only=defmask), time.perf_counter() - t0)
                methods["greedy"] = augment.greedy_capped(inst, adj, 1, C, B)
                methods["greedy_load"] = augment.greedy_capped(inst, adj, 1, C, B, weights=W)
                if pv is not None:
                    t0 = time.perf_counter()
                    _, ex = augment.exact_budgeted(pv, B)
                    methods["exact"] = (ex, time.perf_counter() - t0 + exact_prep)
                for m, (edges, secs) in methods.items():
                    aug = add_edges(adj, edges)
                    ev = evaluate(inst, aug, 1, np.random.default_rng(seed + 100), n_del)
                    rows.append({"dataset": ds, "n": n, "graph": gname, "seed": seed, "method": m,
                                 "budget": B, "frac": fr, "added": len(edges), "seconds": secs,
                                 "initial_deficit": D0, **ev})
                    print(f"{ds:12s} {gname:6s} s{seed} B={B:5d} ({fr:.2f}) {m:15s} "
                          f"resid={ev['residual_deficit'] / max(D0, 1):.3f} viol={ev['violating_pairs']:6d} "
                          f"rand={ev['fail_random_1del']:.4f} atk={ev['fail_attack_1del']:.4f} latk={ev['fail_load_attack_1del']:.4f} "
                          f"maxdeg={ev['max_deg']} t={secs:.1f}s", flush=True)
            save("exp2_budget.json", rows)


if __name__ == "__main__":
    main()
