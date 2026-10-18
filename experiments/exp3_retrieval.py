"""Experiment 3 -- does the structural certificate track retrieval quality?

Default: SIFT10K base (10,000 x 128), 100 held-out queries, exact top-10 recomputed
over the surviving subset. Larger runs: --data sift|glove|gist --n 100000 (ANN-Benchmarks
subsets, see common.vectors). Certificate and greedy objective use a SAMPLED target set
(|T| = 1000) -- it certifies only those (u, t) requirements.

Deletion is physical: a deleted vertex can be neither expanded nor returned.
References: logical deletion (tombstones kept for routing), local repair in the
style of FreshDiskANN's delete consolidation (our reimplementation, alpha=1.2), and
a full Faiss NSG rebuild on the survivors.
"""
import argparse
import time

import numpy as np

from common import base_graph, save, vectors
from drnav import augment, graphs
from drnav.core import Instance, add_edges, degree_stats, sole_witness_counts, sqdist
from drnav.simulate import beam_search, exact_knn, failures_after, padded

K = 10
LS = [32, 64]
DEL_FRACS = [0.01, 0.05, 0.10, 0.20]
BUDGET_FRACS = [0.10, 0.25]


def run_queries(X, adj, Q, gt, alive, routable, entry, L):
    rec, nd = 0.0, 0
    for q, g in zip(Q, gt):
        ids, c = beam_search(X, adj, q, entry, K, L, alive=alive, routable=routable)
        rec += len(set(ids) & set(g.tolist())) / K
        nd += c
    return rec / len(Q), nd / len(Q)


def repair(X, adj, deleted_mask, R, alpha=1.2):
    """For every survivor that pointed at a deleted vertex, merge in the deleted
    vertices' surviving out-neighbours and RobustPrune back to degree R."""
    out = []
    t0 = time.perf_counter()
    for u, nb in enumerate(adj):
        if deleted_mask[u] or not deleted_mask[nb].any():
            out.append(nb[~deleted_mask[nb]] if not deleted_mask[u] else np.zeros(0, np.int64))
            continue
        c = set(nb[~deleted_mask[nb]].tolist())
        for p in nb[deleted_mask[nb]]:
            c.update(v for v in adj[p].tolist() if not deleted_mask[v])
        out.append(graphs.robust_prune(X, u, list(c), alpha, R))
    return out, time.perf_counter() - t0


def entry_for(X, entry, alive):
    if alive[entry]:
        return entry
    ids = np.flatnonzero(alive)
    return int(ids[sqdist(X[entry:entry + 1], X[ids]).argmin()])


def mem_mb(adj, inst, C):
    """Memory of each component, as stored here (int64 ids, float64 distances)."""
    return {"mem_graph_mb": sum(a.nbytes for a in adj) / 2 ** 20,
            "mem_candidates_mb": sum(c.nbytes for c in C) / 2 ** 20,
            "mem_target_dists_mb": inst.DT.nbytes / 2 ** 20}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="siftsmall", choices=["siftsmall", "sift", "glove", "gist"])
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--targets", type=int, default=1000)
    ap.add_argument("--graphs", default="nsg32,hnsw16")
    args = ap.parse_args()
    X, Q = vectors(args.data, args.n)
    n = len(X)
    tag = "" if args.data == "siftsmall" else f"_{args.data}{n // 1000}k"
    print(f"data={args.data} n={n} dim={X.shape[1]} queries={len(Q)} |T|={args.targets}", flush=True)
    rng = np.random.default_rng(0)
    T = np.sort(rng.choice(n, args.targets, replace=False))
    inst = Instance(X, targets=T)
    route_T = T[rng.choice(len(T), 200, replace=False)]
    route_cols = inst.tpos[route_T]
    rows = []

    for gname in args.graphs.split(","):
        t0 = time.perf_counter()
        adj0, entry0, label = base_graph(gname, X)
        build_s = time.perf_counter() - t0
        R = max(len(a) for a in adj0)
        E = sum(len(a) for a in adj0)
        C = augment.candidates(inst, adj0, "knn", k=32, extra_2hop=False)
        D0 = inst.deficits(adj0, 1)
        defmask = D0.sum(1) > 0
        variants = {"none": (adj0, 0.0)}
        for bf in BUDGET_FRACS:
            B = int(bf * E)
            r2 = np.random.default_rng(int(bf * 100))
            t0 = time.perf_counter(); e = augment.random_edges(C, B, r2); variants[f"random@{bf}"] = (add_edges(adj0, e), time.perf_counter() - t0)
            t0 = time.perf_counter(); e = augment.nearest_rr(inst, C, B, r2, only=defmask); variants[f"nearest_deficit@{bf}"] = (add_edges(adj0, e), time.perf_counter() - t0)
            e, s = augment.greedy_capped(inst, adj0, 1, C, B); variants[f"greedy@{bf}"] = (add_edges(adj0, e), s)
        info = {}
        for vname, (adj, secs) in variants.items():
            Dv = inst.deficits(adj, 1)
            info[vname] = {"aug_seconds": secs, "sampled_violating_pairs": int((Dv > 0).sum()),
                           "sampled_residual_deficit": int(Dv.sum()), **degree_stats(adj),
                           **mem_mb(adj, inst, C), "crit": sole_witness_counts(inst, adj)}
            print(f"[{gname}] {vname:22s} viol={info[vname]['sampled_violating_pairs']:7d} "
                  f"deficit={info[vname]['sampled_residual_deficit']:7d} E={info[vname]['edges']} "
                  f"maxdeg={info[vname]['max_deg']} t={secs:.1f}s", flush=True)

        scenarios = [("none", 0.0, 0)]
        for p in DEL_FRACS:
            scenarios += [("random", p, 0), ("random", p, 1), ("attack", p, 0)]
        for kind, p, s in scenarios:
            m = int(round(p * n))
            for vname, (adj, _) in variants.items():
                if kind == "attack":   # adaptive: attacker sees the graph it attacks
                    dele = np.argsort(-info[vname]["crit"], kind="stable")[:m]
                else:
                    dele = np.random.default_rng(1000 + s).choice(n, m, replace=False) if m else np.zeros(0, int)
                alive = np.ones(n, bool)
                alive[dele] = False
                gt = exact_knn(X, alive, Q, K)
                ent = entry_for(X, entry0, alive)
                A = padded(adj)
                fails, pairs = failures_after(inst.DT[:, route_cols], adj, dele, targets=route_T, A=A)
                row = {"data": args.data, "n": n, "graph": gname, "variant": vname, "deletion": kind,
                       "del_frac": p, "del_seed": s,
                       "greedy_route_fail": fails / pairs,
                       **{k: v for k, v in info[vname].items() if k != "crit"}}
                for L in LS:
                    rec, nd = run_queries(X, adj, Q, gt, alive, alive, ent, L)
                    row[f"recall@{L}"], row[f"ndist@{L}"] = rec, nd
                rows.append(row)
                print(f"[{gname}] {kind:6s} p={p:.2f} s{s} {vname:22s} route_fail={row['greedy_route_fail']:.4f} "
                      + " ".join(f"R@L{L}={row[f'recall@{L}']:.3f}/{row[f'ndist@{L}']:.0f}" for L in LS), flush=True)
                if vname != "none":
                    continue
                # references on the same deletion set, base graph only
                ref = {"logical": (adj0, np.ones(n, bool), entry0, 0.0)}
                if m:
                    radj, rs = repair(X, adj0, ~alive, R)
                    ref["repair"] = (radj, alive, ent, rs)
                    ids = np.flatnonzero(alive)
                    t0 = time.perf_counter()
                    sub, sub_ep = graphs.faiss_nsg(X[ids], R) if gname.startswith("nsg") else graphs.faiss_hnsw0(X[ids], R // 2)
                    rb_s = time.perf_counter() - t0
                    full = [np.zeros(0, np.int64)] * n
                    for i, a in enumerate(sub):
                        full[ids[i]] = ids[a]
                    ref["rebuild"] = (full, alive, int(ids[sub_ep]), rb_s)
                for rname, (radj, routable, rent, rsec) in ref.items():
                    rr = {"data": args.data, "n": n, "graph": gname, "variant": f"ref:{rname}", "deletion": kind, "del_frac": p,
                          "del_seed": s, "ref_seconds": rsec, "base_build_seconds": build_s, **degree_stats(radj)}
                    for L in LS:
                        rec, nd = run_queries(X, radj, Q, gt, alive, routable, rent, L)
                        rr[f"recall@{L}"], rr[f"ndist@{L}"] = rec, nd
                    rows.append(rr)
                    print(f"[{gname}] {kind:6s} p={p:.2f} s{s} {'ref:' + rname:22s} t={rsec:.1f}s "
                          + " ".join(f"R@L{L}={rr[f'recall@{L}']:.3f}/{rr[f'ndist@{L}']:.0f}" for L in LS), flush=True)
            save(f"exp3_retrieval{tag}.json", rows)


if __name__ == "__main__":
    main()
