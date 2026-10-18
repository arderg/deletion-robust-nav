"""Exhaustive verification of the local characterization on tiny random instances.

Run:  python -m pytest tests  (or)  python tests/test_certificate.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from drnav import augment, graphs                      # noqa: E402
from drnav.core import Instance, add_edges, clean_adj, sqdist   # noqa: E402
from drnav.simulate import exhaustive_check, single_deletion_failure_table  # noqa: E402


def random_instance(rng, n, d, p):
    X = rng.normal(size=(n, d))
    adj = [np.flatnonzero(rng.random(n) < p) for _ in range(n)]
    return X, clean_adj(adj, n)


def test_iff_random(trials=400, seed=0):
    """certificate(f) == 0  <=>  no greedy failure under any <= f deletions."""
    rng = np.random.default_rng(seed)
    agree = {1: [0, 0], 2: [0, 0]}
    for i in range(trials):
        n = int(rng.integers(5, 10))
        f = 1 if i % 4 else 2
        X, adj = random_instance(rng, n, int(rng.integers(1, 4)), float(rng.uniform(0.3, 0.9)))
        inst = Instance(X)
        # the raw graph, the graph augmented to feasibility, and that graph minus one edge
        C = augment.candidates(inst, adj, "all")
        full = add_edges(adj, augment.greedy_capped(inst, adj, f, C, 0, until_feasible=True)[0])
        u = int(rng.integers(n))
        minus = [a.copy() for a in full]
        if len(minus[u]):
            minus[u] = np.delete(minus[u], int(rng.integers(len(minus[u]))))
        for g in (adj, full, minus):
            cert = inst.deficits(g, f).sum() == 0
            sim = exhaustive_check(inst.DT, g, f)
            assert cert == sim, (i, n, f)
            agree[f][int(cert)] += 1
    return agree


def test_pairwise_necessity(trials=200, seed=1):
    """Every (u,t) with deficit 1 at f=1 and exactly one witness w fails after deleting w."""
    rng = np.random.default_rng(seed)
    checked = 0
    for _ in range(trials):
        n = int(rng.integers(5, 11))
        X, adj = random_instance(rng, n, 2, 0.5)
        inst = Instance(X)
        fail = single_deletion_failure_table(inst.DT, adj)
        for u in range(n):
            cnt = inst.witness_counts(u, adj[u])
            for t in range(n):
                if t == u or t in adj[u] or cnt[t] != 1:
                    continue
                w = [v for v in adj[u] if inst.DT[v, t] < inst.DT[u, t]][0]
                assert fail[w, u, t]
                checked += 1
    return checked


def test_line_construction():
    """Connecting each point on a line to f+1 neighbours per side is f-robust."""
    rng = np.random.default_rng(2)
    for f in (1, 2):
        n = 12
        X = graphs.line(n, rng)
        adj = clean_adj([[v for v in range(u - f - 1, u + f + 2) if 0 <= v < n] for u in range(n)], n)
        inst = Instance(X)
        assert inst.deficits(adj, f).sum() == 0
        assert exhaustive_check(inst.DT, adj, f)
        # removing any single edge breaks it
        u = n // 2
        adj2 = [a.copy() for a in adj]
        adj2[u] = adj2[u][adj2[u] != u + 1]
        assert inst.deficits(adj2, f).sum() > 0


def test_greedy_reaches_certificate_and_exact_matches_milp():
    rng = np.random.default_rng(3)
    X = graphs.two_clusters(16, rng)
    adj = graphs.knn(X, 3)
    inst = Instance(X)
    C = augment.candidates(inst, adj, "all")
    edges, _ = augment.greedy_capped(inst, adj, 1, C, 0, until_feasible=True)
    assert inst.deficits(add_edges(adj, edges), 1).sum() == 0
    assert exhaustive_check(inst.DT, add_edges(adj, edges), 1)
    pv = augment.exact_per_vertex(inst, adj, 1, C, kmax=40)
    K = sum(p["K"] for p in pv)
    assert K <= len(edges)
    total = inst.deficits(adj, 1).sum()
    val, ex = augment.exact_budgeted(pv, K)
    assert val == total and len(ex) == K
    assert inst.deficits(add_edges(adj, ex), 1).sum() == 0
    # exact >= greedy at every budget
    for B in (1, 3, 6, 10):
        g, _ = augment.greedy_capped(inst, adj, 1, C, B)
        gv = total - inst.deficits(add_edges(adj, g), 1).sum()
        ev, _ = augment.exact_budgeted(pv, B)
        assert ev >= gv >= (1 - 1 / np.e) * ev - 1e-9, (B, gv, ev)


if __name__ == "__main__":
    print("iff agreement {f: [cert=False, cert=True]}:", test_iff_random())
    print("pairwise necessity cases checked:", test_pairwise_necessity())
    test_line_construction()
    test_greedy_reaches_certificate_and_exact_matches_milp()
    print("all tests passed")
