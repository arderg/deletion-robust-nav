"""Budgeted augmentation: candidates, baselines, greedy capped-witness, exact optimum.

Key structural fact used throughout: an added edge (u, v) only contributes to
requirements (u, *). The objective H therefore decomposes over source vertices,
  H(S) = sum_u H_u(S_u),
so per-vertex quantities are exact and the global budget is the only coupling.
"""
from __future__ import annotations

import heapq
import time

import numpy as np

from .core import Instance, sqdist


# ---------------------------------------------------------------- candidates
def candidates(inst: Instance, adj, mode="all", k=32, extra_2hop=True):
    """Admissible missing directed edges, per source vertex.

    mode='all'  : every missing edge (tiny instances only).
    mode='knn'  : the k nearest points of u, plus (optionally) u's 2-hop neighbours.
    """
    n = inst.n
    C = []
    if mode == "all":
        for u in range(n):
            m = np.ones(n, bool)
            m[u] = False
            m[adj[u]] = False
            C.append(np.flatnonzero(m))
        return C
    X = inst.X
    if n <= 4000:
        D = sqdist(X, X)
        np.fill_diagonal(D, np.inf)
        near = np.argsort(D, 1)[:, :k]
    else:
        import faiss
        ix = faiss.IndexFlatL2(X.shape[1])
        ix.add(np.ascontiguousarray(X, np.float32))
        _, near = ix.search(np.ascontiguousarray(X, np.float32), k + 1)
        near = near[:, 1:]
    for u in range(n):
        c = set(near[u].tolist())
        if extra_2hop:
            for v in adj[u]:
                c.update(adj[v].tolist())
        c.discard(u)
        c.difference_update(adj[u].tolist())
        C.append(np.fromiter(sorted(c), np.int64, len(c)))
    return C


def _contrib(inst, u, cands, r):
    """a[v, t] contributions of candidate edges (u, v) to requirements (u, t)."""
    a = (inst.DT[cands] < inst.DT[u][None, :]).astype(np.int64)
    pos = inst.tpos[cands]
    has = pos >= 0
    a[np.flatnonzero(has), pos[has]] = r
    return a


def _gains(inst, u, cands, deficit_u, r, w_u=None):
    if len(cands) == 0:
        return np.zeros(0, np.int64)
    a = np.minimum(_contrib(inst, u, cands, r), deficit_u[None, :])
    return a.sum(1) if w_u is None else a @ w_u


# ---------------------------------------------------------------- methods
def greedy_capped(inst, adj, f, C, budget, until_feasible=False, weights=None):
    """Exact marginal-gain greedy on H (no approximation in the gain computation).

    weights: optional nonnegative (n, |T|) requirement weights w[u, t] (e.g. routing
    load). The weighted objective sum w * capped-coverage is still monotone
    submodular, so the same 1 - 1/e cardinality guarantee applies to it.

    Because H decomposes over sources, picking an edge out of u changes only u's
    gains; a heap over per-source best gains gives the global argmax each step.
    Stops when the budget is spent or no edge has positive gain.
    """
    r = f + 1
    t0 = time.perf_counter()
    defs = inst.deficits(adj, f)
    cand = [c.copy() for c in C]
    heap = []

    def push(u):
        if defs[u].sum() == 0 or len(cand[u]) == 0:
            return
        g = _gains(inst, u, cand[u], defs[u], r, None if weights is None else weights[u])
        i = int(g.argmax())
        if g[i] > 0:
            heapq.heappush(heap, (-float(g[i]), u, int(cand[u][i])))

    for u in range(inst.n):
        push(u)
    chosen = []
    limit = np.inf if until_feasible else budget
    while heap and len(chosen) < limit:
        _, u, v = heapq.heappop(heap)
        a = _contrib(inst, u, np.array([v]), r)[0]
        defs[u] = np.maximum(0, defs[u] - a)
        chosen.append((u, v))
        cand[u] = cand[u][cand[u] != v]
        push(u)
    return chosen, time.perf_counter() - t0


def random_edges(C, budget, rng):
    pool = [(u, int(v)) for u, c in enumerate(C) for v in c]
    if budget >= len(pool):
        return pool
    pick = rng.choice(len(pool), budget, replace=False)
    return [pool[i] for i in pick]


def nearest_rr(inst, C, budget, rng, only=None):
    """Round-robin over sources: each adds its nearest remaining candidate.

    only: optional boolean mask of sources allowed to receive edges (e.g. the
    sources that currently have a deficit -- a deficit-aware nearest baseline).
    """
    X = inst.X
    order = []
    for u, c in enumerate(C):
        if len(c) == 0 or (only is not None and not only[u]):
            order.append(np.zeros(0, np.int64))
            continue
        d = ((X[c] - X[u]) ** 2).sum(1)
        order.append(c[np.argsort(d)])
    srcs = rng.permutation(inst.n)
    chosen, depth = [], 0
    while len(chosen) < budget:
        progressed = False
        for u in srcs:
            if depth < len(order[u]):
                chosen.append((int(u), int(order[u][depth])))
                progressed = True
                if len(chosen) >= budget:
                    break
        if not progressed:
            break
        depth += 1
    return chosen


# ---------------------------------------------------------------- exact optimum
def _vertex_milp(a, dfc, k=None, minimize=False):
    """Per-source MILP. a: (|cands|, |T'|) contributions restricted to deficit targets.

    maximize sum_t z_t  s.t. z_t <= dfc_t, z_t <= sum_v a_vt x_v, sum x <= k   (budgeted)
    minimize sum_v x_v  s.t. sum_v a_vt x_v >= dfc_t                          (min cover)
    """
    from scipy.optimize import LinearConstraint, Bounds, milp
    m, T = a.shape
    if minimize:
        res = milp(c=np.ones(m), constraints=[LinearConstraint(a.T, lb=dfc, ub=np.inf)],
                   integrality=np.ones(m), bounds=Bounds(0, 1))
        return (int(round(res.fun)), res.x) if res.success else (None, None)
    # variables: x (m, binary), z (T, continuous)
    c = np.concatenate([np.zeros(m), -np.ones(T)])
    A1 = np.hstack([-a.T, np.eye(T)])                       # z - a^T x <= 0
    A2 = np.concatenate([np.ones(m), np.zeros(T)])[None, :]   # sum x <= k
    res = milp(c=c,
               constraints=[LinearConstraint(A1, -np.inf, 0), LinearConstraint(A2, -np.inf, k)],
               integrality=np.concatenate([np.ones(m), np.zeros(T)]),
               bounds=Bounds(np.zeros(m + T), np.concatenate([np.ones(m), dfc])))
    return int(round(-res.fun)), res.x[:m]


def exact_per_vertex(inst, adj, f, C, kmax):
    """g[u][k] = max H_u achievable with k edges out of u, k = 0..min(kmax, K_u),
    plus K_u = min #edges making u fully satisfied (None if infeasible with C)."""
    r = f + 1
    defs = inst.deficits(adj, f)
    out = []
    for u in range(inst.n):
        need = defs[u] > 0
        if not need.any():
            out.append({"g": [0], "K": 0, "sel": {0: []}})
            continue
        cands = C[u]
        a = _contrib(inst, u, cands, r)[:, need] if len(cands) else np.zeros((0, need.sum()))
        a = np.minimum(a, defs[u][need][None, :])
        keep = a.sum(1) > 0
        cands, a = cands[keep], a[keep]
        dfc = defs[u][need]
        if len(cands) == 0:
            out.append({"g": [0], "K": None, "sel": {0: []}})
            continue
        feasible = (a.sum(0) >= dfc).all()
        K = _vertex_milp(a, dfc, minimize=True)[0] if feasible else None
        top = min(kmax, K if K is not None else len(cands))
        g, sel = [0], {0: []}
        for k in range(1, top + 1):
            if K is not None and k == K:
                val, x = int(dfc.sum()), _vertex_milp(a, dfc, minimize=True)[1]
            else:
                val, x = _vertex_milp(a, dfc, k=k)
            g.append(val)
            sel[k] = cands[np.flatnonzero(x > 0.5)].tolist()
        out.append({"g": g, "K": K, "sel": sel})
    return out


def exact_budgeted(per_vertex, budget):
    """Multiple-choice knapsack DP over per-vertex optimal curves -> global optimum of H."""
    B = budget
    NEG = -10 ** 9
    best = np.full(B + 1, NEG, np.int64)
    best[0] = 0
    choice = []
    for pv in per_vertex:
        g = pv["g"]
        new = np.full(B + 1, NEG, np.int64)
        arg = np.zeros(B + 1, np.int64)
        for k, val in enumerate(g):
            if k > B:
                break
            shifted = np.full(B + 1, NEG, np.int64)
            shifted[k:] = best[:B + 1 - k] + val
            better = shifted > new
            new[better] = shifted[better]
            arg[better] = k
        best = new
        choice.append(arg)
    b = int(best.argmax())
    value = int(best[b])
    edges = []
    for u in range(len(per_vertex) - 1, -1, -1):
        k = int(choice[u][b])
        edges += [(u, v) for v in per_vertex[u]["sel"][k]]
        b -= k
    return value, edges
