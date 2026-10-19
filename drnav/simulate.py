"""Ground-truth simulation: greedy routing after physical deletions, and beam search."""
from __future__ import annotations

import heapq
import itertools

import numpy as np

from .core import sqdist


def padded(adj):
    m = max(1, max(len(a) for a in adj))
    A = -np.ones((len(adj), m), np.int64)
    for u, a in enumerate(adj):
        A[u, :len(a)] = a
    return A


def greedy_success_to(Dt, A, alive, t):
    """For one target t, which alive sources reach t by pure greedy routing.

    Dt: distances of all points to t (n,). A: padded adjacency. alive: bool (n,).
    Next hop = surviving neighbour closest to t, taken only if strictly closer.
    Walks strictly decrease distance, so they are acyclic; pointer doubling resolves them.
    """
    n = len(Dt)
    valid = (A >= 0)
    valid[valid] = alive[A[valid]]
    vals = np.where(valid, Dt[np.where(A >= 0, A, 0)], np.inf)
    best = vals.argmin(1)
    bestval = vals[np.arange(n), best]
    nxt = np.where(bestval < Dt, A[np.arange(n), best], -1)
    nxt[t] = t
    nxt[~alive] = -1
    reach = nxt.copy()
    for _ in range(int(np.ceil(np.log2(max(n, 2)))) + 1):
        reach = np.where(reach >= 0, reach[np.maximum(reach, 0)], -1)
    ok = (reach == t) & alive
    ok[t] = False
    return ok


def failures_after(D, adj, deleted, targets=None, A=None):
    """Number of failing ordered (s, t) surviving pairs after deleting ``deleted``.

    D: full n x n distance matrix (or n x |targets| with ``targets`` given).
    """
    n = len(adj)
    A = padded(adj) if A is None else A
    alive = np.ones(n, bool)
    alive[list(deleted)] = False
    tlist = np.arange(n) if targets is None else np.asarray(targets)
    fails, pairs = 0, 0
    for j, t in enumerate(tlist):
        if not alive[t]:
            continue
        ok = greedy_success_to(D[:, j], A, alive, t)
        npairs = int(alive.sum()) - 1
        fails += npairs - int(ok.sum())
        pairs += npairs
    return fails, pairs


def exhaustive_check(D, adj, f):
    """True iff greedy routing succeeds for all surviving pairs under every |deletion| <= f."""
    n = len(adj)
    A = padded(adj)
    for k in range(f + 1):
        for dset in itertools.combinations(range(n), k):
            fails, _ = failures_after(D, adj, dset, A=A)
            if fails:
                return False
    return True


def single_deletion_failure_table(D, adj):
    """fail[x, s, t] = greedy from s to t fails after deleting only x (x != s, t)."""
    n = len(adj)
    A = padded(adj)
    fail = np.zeros((n, n, n), bool)
    for x in range(n):
        alive = np.ones(n, bool)
        alive[x] = False
        for t in range(n):
            if t == x:
                continue
            ok = greedy_success_to(D[:, t], A, alive, t)
            bad = ~ok & alive
            bad[t] = False
            fail[x, bad, t] = True
    return fail


def sampled_deletion_failure(D, adj, targets, n_trials, rng, deleted_pool=None):
    """Monte-Carlo: delete one random vertex, route all sources to all sampled targets."""
    n = len(adj)
    A = padded(adj)
    pool = np.arange(n) if deleted_pool is None else np.asarray(deleted_pool)
    tot_f = tot_p = 0
    for _ in range(n_trials):
        x = int(rng.choice(pool))
        f_, p_ = failures_after(D, adj, [x], targets=targets, A=A)
        tot_f += f_
        tot_p += p_
    return tot_f / max(tot_p, 1)


def beam_search(X, adj, q, entry, k, L, alive=None, routable=None, trace=None):
    """Standard graph beam search (candidate list size L) returning top-k alive ids.

    alive: vertices that may be returned. routable: vertices that may be expanded
    (physical deletion: routable == alive; logical/tombstone deletion: routable = all).
    trace: optional list that receives every expanded vertex, in order.
    Returns (ids, n_distance_computations).
    """
    n = len(adj)
    alive = np.ones(n, bool) if alive is None else alive
    routable = alive if routable is None else routable
    q = np.asarray(q, np.float64)
    d0 = float(((X[entry] - q) ** 2).sum())
    visited = {entry}
    cand = [(d0, entry)]          # min-heap of frontier
    top = [(-d0, entry)]          # max-heap of best L seen (routable)
    ndist = 1
    while cand:
        d, u = heapq.heappop(cand)
        if len(top) >= L and d > -top[0][0]:
            break
        if trace is not None:
            trace.append(u)
        nb = [v for v in adj[u] if routable[v] and v not in visited]
        if not nb:
            continue
        visited.update(nb)
        nb = np.asarray(nb)
        dv = ((X[nb] - q) ** 2).sum(1)
        ndist += len(nb)
        for v, dd in zip(nb.tolist(), dv.tolist()):
            if len(top) < L or dd < -top[0][0]:
                heapq.heappush(cand, (dd, v))
                heapq.heappush(top, (-dd, v))
                if len(top) > L:
                    heapq.heappop(top)
    res = sorted((-nd, v) for nd, v in top)
    ids = [v for _, v in res if alive[v]][:k]
    return ids, ndist


def exact_knn(X, alive, Q, k):
    ids = np.flatnonzero(alive)
    D = sqdist(Q, X[ids])
    return ids[np.argsort(D, 1)[:, :k]]


def routing_load(inst, adj):
    """W[u, j] = #sources whose (no-deletion) greedy route to target T[j] passes
    through u, counting u itself; 0 if u does not reach T[j].

    Greedy routes strictly decrease distance to the target, so processing vertices
    in decreasing distance order accumulates subtree sizes of the routing forest.
    """
    n = inst.n
    A = padded(adj)
    W = np.zeros((n, len(inst.targets)), np.int64)
    alive = np.ones(n, bool)
    for j, t in enumerate(inst.targets):
        Dt = inst.DT[:, j]
        valid = A >= 0
        vals = np.where(valid, Dt[np.where(valid, A, 0)], np.inf)
        best = vals.argmin(1)
        bv = vals[np.arange(n), best]
        nxt = np.where(bv < Dt, A[np.arange(n), best], -1)
        nxt[t] = -1
        ok = greedy_success_to(Dt, A, alive, t)
        sz = ok.astype(np.int64)
        for u in np.argsort(-Dt, kind="stable"):
            if ok[u] and nxt[u] != t and nxt[u] >= 0:
                sz[nxt[u]] += sz[u]
        W[:, j] = sz
    return W


def load_weighted_criticality(inst, adj, W=None):
    """First-order damage of deleting x: sum over (u, t) with x the sole witness of
    (u, t) [and no direct edge] of the routing load W[u, t] stuck at u."""
    W = routing_load(inst, adj) if W is None else W
    crit = np.zeros(inst.n, np.int64)
    for u in range(inst.n):
        nb = adj[u]
        if len(nb) == 0:
            continue
        M = inst.DT[nb] < inst.DT[u][None, :]
        cols = M.sum(0) == 1
        tp = inst.tpos[nb]
        cols[tp[tp >= 0]] = False
        if inst.tpos[u] >= 0:
            cols[inst.tpos[u]] = False
        cols &= W[u] > 0
        if cols.any():
            crit += np.bincount(nb[M[:, cols].argmax(0)], weights=W[u, cols], minlength=inst.n).astype(np.int64)
    return crit
