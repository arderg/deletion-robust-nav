"""Core objects: point sets, adjacency lists, distances, and the local certificate.

Conventions
-----------
* ``adj`` is a list of 1-D int64 arrays; ``adj[u]`` holds the out-neighbours of u
  (no self loops, no duplicates).
* Distances are squared Euclidean, computed by direct differences (``cdist``).
  Squared distance preserves the order of Euclidean distance, which is all the
  certificate and greedy routing need.
* Progress is strict: v improves on u for target t iff d(v,t) < d(u,t).
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.distance import cdist


def sqdist(A, B):
    return cdist(np.asarray(A, np.float64), np.asarray(B, np.float64), "sqeuclidean")


def clean_adj(adj, n):
    out = []
    for u, nb in enumerate(adj):
        nb = np.unique(np.asarray(nb, np.int64))
        nb = nb[(nb >= 0) & (nb < n) & (nb != u)]
        out.append(nb)
    return out


def n_edges(adj):
    return int(sum(len(a) for a in adj))


def degree_stats(adj):
    deg = np.array([len(a) for a in adj])
    return {"edges": int(deg.sum()), "avg_deg": float(deg.mean()), "max_deg": int(deg.max())}


def add_edges(adj, edges):
    """Return a new adjacency with directed edges (u, v) appended."""
    extra = [[] for _ in adj]
    for u, v in edges:
        extra[u].append(v)
    return [np.unique(np.concatenate([a, np.asarray(e, np.int64)])) if e else a.copy()
            for a, e in zip(adj, extra)]


class Instance:
    """Points + targets with a cached point-to-target distance matrix.

    ``targets`` defaults to all points (full certificate). With a sampled target
    set the certificate only covers (u, t) for t in ``targets`` -- label it so.
    """

    def __init__(self, X, targets=None):
        self.X = np.asarray(X, np.float64)
        self.n = len(self.X)
        self.targets = np.arange(self.n) if targets is None else np.asarray(targets, np.int64)
        self.full = targets is None
        self.DT = sqdist(self.X, self.X[self.targets])          # n x |T|
        # position of each point in the target list (-1 if not a target)
        self.tpos = -np.ones(self.n, np.int64)
        self.tpos[self.targets] = np.arange(len(self.targets))

    def witness_counts(self, u, nb):
        """Number of out-neighbours of u that improve on u, per target."""
        if len(nb) == 0:
            return np.zeros(len(self.targets), np.int64)
        return (self.DT[nb] < self.DT[u][None, :]).sum(0)

    def deficit_row(self, u, nb, r):
        """deficit[t] = 0 if t==u or (u,t) in E, else max(0, r - |I(u,t)|)."""
        d = np.maximum(0, r - self.witness_counts(u, nb))
        d[self.tpos[nb][self.tpos[nb] >= 0]] = 0
        if self.tpos[u] >= 0:
            d[self.tpos[u]] = 0
        return d

    def deficits(self, adj, f):
        r = f + 1
        return np.stack([self.deficit_row(u, adj[u], r) for u in range(self.n)])


def certificate(inst: Instance, adj, f):
    """Summary of the local certificate for f deletions."""
    D = inst.deficits(adj, f)
    npairs = inst.n * len(inst.targets) - (len(inst.targets))   # exclude u == t
    viol = int((D > 0).sum())
    return {
        "f": f,
        "full_certificate": inst.full,
        "pairs": int(npairs),
        "violating_pairs": viol,
        "violating_frac": viol / npairs,
        "total_deficit": int(D.sum()),
        "certified": viol == 0,
        "vertices_with_violation": int((D.sum(1) > 0).sum()),
    }


def sole_witness_counts(inst: Instance, adj):
    """crit[x] = #(u,t) whose ONLY improving neighbour is x and (u,t) is not an edge.

    Deleting x makes every such u stuck on its first step towards t, so argmax crit
    is a certificate-guided single-deletion attack.
    """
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
        if cols.any():
            crit += np.bincount(nb[M[:, cols].argmax(0)], minlength=inst.n)
    return crit
