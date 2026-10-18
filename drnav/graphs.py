"""Base graphs and point sets.

* ``knn``          exact k-NN graph.
* ``mrng_pruned``  k-NN candidates pruned with the MRNG/RNG occlusion rule
                   (an NSG-*like* simplified graph; NOT NSG -- label it as such).
* ``faiss_nsg``    actual NSG from Faiss (IndexNSGFlat), graph exported.
* ``faiss_hnsw0``  level-0 graph of actual Faiss HNSW.
* ``vamana_prune`` DiskANN RobustPrune with alpha (used for the repair baseline).
"""
from __future__ import annotations

import numpy as np

from .core import clean_adj, sqdist


# ---------------------------------------------------------------- point sets
def line(n, rng):
    return np.sort(rng.uniform(0, 100, n))[:, None]


def two_clusters(n, rng, d=2, sep=10.0):
    a = rng.normal(0, 1, (n // 2, d))
    b = rng.normal(0, 1, (n - n // 2, d))
    b[:, 0] += sep
    return np.vstack([a, b])


def bridge(n, rng, d=2, sep=10.0, chain=8):
    """Two clusters joined by a thin chain of points: deletions on the chain hurt."""
    m = n - chain
    X = two_clusters(m, rng, d, sep)
    c = np.zeros((chain, d))
    c[:, 0] = np.linspace(1.5, sep - 1.5, chain)
    c[:, 1:] = rng.normal(0, 0.05, (chain, d - 1))
    return np.vstack([X, c])


def gaussian(n, rng, d):
    return rng.normal(0, 1, (n, d))


def read_fvecs(path):
    a = np.fromfile(path, np.int32)
    d = a[0]
    return a.reshape(-1, d + 1)[:, 1:].view(np.float32).copy()


# ---------------------------------------------------------------- graphs
def knn_lists(X, k):
    if len(X) > 4000:                      # avoid an n x n matrix at SIFT scale
        import faiss
        Xf = np.ascontiguousarray(X, np.float32)
        ix = faiss.IndexFlatL2(X.shape[1])
        ix.add(Xf)
        dd, idx = ix.search(Xf, k + 1)
        return idx[:, 1:], dd[:, 1:]
    D = sqdist(X, X)
    np.fill_diagonal(D, np.inf)
    idx = np.argsort(D, 1)[:, :k]
    return idx, np.take_along_axis(D, idx, 1)


def knn(X, k):
    idx, _ = knn_lists(X, k)
    return clean_adj(list(idx), len(X))


def mrng_pruned(X, K=40, R=16):
    """For each u, scan its K nearest by distance; keep v unless some kept w has
    d(u,w) < d(u,v) and d(w,v) < d(u,v) (MRNG occlusion). Cap at R."""
    idx, dd = knn_lists(X, K)
    adj = []
    for u in range(len(X)):
        kept = []
        for v, duv in zip(idx[u], dd[u]):
            if len(kept) >= R:
                break
            if kept:
                dwv = ((X[kept] - X[v]) ** 2).sum(1)
                if np.any(dwv < duv):          # kept w all have d(u,w) <= d(u,v)
                    continue
            kept.append(int(v))
        adj.append(kept)
    return clean_adj(adj, len(X))


def robust_prune(X, u, cands, alpha, R):
    """DiskANN RobustPrune(u, cands, alpha, R)."""
    cands = np.unique(np.asarray([c for c in cands if c != u], np.int64))
    if len(cands) == 0:
        return cands
    du = ((X[cands] - X[u]) ** 2).sum(1)
    order = np.argsort(du)
    cands, du = cands[order], du[order]
    alive = np.ones(len(cands), bool)
    out = []
    for i in range(len(cands)):
        if not alive[i]:
            continue
        out.append(cands[i])
        if len(out) >= R:
            break
        dvw = ((X[cands] - X[cands[i]]) ** 2).sum(1)
        # squared distances: alpha * d(v,w) <= d(u,w)  <=>  alpha^2 * sq(v,w) <= sq(u,w)
        alive &= ~(alpha ** 2 * dvw <= du)
    return np.asarray(out, np.int64)


def faiss_nsg(X, R=16, build_type=0):
    import faiss
    X = np.ascontiguousarray(X, np.float32)
    idx = faiss.IndexNSGFlat(X.shape[1], R)
    idx.build_type = build_type
    idx.add(X)
    g = idx.nsg.get_final_graph()
    G = faiss.rev_swig_ptr(g.data, g.N * g.K).reshape(g.N, g.K).copy()
    return clean_adj(list(G), len(X)), int(idx.nsg.enterpoint)


def faiss_hnsw0(X, M=8):
    import faiss
    X = np.ascontiguousarray(X, np.float32)
    idx = faiss.IndexHNSWFlat(X.shape[1], M)
    idx.add(X)
    off = faiss.vector_to_array(idx.hnsw.offsets)
    nb = faiss.vector_to_array(idx.hnsw.neighbors)
    lo, hi = idx.hnsw.cum_nb_neighbors(0), idx.hnsw.cum_nb_neighbors(1)
    adj = [nb[off[u] + lo: off[u] + hi] for u in range(len(X))]
    return clean_adj(adj, len(X)), int(idx.hnsw.entry_point)


def medoid(X):
    c = X.mean(0)
    return int(((X - c) ** 2).sum(1).argmin())
