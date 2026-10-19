import json
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from drnav import graphs  # noqa: E402

RESULTS = os.path.join(ROOT, "results")
SIFT = os.path.join(ROOT, "data", "siftsmall_dl", "siftsmall")
ANN = os.path.join(ROOT, "data", "ann")
ANN_FILES = {"sift": "sift-128-euclidean", "glove": "glove-100-angular", "gist": "gist-960-euclidean"}
BOBERT = os.path.join(ROOT, "data", "bobert")
GROUPS = {}  # per-point group labels of the last dataset loaded (osu: mapper, artist, set)
OSU_IDS = {}  # beatmap ids of the last osu() base and queries


def osu(n=None, n_queries=100, seed=0):
    """BoBERT v14.1 osu! beatmap embeddings (huggingface.co/token03/bobert, 384-d), L2-normalised.

    Fills GROUPS with each point's mapper (difficulty owner), artist and beatmapset. The subset
    of n keeps mappers whole (mappers in random order until n + n_queries maps), so deleting a
    mapper removes their whole portfolio; queries are n_queries of those maps held out of the base.
    """
    import pandas as pd
    import pyarrow.parquet as pq
    emb = pq.read_table(os.path.join(BOBERT, "embeddings.parquet"), columns=["beatmap_id", "embedding"])
    ids = emb.column("beatmap_id").to_numpy()
    E = emb.column("embedding").combine_chunks().flatten().to_numpy().reshape(len(ids), -1)
    meta = pd.read_parquet(os.path.join(BOBERT, "beatmaps.parquet"),
                           columns=["id", "beatmapset_id", "user_id", "artist"])
    meta = meta.drop_duplicates("id").set_index("id").reindex(ids)
    keep = meta["user_id"].notna().to_numpy()
    E, meta = E[keep], meta[keep]
    labels = {"mapper": meta["user_id"].to_numpy(np.int64),
              "artist": pd.factorize(meta["artist"].fillna("").str.lower().str.strip())[0],
              "set": meta["beatmapset_id"].to_numpy(np.int64)}
    rng = np.random.default_rng(seed)
    if n is not None and n + n_queries < len(E):
        owners, inv, counts = np.unique(labels["mapper"], return_inverse=True, return_counts=True)
        perm = rng.permutation(len(owners))
        take = perm[:np.searchsorted(np.cumsum(counts[perm]), n + n_queries) + 1]
        sel = np.flatnonzero(np.isin(inv, take))
    else:
        sel = np.arange(len(E))
    q = np.zeros(len(sel), bool)
    q[rng.choice(len(sel), n_queries, replace=False)] = True
    base = sel[~q][:n]
    X = E[base].astype(np.float64)
    Q = E[sel[q]].astype(np.float64)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    Q /= np.linalg.norm(Q, axis=1, keepdims=True)
    GROUPS.clear()
    GROUPS.update({k: v[base] for k, v in labels.items()})
    ids = meta.index.to_numpy()
    OSU_IDS.update(base=ids[base], query=ids[sel[q]])
    return X, Q


def vectors(name, n=None, n_queries=100, seed=0):
    """(base, queries) as float64 for the retrieval experiment.

    siftsmall: TEXMEX SIFT10K fvecs. sift / glove / gist: ANN-Benchmarks HDF5 in data/ann/,
    base = a fixed random subset of n training vectors, queries = the first n_queries test
    vectors. GloVe is L2-normalised so Euclidean distance matches its angular metric.
    osu: BoBERT beatmap embeddings, see osu().
    """
    if name == "osu":
        return osu(n, n_queries, seed)
    if name == "siftsmall":
        X = graphs.read_fvecs(os.path.join(SIFT, "siftsmall_base.fvecs"))
        Q = graphs.read_fvecs(os.path.join(SIFT, "siftsmall_query.fvecs"))
    else:
        import h5py
        with h5py.File(os.path.join(ANN, ANN_FILES[name] + ".hdf5"), "r") as fh:
            X, Q = fh["train"][:], fh["test"][:n_queries]
        if name == "glove":
            X = X[np.linalg.norm(X, axis=1) > 0]
            X = X / np.linalg.norm(X, axis=1, keepdims=True)
            Q = Q / np.maximum(np.linalg.norm(Q, axis=1, keepdims=True), 1e-12)
    if n is not None and n < len(X):
        X = X[np.sort(np.random.default_rng(seed).choice(len(X), n, replace=False))]
    return np.asarray(X, np.float64), np.asarray(Q[:n_queries], np.float64)


def dataset(name, n, seed):
    rng = np.random.default_rng(seed)
    if name == "line":
        return graphs.line(n, rng)
    if name == "two_clusters":
        return graphs.two_clusters(n, rng)
    if name == "bridge":
        return graphs.bridge(n, rng)
    if name.startswith("gauss"):
        return graphs.gaussian(n, rng, int(name[5:]))
    if name == "sift":
        base = graphs.read_fvecs(os.path.join(SIFT, "siftsmall_base.fvecs")).astype(np.float64)
        if n >= len(base):
            return base
        return base[np.sort(rng.choice(len(base), n, replace=False))]
    raise ValueError(name)


def base_graph(name, X):
    """Returns (adj, entry, label)."""
    if name == "knn8":
        return graphs.knn(X, 8), graphs.medoid(X), "exact 8-NN graph"
    if name == "mrng16":
        return graphs.mrng_pruned(X, 40, 16), graphs.medoid(X), "MRNG-pruned 40-NN, R=16 (simplified, not NSG)"
    if name.startswith("nsg"):
        R = int(name[3:])
        adj, ep = graphs.faiss_nsg(X, R)
        return adj, ep, f"Faiss NSG R={R}"
    if name.startswith("hnsw"):
        M = int(name[4:])
        adj, ep = graphs.faiss_hnsw0(X, M)
        return adj, ep, f"Faiss HNSW level-0, M={M} (max deg {2 * M})"
    raise ValueError(name)


def save(name, obj):
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, name), "w") as fh:
        json.dump(obj, fh, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
