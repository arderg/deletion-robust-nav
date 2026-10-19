"""Experiment 7 -- null hypotheses for selective VACUUM repair in pgvector HNSW.

Needs pgvector 0.8.7 with the drnav patch (pgvector/patch_pgvector.py), which adds
  hnsw.drnav_repair      0 = drop links to deleted elements only (compact, no search)
                         1 = stock repair (default)
                         2 = repair only elements that lost >= hnsw.drnav_repair_min links,
                             drop dead links of the rest
                         3/4 = 2-hop patch (all / below the threshold)
                         5 = local repair (pool of surviving + 2-hop neighbours, no search)
                         6 = local repair above the threshold, drop dead links below
and logs "drnav: repaired R pruned P ... local L fallback F" from VACUUM.

H1  VACUUM time is not HNSW repair      -> VACUUM of the same deletions with no HNSW index.
H2  Skipping repair is free             -> recall after VACUUM per policy, and after
                                           re-inserting the deleted rows (UPDATE = delete +
                                           insert, and inserts search the pruned graph).
H3  Deletions are random in practice    -> same policies under clustered deletion (whole
                                           k-means clusters: a tenant / category purge);
                                           recall also on the "affected" queries whose
                                           nearest base point was deleted.
H4  REINDEX is always fine              -> REINDEX with 0 and 4 parallel workers, --n 1000000.
"""
import argparse
import time

import faiss
import numpy as np
import psycopg

from common import save, vectors
from drnav.simulate import exact_knn
from exp6_pgvector_vacuum import vec

EFS = [40, 100]
# name -> (drnav_repair, drnav_repair_min, drnav_repair_ef, drnav_backlinks)
POLICIES = {"stock": (1, 1, 0, 1), "prune": (0, 1, 0, 1), "min2": (2, 2, 0, 1), "min4": (2, 4, 0, 1),
            "min8": (2, 8, 0, 1),
            # cheaper repair primitives / the 2-hop patch (no search) for nodes below the threshold
            "patch": (3, 1, 0, 1), "min2patch": (4, 2, 0, 1), "min4patch": (4, 4, 0, 1),
            "min8patch": (4, 8, 0, 1), "ef16": (1, 1, 16, 1), "ef32": (1, 1, 32, 1), "nobl": (1, 1, 0, 0),
            "ef16nobl": (1, 1, 16, 0), "min4patch_ef16nobl": (4, 4, 16, 0), "min2patch_ef16nobl": (4, 2, 16, 0),
            "min4patch_nobl": (4, 4, 0, 0),
            # local repair: pgvector's own selection over a pool of surviving and 2-hop neighbours,
            # no search; bl2 = back-links only for new links, x2 = always add the neighbours of the
            # surviving neighbours, fb = search instead when the layer 0 pool has < 16 candidates
            "local": (5, 1, 0, 1, 1, 0), "local_bl2": (5, 1, 0, 2, 1, 0), "local_x2": (5, 1, 0, 1, 2, 0),
            "local_fb": (5, 1, 0, 1, 1, 16), "local_bl2_fb": (5, 1, 0, 2, 1, 16), "min2local": (6, 2, 0, 1, 1, 0),
            "stock_bl2": (1, 1, 0, 2)}
# shorter tuples leave the remaining GUCs at their defaults
GUCS = ("drnav_repair", "drnav_repair_min", "drnav_repair_ef", "drnav_backlinks", "drnav_expand", "drnav_min_pool")


def set_policy(cur, pname):
    for g, v in zip(GUCS, POLICIES[pname]):
        cur.execute(f"SET hnsw.{g} = {v}")


def reset_policy(cur):
    for g in GUCS:
        cur.execute(f"RESET hnsw.{g}")


def recall(cur, Q, gt, subsets, id_mod):
    out = {}
    for ef in EFS:
        cur.execute(f"SET hnsw.ef_search = {ef}")
        hits, t0 = [], time.perf_counter()
        for q, g in zip(Q, gt):
            cur.execute("SELECT id FROM items ORDER BY v <-> %s::vector LIMIT 10", (vec(q),))
            hits.append(len({r[0] % id_mod for r in cur.fetchall()} & set(g.tolist())))
        out[f"ms_per_query@ef{ef}"] = 1000 * (time.perf_counter() - t0) / len(Q)
        hits = np.array(hits)
        for name, mask in subsets.items():
            out[f"recall{name}@ef{ef}"] = hits[mask].sum() / (10 * max(1, mask.sum()))
    return out


def deletion(kind, X, m, seed=1000):
    rng = np.random.default_rng(seed)
    if kind == "random":
        return rng.choice(len(X), m, replace=False)
    km = faiss.Kmeans(X.shape[1], 1000, niter=20, seed=1)
    km.train(X.astype(np.float32))
    lab = km.index.search(X.astype(np.float32), 1)[1][:, 0]
    order = np.concatenate([np.flatnonzero(lab == c) for c in rng.permutation(1000)])
    return order[:m]


def fresh_items(cur, n, index=True, workers=4):
    cur.execute("DROP TABLE IF EXISTS items")
    cur.execute("CREATE TABLE items WITH (autovacuum_enabled = false) AS SELECT * FROM base")
    cur.execute("ALTER TABLE items ADD PRIMARY KEY (id)")
    if index:
        cur.execute(f"SET max_parallel_maintenance_workers = {workers}")
        cur.execute("CREATE INDEX items_hnsw ON items USING hnsw (v vector_l2_ops)")
        cur.execute("SET max_parallel_maintenance_workers = 0")
    cur.execute("ANALYZE items")


def timed(cur, sql, *params):
    t0 = time.perf_counter()
    cur.execute(sql, *params)
    return time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="sift")
    ap.add_argument("--n", type=int, default=100000)
    ap.add_argument("--queries", type=int, default=1000)
    ap.add_argument("--patterns", default="random,cluster")
    ap.add_argument("--fracs", default="0.05,0.10,0.20")
    ap.add_argument("--policies", default="stock,prune,min2,min4,min8")
    ap.add_argument("--host", default="/home/drnavpg/run")
    ap.add_argument("--dbname", default="postgres")
    ap.add_argument("--suffix", default="", help="appended to the output file name")
    args = ap.parse_args()
    X, Q = vectors(args.data, args.n, n_queries=args.queries)
    n = len(X)
    tag = f"_{args.data}{n // 1000}k" + ("" if args.dbname == "postgres" else f"_{args.dbname}")
    tag += args.suffix
    notes = []
    conn = psycopg.connect(host=args.host, user="drnavpg", dbname=args.dbname, autocommit=True)
    conn.add_notice_handler(lambda d: notes.append(d.message_primary))
    cur = conn.cursor()
    cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
    cur.execute("SET enable_seqscan = off")
    cur.execute("SET max_parallel_maintenance_workers = 0")
    cur.execute("DROP TABLE IF EXISTS base")
    cur.execute(f"CREATE TABLE base (id int, v vector({X.shape[1]}))")
    with cur.copy("COPY base (id, v) FROM STDIN") as cp:
        for i, x in enumerate(X):
            cp.write_row((i, vec(x)))
    alive0 = np.ones(n, bool)
    gt0 = exact_knn(X, alive0, Q, 10)
    nn0 = gt0[:, 0]
    rows = []
    for kind in args.patterns.split(","):
        for p in map(float, args.fracs.split(",")):
            dele = deletion(kind, X, int(round(p * n)))
            alive = alive0.copy()
            alive[dele] = False
            gt = exact_knn(X, alive, Q, 10)
            subsets = {"": np.ones(len(Q), bool), "_affected": ~alive[nn0]}
            key = {"data": args.data, "n": n, "pattern": kind, "del_frac": p,
                   "affected_queries": int(subsets["_affected"].sum())}
            ids = dele.tolist()

            # H1: the same VACUUM with no HNSW index
            fresh_items(cur, n, index=False)
            cur.execute("DELETE FROM items WHERE id = ANY(%s)", (ids,))
            noidx = timed(cur, "VACUUM items")
            print(f"[{kind} p={p:.2f}] VACUUM without HNSW index {noidx:.1f}s "
                  f"affected queries {key['affected_queries']}", flush=True)

            for pname in args.policies.split(","):
                fresh_items(cur, n)
                row = {**key, "policy": pname, "vacuum_noindex_seconds": noidx}
                cur.execute("SELECT pg_relation_size('items_hnsw')")
                row["index_bytes_built"] = cur.fetchone()[0]
                cur.execute("DELETE FROM items WHERE id = ANY(%s)", (ids,))
                if pname == "stock":
                    row.update({f"dead_{k}": v for k, v in recall(cur, Q, gt, subsets, n).items()})
                set_policy(cur, pname)
                notes.clear()
                row["vacuum_seconds"] = timed(cur, "VACUUM items")
                reset_policy(cur)
                info = [s for s in notes if s.startswith("drnav:")]
                if info:
                    w = info[-1].split()
                    row["repaired"], row["pruned"] = int(w[2]), int(w[4])
                    for k in ("local", "fallback"):
                        if k in w:
                            row[k] = int(w[w.index(k) + 1])
                row.update({f"vacuum_{k}": v for k, v in recall(cur, Q, gt, subsets, n).items()})
                # UPDATE-style churn: the deleted rows come back under new ids
                row["reinsert_seconds"] = timed(
                    cur, "INSERT INTO items SELECT id + %s, v FROM base WHERE id = ANY(%s)", (n, ids))
                row.update({f"reinsert_{k}": v for k, v in recall(cur, Q, gt0, subsets, n).items()})
                if pname == "stock":
                    cur.execute("DELETE FROM items WHERE id >= %s", (n,))
                    cur.execute("VACUUM items")
                    for w_ in (0, 4):
                        cur.execute(f"SET max_parallel_maintenance_workers = {w_}")
                        row[f"reindex_w{w_}_seconds"] = timed(cur, "REINDEX INDEX items_hnsw")
                    cur.execute("SET max_parallel_maintenance_workers = 0")
                    row.update({f"reindex_{k}": v for k, v in recall(cur, Q, gt, subsets, n).items()})
                rows.append(row)
                msg = (f"[{kind} p={p:.2f}] {pname:5s} vacuum={row['vacuum_seconds']:6.1f}s "
                       f"rep={row.get('repaired', -1)} pruned={row.get('pruned', -1)} "
                       f"R@40 all={row['vacuum_recall@ef40']:.3f} aff={row['vacuum_recall_affected@ef40']:.3f} "
                       f"| reinsert {row['reinsert_seconds']:.1f}s R@40={row['reinsert_recall@ef40']:.3f}")
                if pname == "stock":
                    msg += (f" | dead R@40={row['dead_recall@ef40']:.3f} reindex w0={row['reindex_w0_seconds']:.1f}s "
                            f"w4={row['reindex_w4_seconds']:.1f}s R@40={row['reindex_recall@ef40']:.3f} "
                            f"aff={row['reindex_recall_affected@ef40']:.3f}")
                print(msg, flush=True)
                save(f"exp7_vacuum_policies{tag}.json", rows)


if __name__ == "__main__":
    main()
