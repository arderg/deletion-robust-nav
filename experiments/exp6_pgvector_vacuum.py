"""Experiment 6 -- is pgvector's HNSW delete path a real bottleneck?

PostgreSQL 17 + pgvector 0.8.7, HNSW (m=16, ef_construction=64), autovacuum off.
For each deletion fraction, on a freshly built index:
  recall@10 before deletion, after DELETE (dead tuples still in the graph), after VACUUM,
  and after REINDEX; wall time of VACUUM and REINDEX (both single-process).
Kill signal for the project: VACUUM much cheaper than REINDEX at every fraction, or
recall after DELETE without VACUUM already matching REINDEX.
"""
import argparse
import time

import numpy as np
import psycopg

from common import save, vectors
from drnav.simulate import exact_knn

DEL_FRACS = [0.01, 0.05, 0.10, 0.20]
EFS = [40, 100]


def vec(x):
    return "[" + ",".join(f"{v:.6g}" for v in x) + "]"


def recall(cur, Q, gt):
    out = {}
    for ef in EFS:
        cur.execute(f"SET hnsw.ef_search = {ef}")
        hit, t0 = 0, time.perf_counter()
        for q, g in zip(Q, gt):
            cur.execute("SELECT id FROM items ORDER BY v <-> %s::vector LIMIT 10", (vec(q),))
            hit += len({r[0] for r in cur.fetchall()} & set(g.tolist()))
        out[f"recall@ef{ef}"] = hit / (10 * len(Q))
        out[f"ms_per_query@ef{ef}"] = 1000 * (time.perf_counter() - t0) / len(Q)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="sift")
    ap.add_argument("--n", type=int, default=100000)
    ap.add_argument("--host", default="/home/drnavpg/run")
    args = ap.parse_args()
    X, Q = vectors(args.data, args.n)
    n = len(X)
    tag = f"_{args.data}{n // 1000}k"
    conn = psycopg.connect(host=args.host, user="drnavpg", dbname="postgres", autocommit=True)
    cur = conn.cursor()
    cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
    cur.execute("SET enable_seqscan = off")
    cur.execute("SET max_parallel_maintenance_workers = 0")
    alive0 = np.ones(n, bool)
    gt0 = exact_knn(X, alive0, Q, 10)
    rows = []
    for p in DEL_FRACS:
        cur.execute("DROP TABLE IF EXISTS items")
        cur.execute(f"CREATE TABLE items (id int PRIMARY KEY, v vector({X.shape[1]})) WITH (autovacuum_enabled = false)")
        with cur.copy("COPY items (id, v) FROM STDIN") as cp:
            for i, x in enumerate(X):
                cp.write_row((i, vec(x)))
        t0 = time.perf_counter()
        cur.execute("CREATE INDEX items_hnsw ON items USING hnsw (v vector_l2_ops)")
        build_s = time.perf_counter() - t0
        cur.execute("SELECT pg_relation_size('items_hnsw')")
        size0 = cur.fetchone()[0]
        row = {"data": args.data, "n": n, "del_frac": p, "build_seconds": build_s, "index_bytes": size0,
               **{f"base_{k}": v for k, v in recall(cur, Q, gt0).items()}}
        m = int(round(p * n))
        dele = np.random.default_rng(1000).choice(n, m, replace=False)
        alive = alive0.copy()
        alive[dele] = False
        gt = exact_knn(X, alive, Q, 10)
        cur.execute("DELETE FROM items WHERE id = ANY(%s)", (dele.tolist(),))
        row.update({f"dead_{k}": v for k, v in recall(cur, Q, gt).items()})
        t0 = time.perf_counter()
        cur.execute("VACUUM items")
        row["vacuum_seconds"] = time.perf_counter() - t0
        row.update({f"vacuum_{k}": v for k, v in recall(cur, Q, gt).items()})
        t0 = time.perf_counter()
        cur.execute("REINDEX INDEX items_hnsw")
        row["reindex_seconds"] = time.perf_counter() - t0
        row.update({f"reindex_{k}": v for k, v in recall(cur, Q, gt).items()})
        rows.append(row)
        print(f"p={p:.2f} build={build_s:.0f}s vacuum={row['vacuum_seconds']:.1f}s reindex={row['reindex_seconds']:.1f}s "
              f"R@ef40 base={row['base_recall@ef40']:.3f} dead={row['dead_recall@ef40']:.3f} "
              f"vac={row['vacuum_recall@ef40']:.3f} reidx={row['reindex_recall@ef40']:.3f}", flush=True)
        save(f"exp6_pgvector_vacuum{tag}.json", rows)


if __name__ == "__main__":
    main()
