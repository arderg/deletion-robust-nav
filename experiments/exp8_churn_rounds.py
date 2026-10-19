"""Experiment 8 -- does skipping VACUUM repair compound over repeated churn?

exp7 measures one deletion batch. Here one index lives through R rounds of
UPDATE-style churn: delete a fraction of the live rows (random, or whole k-means
clusters), VACUUM under a repair policy (patched pgvector, see exp7), then re-insert
the same vectors under fresh ids. Recall is measured after every VACUUM (against
the surviving set) and after every re-insert (against the full set), alongside the
VACUUM time. Kill signal for the selective-repair direction: prune-only stays within
~0.005 of stock after all rounds.
"""
import argparse
import time

import numpy as np
import psycopg

from common import save, vectors
from drnav.simulate import exact_knn
from exp6_pgvector_vacuum import vec
from exp7_vacuum_policies import deletion, mix, recall, relatedness, reset_policy, set_policy, timed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="sift")
    ap.add_argument("--n", type=int, default=100000)
    ap.add_argument("--queries", type=int, default=1000)
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--frac", type=float, default=0.05)
    ap.add_argument("--patterns", default="random,cluster")
    ap.add_argument("--policies", default="stock,prune,min4")
    ap.add_argument("--host", default="/home/drnavpg/run")
    ap.add_argument("--dbname", default="postgres")
    ap.add_argument("--suffix", default="", help="appended to the output file name")
    args = ap.parse_args()
    X, Q = vectors(args.data, args.n, n_queries=args.queries)
    n = len(X)
    tag = f"_{args.data}{n // 1000}k" + ("" if args.dbname == "postgres" else f"_{args.dbname}")
    tag += "" if args.frac == 0.05 else f"_f{args.frac:g}"
    tag += args.suffix
    notes = []
    conn = psycopg.connect(host=args.host, user="drnavpg", dbname=args.dbname, autocommit=True)
    conn.add_notice_handler(lambda d: notes.append(d.message_primary))
    cur = conn.cursor()
    cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
    cur.execute("SET enable_seqscan = off")
    cur.execute("DROP TABLE IF EXISTS base")
    cur.execute(f"CREATE TABLE base (id int, v vector({X.shape[1]}))")
    with cur.copy("COPY base (id, v) FROM STDIN") as cp:
        for i, x in enumerate(X):
            cp.write_row((i, vec(x)))
    alive0 = np.ones(n, bool)
    gt0 = exact_knn(X, alive0, Q, 10)
    nn0 = gt0[:, 0]
    m = int(round(args.frac * n))
    rows = []
    for kind in args.patterns.split(","):
        # the same deletion sequence for every policy: round r deletes batches[r]
        if kind == "cluster":
            order = deletion("cluster", X, n)
            batches = [np.roll(order, -r * m)[:m] for r in range(args.rounds)]
        elif kind.startswith("mix"):
            # a share F of each batch as the next whole clusters, the rest random
            order = deletion("cluster", X, n)
            mc = int(round(float(kind[3:]) * m))
            rng = np.random.default_rng(3000)
            batches = [mix(np.roll(order, -r * mc)[:mc], n, m, rng) for r in range(args.rounds)]
        else:
            rng = np.random.default_rng(2000)
            batches = [rng.choice(n, m, replace=False) for _ in range(args.rounds)]
        rel = relatedness(X, batches[0])
        print(f"[{kind}] relatedness {rel[1]:.2f} (deleted-neighbour share {rel[0]:.2f})", flush=True)
        gts = []
        for b in batches:
            alive = alive0.copy()
            alive[b] = False
            gts.append((exact_knn(X, alive, Q, 10), {"": np.ones(len(Q), bool), "_affected": ~alive[nn0]}))
        full = {"": np.ones(len(Q), bool), "_affected": np.zeros(len(Q), bool)}
        for pname in args.policies.split(","):
            cur.execute("DROP TABLE IF EXISTS items")
            cur.execute("CREATE TABLE items WITH (autovacuum_enabled = false) AS SELECT * FROM base")
            cur.execute("ALTER TABLE items ADD PRIMARY KEY (id)")
            cur.execute("SET max_parallel_maintenance_workers = 4")
            cur.execute("CREATE INDEX items_hnsw ON items USING hnsw (v vector_l2_ops)")
            cur.execute("SET max_parallel_maintenance_workers = 0")
            cur.execute("ANALYZE items")
            cur_id = np.arange(n)
            base = {"data": args.data, "n": n, "pattern": kind, "frac": args.frac, "policy": pname}
            rows.append({**base, "round": 0, **{f"reinsert_{k}": v for k, v in recall(cur, Q, gt0, full, n).items()}})
            for r, b in enumerate(batches, 1):
                gt, subsets = gts[r - 1]
                cur.execute("DELETE FROM items WHERE id = ANY(%s)", (cur_id[b].tolist(),))
                set_policy(cur, pname)
                notes.clear()
                row = {**base, "round": r, "vacuum_seconds": timed(cur, "VACUUM items")}
                reset_policy(cur)
                info = [s for s in notes if s.startswith("drnav:")]
                if info:
                    w = info[-1].split()
                    row["repaired"], row["pruned"] = int(w[2]), int(w[4])
                    for k in ("local", "fallback"):
                        if k in w:
                            row[k] = int(w[w.index(k) + 1])
                row.update({f"vacuum_{k}": v for k, v in recall(cur, Q, gt, subsets, n).items()})
                cur_id[b] = b + r * n
                row["reinsert_seconds"] = timed(
                    cur, "INSERT INTO items SELECT id + %s, v FROM base WHERE id = ANY(%s)", (r * n, b.tolist()))
                row.update({f"reinsert_{k}": v for k, v in recall(cur, Q, gt0, full, n).items()})
                cur.execute("SELECT pg_relation_size('items_hnsw')")
                row["index_bytes"] = cur.fetchone()[0]
                rows.append(row)
                print(f"[{kind} {pname:5s} r={r:2d}] vacuum={row['vacuum_seconds']:6.1f}s "
                      f"rep={row.get('repaired', -1)} pruned={row.get('pruned', -1)} "
                      f"R@40 vac={row['vacuum_recall@ef40']:.3f} aff={row['vacuum_recall_affected@ef40']:.3f} "
                      f"reins={row['reinsert_recall@ef40']:.3f} R@100={row['reinsert_recall@ef100']:.3f} "
                      f"insert={row['reinsert_seconds']:.1f}s", flush=True)
                save(f"exp8_churn_rounds{tag}.json", rows)
            # end-of-run reference: what a REINDEX of the churned table gives
            t = timed(cur, "REINDEX INDEX items_hnsw")
            ref = recall(cur, Q, gt0, full, n)
            rows.append({**base, "round": "reindex", "reindex_seconds": t,
                         **{f"reinsert_{k}": v for k, v in ref.items()}})
            print(f"[{kind} {pname:5s}] REINDEX {t:.1f}s R@40={ref['recall@ef40']:.3f}", flush=True)
            save(f"exp8_churn_rounds{tag}.json", rows)


if __name__ == "__main__":
    main()
