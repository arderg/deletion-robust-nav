"""Experiment 12 -- cost of read-only notes on search throughput in real PostgreSQL.

Builds one HNSW table from a trace's initial rows, then runs C concurrent clients for --secs
seconds each, alternating hnsw.drnav_notes off / on, --reps times, and reports queries/s and
latency. Notes are one atomic add per expanded bottom-layer node in a shared counter array, so
the question is contention on hot nodes (the entry region) as clients grow.
"""
import argparse
import multiprocessing as mp
import time

import numpy as np
import psycopg

from common import save
from drnav.workload import Trace
from exp11_pg_replay import vec


def client(args, notes, qs, seed, out):
    conn = psycopg.connect(host=args.host, port=args.port, user="drnavpg", dbname=args.dbname, autocommit=True)
    cur = conn.cursor()
    cur.execute(f"SET hnsw.ef_search = {args.ef}")
    cur.execute(f"SET hnsw.drnav_notes = {'on' if notes else 'off'}")
    rng = np.random.default_rng(seed)
    sql = f"SELECT id FROM {args.table} ORDER BY v <-> %s::vector LIMIT 10"
    for q in qs[:50]:
        cur.execute(sql, (q,))
        cur.fetchall()
    n, lat, t_end = 0, [], time.perf_counter() + args.secs
    while time.perf_counter() < t_end:
        q = qs[rng.integers(len(qs))]
        t0 = time.perf_counter()
        cur.execute(sql, (q,))
        cur.fetchall()
        lat.append(time.perf_counter() - t0)
        n += 1
    out.put((n, float(np.mean(lat)), float(np.percentile(lat, 99))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", required=True)
    ap.add_argument("--clients", default="1,4,8,12")
    ap.add_argument("--secs", type=float, default=20)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--ef", type=int, default=40)
    ap.add_argument("--host", default="/home/drnavpg/run")
    ap.add_argument("--port", type=int, default=5440)
    ap.add_argument("--dbname", default="drnav")
    ap.add_argument("--table", default="t_notes_bench")
    ap.add_argument("--out", default="exp12_notes_overhead.json")
    args = ap.parse_args()

    tr = Trace.load(args.trace)
    X = tr.X.astype(np.float32)
    conn = psycopg.connect(host=args.host, port=args.port, user="drnavpg", dbname=args.dbname, autocommit=True)
    cur = conn.cursor()
    cur.execute(f"DROP TABLE IF EXISTS {args.table}")
    cur.execute(f"CREATE TABLE {args.table} (id int PRIMARY KEY, v vector({X.shape[1]}))")
    with cur.copy(f"COPY {args.table} (id, v) FROM STDIN") as cp:
        for i in tr.initial.tolist():
            cp.write_row((i, vec(X[i])))
    cur.execute("SET max_parallel_maintenance_workers = 4")
    cur.execute(f"CREATE INDEX ON {args.table} USING hnsw (v vector_l2_ops)")
    cur.execute(f"VACUUM ANALYZE {args.table}")
    qs = [vec(q) for q in tr.Q[:5000].astype(np.float32)]
    rows = []
    for c in [int(x) for x in args.clients.split(",")]:
        for rep in range(args.reps):
            for notes in (False, True):
                out = mp.Queue()
                ps = [mp.Process(target=client, args=(args, notes, qs, 1000 * rep + i, out)) for i in range(c)]
                for p in ps:
                    p.start()
                res = [out.get() for _ in ps]
                for p in ps:
                    p.join()
                qps = sum(r[0] for r in res) / args.secs
                row = {"clients": c, "rep": rep, "notes": notes, "qps": qps,
                       "ms_mean": float(np.mean([r[1] for r in res])) * 1000,
                       "ms_p99": float(np.mean([r[2] for r in res])) * 1000}
                rows.append(row)
                print(row, flush=True)
                save(args.out, rows)
    cur.execute(f"DROP TABLE IF EXISTS {args.table}")


if __name__ == "__main__":
    main()
