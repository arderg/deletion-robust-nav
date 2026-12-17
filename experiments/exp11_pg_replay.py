"""Experiment 11 -- replay a workload trace (gen_workload.py) in real PostgreSQL + pgvector.

Needs pgvector with pgvector/patch_pgvector.py + pgvector/patch_payg.py, preloaded
(shared_preload_libraries = 'vector') so searches can leave notes in shared memory.

Every trace event becomes SQL: search = ORDER BY v <-> q LIMIT 10 (hnsw.ef_search = --ef),
insert = INSERT, delete / group delete = DELETE, update = DELETE + INSERT, vacuum = VACUUM
(timed; the drnav INFO lines are kept). Every --eval-every-th search is also scored at the
--eval-ef values against exact top-10 over the live rows, with notes off.

Strategies (VACUUM repair settings):
  stock     pgvector's own repair (search + re-select + back-links for every damaged element)
  cut       drop links to deleted elements only
  fresh     FreshDiskANN's rule inside pgvector: 2-hop pool + selection, no back-links
  greator   Greator's rule inside pgvector: light 2-hop fill below 2 lost links, else fresh
  paygP     pay-as-you-go: notes on; repair the most-noted P% (of the newly damaged count) with
            the fresh rule (search where < 50% of the deleted neighbours' links survive), add-only;
            cut + ledger the rest. Suffixes: _rand (random order, same budget), _noadd (re-select)
  tomb      no VACUUM at all (deleted rows stay as tombstones; the table bloats)
"""
import argparse
import json
import os
import re
import time

import numpy as np
import psycopg

from common import RESULTS, save
from drnav.workload import Trace

GUCS0 = dict(drnav_repair=1, drnav_repair_min=1, drnav_repair_ef=0, drnav_backlinks=1, drnav_expand=1,
             drnav_min_pool=0, drnav_min_live=0, drnav_payg=0, drnav_addonly="off", drnav_payg_random="off",
             drnav_payg_decay=0, drnav_payg_blockorder="off")
FRESH = dict(drnav_repair=5, drnav_backlinks=0, drnav_expand=0)


def strategy_gucs(name):
    g = dict(GUCS0)
    if name in ("stock", "tomb"):
        pass
    elif name == "cut":
        g.update(drnav_repair=0)
    elif name == "fresh":
        g.update(FRESH)
    elif name == "local":
        g.update(drnav_repair=5, drnav_backlinks=1, drnav_expand=1)
    elif name == "fresh_add":
        g.update(FRESH, drnav_addonly="on")
    elif name == "greator":
        g.update(drnav_repair=7, drnav_repair_min=2, drnav_backlinks=0, drnav_expand=0)
    elif name.startswith("payg"):
        m = re.fullmatch(r"payg(\d+)((?:_rand|_noadd|_stock|_blk|_bl)*)", name)
        assert m, name
        g.update(FRESH, drnav_expand=1, drnav_min_live=50, drnav_payg=int(m.group(1)), drnav_addonly="on")
        if "_rand" in m.group(2):
            g.update(drnav_payg_random="on")
        if "_noadd" in m.group(2):
            g.update(drnav_addonly="off")
        if "_blk" in m.group(2):
            g.update(drnav_payg_blockorder="on")
        if re.search(r"_bl(?!k)", m.group(2)):
            g.update(drnav_backlinks=1)
        if "_stock" in m.group(2):
            g.update(drnav_repair=1, drnav_backlinks=1)
    else:
        raise ValueError(name)
    return g


def vec(x):
    return "[" + ",".join(f"{v:.7g}" for v in x) + "]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", required=True)
    ap.add_argument("--strategy", default="stock")
    ap.add_argument("--ef", type=int, default=20, help="hnsw.ef_search of the trace's searches")
    ap.add_argument("--eval-ef", default="10,20,40,80")
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--notes", default="auto", help="on / off / auto (on for payg)")
    ap.add_argument("--host", default="/home/drnavpg/run")
    ap.add_argument("--port", type=int, default=5440)
    ap.add_argument("--dbname", default="drnav")
    ap.add_argument("--table", default="", help="default: one table per run, so runs can go in parallel")
    ap.add_argument("--tag", default="")
    ap.add_argument("--limit-events", type=int, default=0)
    ap.add_argument("--prewarm", action="store_true", help="load the index into shared buffers before each VACUUM (untimed)")
    ap.add_argument("--vacuum-verbose", action="store_true", help="VACUUM (VERBOSE); keep its buffer and WAL usage lines")
    args = ap.parse_args()

    tr = Trace.load(args.trace)
    X = tr.X.astype(np.float32)
    tr.X = None                        # keep one copy (float32): the 1M/480K replays ran out of memory
    xn = (X ** 2).sum(1)
    effs = [int(e) for e in args.eval_ef.split(",") if e]
    gucs = strategy_gucs(args.strategy)
    notes = args.strategy.startswith("payg") if args.notes == "auto" else args.notes == "on"
    base = os.path.splitext(os.path.basename(args.trace))[0].replace("trace_", "")
    out = f"exp11_{base}_ef{args.ef}_{args.strategy}{args.tag}.json"
    T = args.table or re.sub(r"\W", "_", f"t_{base}_{args.strategy}{args.tag}")[:60]

    conn = psycopg.connect(host=args.host, port=args.port, user="drnavpg", dbname=args.dbname, autocommit=True)
    infos = []
    conn.add_notice_handler(lambda d: infos.append(d.message_primary))
    cur = conn.cursor()
    cur.execute(f"DROP TABLE IF EXISTS {T}")
    cur.execute(f"CREATE TABLE {T} (id int PRIMARY KEY, v vector({X.shape[1]})) WITH (autovacuum_enabled = false)")
    t0 = time.perf_counter()
    with cur.copy(f"COPY {T} (id, v) FROM STDIN") as cp:
        for i in tr.initial.tolist():
            cp.write_row((i, vec(X[i])))
    cur.execute("SET max_parallel_maintenance_workers = 4")
    cur.execute(f"CREATE INDEX {T}_hnsw ON {T} USING hnsw (v vector_l2_ops) WITH (m = 16, ef_construction = 64)")
    cur.execute("SET max_parallel_maintenance_workers = 0")
    cur.execute(f"VACUUM ANALYZE {T}")
    build_s = time.perf_counter() - t0
    for k, v in gucs.items():
        cur.execute(f"SET hnsw.{k} = {v}")
    cur.execute(f"SET hnsw.ef_search = {args.ef}")
    cur.execute(f"SET hnsw.drnav_notes = {'on' if notes else 'off'}")
    print(f"[{args.strategy}] built {len(tr.initial)} rows in {build_s:.1f}s; notes {notes}; {gucs}", flush=True)

    alive = np.zeros(len(X), bool)
    alive[tr.initial] = True
    SQL_S = f"SELECT id FROM {T} ORDER BY v <-> %s::vector LIMIT 10"
    rows, nq, hit, scored = [], 0, 0, 0
    lat = []
    ehit = {e: 0 for e in effs}
    elat = {e: 0.0 for e in effs}
    t_ins = t_del = 0.0
    n_vac = 0
    tstart = time.perf_counter()
    for k, (op, a) in enumerate(tr.events()):
        if args.limit_events and k >= args.limit_events:
            break
        if op == "search":
            q = tr.Q[a[0]].astype(np.float32)
            qs = vec(q)
            t1 = time.perf_counter()
            cur.execute(SQL_S, (qs,))
            ids = [r[0] for r in cur.fetchall()]
            lat.append(time.perf_counter() - t1)
            nq += 1
            if nq % args.eval_every == 0:
                d = xn - 2 * X @ q
                d[~alive] = np.inf
                truth = set(np.argpartition(d, 10)[:10].tolist())
                hit += len(set(ids) & truth)
                scored += 1
                if notes:
                    cur.execute("SET hnsw.drnav_notes = off")
                for e in effs:
                    cur.execute(f"SET hnsw.ef_search = {e}")
                    t1 = time.perf_counter()
                    cur.execute(SQL_S, (qs,))
                    elat[e] += time.perf_counter() - t1
                    ehit[e] += len({r[0] for r in cur.fetchall()} & truth)
                cur.execute(f"SET hnsw.ef_search = {args.ef}")
                if notes:
                    cur.execute("SET hnsw.drnav_notes = on")
        elif op == "insert":
            i = int(a[0])
            t1 = time.perf_counter()
            cur.execute(f"INSERT INTO {T} VALUES (%s, %s::vector)", (i, vec(X[i])))
            t_ins += time.perf_counter() - t1
            alive[i] = True
        elif op in ("delete", "group_delete"):
            t1 = time.perf_counter()
            cur.execute(f"DELETE FROM {T} WHERE id = ANY(%s)", (a.tolist(),))
            t_del += time.perf_counter() - t1
            alive[a] = False
        elif op == "update":
            o, n = int(a[0]), int(a[1])
            t1 = time.perf_counter()
            cur.execute(f"DELETE FROM {T} WHERE id = %s", (o,))
            cur.execute(f"INSERT INTO {T} VALUES (%s, %s::vector)", (n, vec(X[n])))
            t_ins += time.perf_counter() - t1
            alive[o], alive[n] = False, True
        elif op == "vacuum":
            n_vac += 1
            infos.clear()
            vac_s = 0.0
            if args.strategy != "tomb":
                if args.prewarm:
                    cur.execute(f"SELECT pg_prewarm('{T}_hnsw')")
                t1 = time.perf_counter()
                cur.execute(f"VACUUM (VERBOSE) {T}" if args.vacuum_verbose else f"VACUUM {T}")
                vac_s = time.perf_counter() - t1
            cur.execute(f"SELECT pg_relation_size('{T}_hnsw'), pg_relation_size('{T}')")
            isz, tsz = cur.fetchone()
            drn = [m for m in infos if m.startswith("drnav")]
            drn += [ln.strip() for m in infos for ln in m.splitlines() if "buffer usage" in ln or "WAL usage" in ln]
            row = {"vacuum": n_vac, "vacuum_s": vac_s, "recall_trace": hit / max(1, 10 * scored),
                   "ms_per_query": 1000 * float(np.mean(lat)) if lat else None,
                   "ms_p95": 1000 * float(np.percentile(lat, 95)) if lat else None,
                   "eval": {str(e): [ehit[e] / max(1, 10 * scored), 1000 * elat[e] / max(1, scored)] for e in effs},
                   "insert_s": t_ins, "delete_s": t_del, "index_bytes": isz, "table_bytes": tsz,
                   "live": int(alive.sum()), "drnav": drn, "wall_s": time.perf_counter() - tstart}
            rows.append(row)
            print(f"[{args.strategy:12s} v{n_vac:2d} {row['wall_s']:6.0f}s] vacuum {vac_s:6.2f}s "
                  f"recall {row['recall_trace']:.3f} "
                  + " ".join(f"ef{e} {row['eval'][str(e)][0]:.3f}" for e in effs)
                  + f" ms/q {row['ms_per_query']:.3f} | {' | '.join(drn)[:160]}", flush=True)
            hit = scored = 0
            lat = []
            ehit = {e: 0 for e in effs}
            elat = {e: 0.0 for e in effs}
            save(out, {"args": vars(args), "gucs": gucs, "build_s": build_s, "rows": rows})
    save(out, {"args": vars(args), "gucs": gucs, "build_s": build_s, "rows": rows})
    cur.execute(f"DROP TABLE IF EXISTS {T}")


if __name__ == "__main__":
    main()
