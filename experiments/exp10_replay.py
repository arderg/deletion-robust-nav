"""Experiment 10 -- replay a workload trace (drnav.workload, gen_workload.py) under one repair strategy.

Simulated pgvector semantics on the bottom HNSW layer (degree R=32): deletes are tombstones
(routable, never returned) until the next VACUUM physically removes them and repairs the items
that linked to them; inserts search (ef 64), prune and add back-links, re-pruning a neighbour
that overflows. Strategies at each VACUUM:
  search      stock pgvector: search + prune every damaged item
  borrow      FreshDiskANN: prune over the deleted neighbours' links
  borrow_add  borrow, keeping surviving links (fills only the lost slots)
  greator     below 2 lost links one link from each deleted neighbour, else borrow
  cut         drop dead links only
  payg        cut now; damaged items stay in a ledger with their borrow candidates; searches and
              inserts note the ledger items they expand; each VACUUM also spends --budget x the
              repair cost `search` paid at that VACUUM on the most-noted items (borrow_add, or
              search_add where less than half of the deleted neighbours' links survive)
  payg_rand   payg upgrading random ledger items
  payg_hot    pgvector-shaped payg: searches and inserts note EVERY node they expand (a shared
              counter sketch); at VACUUM the damaged items and the old ledger are ranked by those
              notes; within the budget, newly damaged items get borrow_add while their deleted
              neighbours' links are still readable, old ledger items get search_add; the rest of
              the new damage is cut and joins the ledger (no candidates stored)
  payg_hot_rand  payg_hot with a random order (matched-budget control)
  cleann      CleANN-style: a search or insert that expands a live node with not-yet-vacuumed
              deleted neighbours repairs it on the spot (borrow); VACUUM cuts what is left.
              Repairs inside reads are counted as writes in the read path
  tomb        never repair or remove: deleted items stay routable tombstones
Run `search` first: payg reads its per-VACUUM costs. Cost = distance computations, split into
repair, insert and query work. Pass: payg matches borrow_add's recall over the trace at a
clear fraction of its repair cost, and beats payg_rand.
"""
import argparse
import json
import os
import time
from collections import Counter

import numpy as np

from common import RESULTS, save
from drnav import graphs
from drnav.simulate import beam_search
from drnav.workload import Trace, nn_scale

R, EF = 32, 64
STRATEGIES = ["search", "cut", "borrow", "borrow_add", "greator", "payg", "payg_rand", "payg_hot",
              "payg_hot_rand", "cleann", "tomb"]


def prune(X, u, cands):
    out = graphs.robust_prune(X, u, cands, 1.0, R)
    return out, len(set(cands) - {u}) * (1 + len(out))


class Index:
    def __init__(self, tr, strategy, L, budgets, seed, hubs=0):
        self.X, self.s, self.L, self.budgets = tr.X, strategy, L, budgets
        N = len(self.X)
        self.xn = (self.X ** 2).sum(1)
        self.adj = [np.zeros(0, np.int64) for _ in range(N)]
        ids = tr.initial
        sub, e = graphs.faiss_hnsw0(self.X[ids], 16)
        for j, nb in enumerate(sub):
            self.adj[ids[j]] = ids[np.asarray(nb, np.int64)]
        self.graph = np.zeros(N, bool)   # physically in the index
        self.graph[ids] = True
        self.vis = self.graph.copy()     # in the index and not deleted
        self.entry = int(ids[e])
        # upper-layer stand-in: each search starts at the nearest of `hubs` live nodes
        self.hrng = np.random.default_rng(seed + 101)
        self.hubs = self.hrng.choice(ids, hubs, replace=False) if hubs else None
        self.pending = []
        self.cost = Counter()
        self.ledger = {}                 # payg: item -> (borrow candidates, wiped out)
        self.notes = Counter()
        self.rng = np.random.default_rng(seed)
        self.n_vacuum = 0
        self.tomb = np.zeros(N, bool)    # cleann: deleted but still in the graph
        self.read_writes = 0             # cleann: repairs done inside searches / inserts
        self.hot = strategy.startswith("payg_hot")

    def wants_trace(self):
        return self.hot or self.s == "cleann" or bool(self.ledger)

    def note(self, trace):
        if self.hot:
            self.notes.update(trace)
        elif self.s == "cleann":
            for u in trace:
                if self.vis[u] and self.tomb[self.adj[u]].any():
                    self.clean(u)
        elif self.ledger:
            self.notes.update(u for u in trace if u in self.ledger)

    def clean(self, u):
        dead = self.adj[u][self.tomb[self.adj[u]]]
        cands = [v for p in dead for v in self.adj[p].tolist() if self.vis[v] and v != u]
        self.adj[u] = self.adj[u][~self.tomb[self.adj[u]]]
        before = self.cost["repair"]
        self.relink(u, cands, False)
        self.cost["read_repair"] += self.cost["repair"] - before
        self.cost["repair"] = before
        self.read_writes += 1

    def start(self, q):
        """entry for a search from q, and the distance computations spent choosing it"""
        if self.hubs is None:
            return self.entry, 0
        h = self.hubs
        return int(h[((self.X[h] - q) ** 2).sum(1).argmin()]), len(h)

    def fix_hubs(self):
        if self.hubs is None:
            return
        bad = ~self.graph[self.hubs]
        if bad.any():
            live = np.flatnonzero(self.graph)
            self.hubs[bad] = self.hrng.choice(live, int(bad.sum()), replace=False)

    def search(self, q, k=10, note=True, L=None):
        trace = [] if note and self.wants_trace() else None
        e, h = self.start(q)
        ids, nd = beam_search(self.X, self.adj, q, e, k, L or self.L, self.vis, self.graph, trace)
        nd += h
        if trace:
            self.note(trace)
        return ids, nd

    def exact(self, q, k=10):
        d = self.xn - 2 * self.X @ q
        d[~self.vis] = np.inf
        return np.argpartition(d, k)[:k]

    def insert(self, i):
        trace = [] if self.wants_trace() else None
        e, h = self.start(self.X[i])
        ids, k = beam_search(self.X, self.adj, self.X[i], e, EF, EF, self.vis, self.graph, trace)
        k += h
        if trace:
            self.note(trace)
        self.adj[i], k2 = prune(self.X, i, ids)
        self.cost["insert"] += k + k2
        self.graph[i] = self.vis[i] = True
        for v in self.adj[i].tolist():
            if len(self.adj[v]) < R:
                self.adj[v] = np.append(self.adj[v], i)
            else:
                self.adj[v], k3 = prune(self.X, v, self.adj[v].tolist() + [i])
                self.cost["insert"] += k3

    def delete(self, ids):
        self.vis[ids] = False
        self.tomb[ids] = True
        self.pending.extend(int(i) for i in ids)

    def relink(self, u, cands, add):
        out, k = prune(self.X, u, list(set(cands) | set(self.adj[u].tolist())))
        if add:
            have = set(self.adj[u].tolist())
            new = [v for v in out.tolist() if v not in have][:max(0, R - len(have))]
            out = np.append(self.adj[u], new).astype(np.int64)
        self.adj[u] = out
        self.cost["repair"] += k

    def search_relink(self, u, add):
        e, h = self.start(self.X[u])
        ids, k = beam_search(self.X, self.adj, self.X[u], e, EF, EF, self.vis, self.graph)
        k += h
        self.cost["repair"] += k
        self.relink(u, ids, add)

    def vacuum(self):
        if self.s == "tomb":
            self.n_vacuum += 1
            return 0, 0
        if self.hot:
            return self.vacuum_hot()
        dead = np.zeros(len(self.X), bool)
        dead[self.pending] = True
        live = self.graph & ~dead
        start = self.cost["repair"]
        damaged = [u for u in np.flatnonzero(live) if dead[self.adj[u]].any()]
        info = {}
        for u in damaged:
            per = [self.adj[p][live[self.adj[p]] & (self.adj[p] != u)] for p in self.adj[u][dead[self.adj[u]]]]
            links = np.concatenate([self.adj[p] for p in self.adj[u][dead[self.adj[u]]]])
            info[u] = (per, live[links].mean() < 0.5 if len(links) else True)
            self.adj[u] = self.adj[u][~dead[self.adj[u]]]
        for p in self.pending:
            self.adj[p] = np.zeros(0, np.int64)
        self.graph[dead] = False
        self.tomb[dead] = False
        if not self.graph[self.entry]:
            ids = np.flatnonzero(self.graph)
            self.entry = int(ids[((self.X[ids] - self.X[self.entry]) ** 2).sum(1).argmin()])
        self.fix_hubs()
        for u in damaged:
            per, wiped = info[u]
            cands = np.unique(np.concatenate(per)) if per else np.zeros(0, np.int64)
            if self.s == "search":
                self.search_relink(u, False)
            elif self.s in ("borrow", "borrow_add"):
                self.relink(u, cands, self.s == "borrow_add")
            elif self.s == "greator":
                if len(per) < 2:
                    for nb in per:
                        nb = nb[~np.isin(nb, self.adj[u])]
                        if len(nb):
                            self.adj[u] = np.append(self.adj[u], nb[((self.X[nb] - self.X[u]) ** 2).sum(1).argmin()])
                            self.cost["repair"] += len(nb)
                else:
                    self.relink(u, cands, False)
            elif self.s.startswith("payg"):
                old = self.ledger.get(u)
                self.ledger[u] = (np.union1d(old[0], cands) if old else cands, wiped or (old is not None and old[1]))
        for p in self.pending:
            self.ledger.pop(p, None)
        if self.s.startswith("payg"):
            budget = self.budgets[self.n_vacuum] if self.n_vacuum < len(self.budgets) else 0
            if self.s == "payg":
                order = [u for u, _ in self.notes.most_common() if u in self.ledger]
            else:
                order = self.rng.permutation(sorted(self.ledger)).tolist()
            spent = self.cost["repair"]
            for u in order:
                if self.cost["repair"] - spent >= budget:
                    break
                cands, wiped = self.ledger.pop(u)
                if wiped:
                    self.search_relink(u, True)
                else:
                    self.relink(u, cands[self.graph[cands]], True)
            self.notes.clear()
        self.pending = []
        self.n_vacuum += 1
        return len(damaged), self.cost["repair"] - start

    def vacuum_hot(self):
        """payg_hot: rank damaged + ledger items by the window's notes, repair the top ones
        within the budget (borrow_add for new damage, search_add for old), cut the rest."""
        dead = np.zeros(len(self.X), bool)
        dead[self.pending] = True
        live = self.graph & ~dead
        start = self.cost["repair"]
        damaged = [u for u in np.flatnonzero(live) if dead[self.adj[u]].any()]
        new = set(damaged)
        pool = list(new | (set(self.ledger) - set(self.pending)))
        if self.s == "payg_hot":
            pool.sort(key=lambda u: -self.notes.get(u, 0))
        else:
            pool = self.rng.permutation(pool).tolist()
        budget = self.budgets[self.n_vacuum] if self.n_vacuum < len(self.budgets) else 0
        info = {}
        for u in damaged:   # borrow candidates, read before the deleted items go away
            links = np.concatenate([self.adj[p] for p in self.adj[u][dead[self.adj[u]]]])
            ok = live[links] & (links != u)
            info[u] = (np.unique(links[ok]), live[links].mean() < 0.5 if len(links) else True)
        spent0 = self.cost["repair"]
        for u in damaged:
            self.adj[u] = self.adj[u][~dead[self.adj[u]]]
        for p in self.pending:
            self.adj[p] = np.zeros(0, np.int64)
            self.ledger.pop(p, None)
        self.graph[dead] = False
        self.tomb[dead] = False
        if not self.graph[self.entry]:
            ids = np.flatnonzero(self.graph)
            self.entry = int(ids[((self.X[ids] - self.X[self.entry]) ** 2).sum(1).argmin()])
        self.fix_hubs()
        for u in pool:
            if self.cost["repair"] - spent0 >= budget:
                break
            self.ledger.pop(u, None)
            new.discard(u)
            if u in info and not info[u][1]:
                c = info[u][0]
                self.relink(u, c[self.graph[c]], True)
            else:
                self.search_relink(u, True)
        for u in new:
            self.ledger[u] = None
        self.notes.clear()
        self.pending = []
        self.n_vacuum += 1
        return len(damaged), self.cost["repair"] - start


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", required=True)
    ap.add_argument("--strategy", default="search", choices=STRATEGIES)
    ap.add_argument("--L", type=int, default=16)
    ap.add_argument("--budget", type=float, default=0.10)
    ap.add_argument("--eval-every", type=int, default=5, help="score every k-th trace search")
    ap.add_argument("--uniform", type=int, default=300, help="uniform probes after each VACUUM")
    ap.add_argument("--eval-L", default="10,16,24,40", help="extra L values scored on the eval searches "
                    "(no notes), for recall-vs-work curves")
    ap.add_argument("--hubs", type=int, default=0, help="upper-layer stand-in: start each search at the nearest "
                    "of this many live nodes (0 = single entry point)")
    ap.add_argument("--out-tag", default="", help="suffix for the output file name")
    args = ap.parse_args()

    tr = Trace.load(args.trace)
    tag = os.path.splitext(os.path.basename(args.trace))[0].replace("trace_", "") + f"_L{args.L}"
    budgets = []
    evalL = [int(x) for x in args.eval_L.split(",") if x]
    if args.strategy.startswith("payg"):
        with open(os.path.join(RESULTS, f"exp10_{tag}_search{args.out_tag}.json")) as fh:
            budgets = [args.budget * r["repair_vacuum"] for r in json.load(fh) if r.get("repair_vacuum") is not None]
    ix = Index(tr, args.strategy, args.L, budgets, seed=1, hubs=args.hubs)
    prng = np.random.default_rng(7)
    eps = 0.5 * nn_scale(tr.X, prng)
    rows, hit, scored, qd, nq, t0 = [], 0, 0, 0, 0, time.time()
    lhit, ldist = Counter(), Counter()
    out = f"exp10_{tag}_{args.strategy}{args.out_tag}.json"
    for op, a in tr.events():
        if op == "search":
            q = tr.Q[a[0]]
            ids, nd = ix.search(q)
            qd, nq = qd + nd, nq + 1
            if nq % args.eval_every == 0:
                truth = set(ix.exact(q).tolist())
                hit += len(set(ids) & truth)
                scored += 1
                for Lx in evalL:
                    ids2, nd2 = ix.search(q, note=False, L=Lx)
                    lhit[Lx] += len(set(ids2) & truth)
                    ldist[Lx] += nd2
        elif op == "insert":
            ix.insert(int(a[0]))
        elif op in ("delete", "group_delete"):
            ix.delete(a)
        elif op == "update":
            ix.delete(a[:1])
            ix.insert(int(a[1]))
        elif op == "vacuum":
            nd_, rc = ix.vacuum()
            vis = np.flatnonzero(ix.vis)
            uh = 0
            for i in prng.choice(vis, args.uniform, replace=False):
                g = prng.standard_normal(tr.X.shape[1])
                q = tr.X[i] + eps * g / np.linalg.norm(g)
                uh += len(set(ix.search(q, note=False)[0]) & set(ix.exact(q).tolist()))
            row = {"vacuum": ix.n_vacuum, "damaged": nd_, "repair_vacuum": rc, "repair": ix.cost["repair"],
                   "insert": ix.cost["insert"], "recall_trace": hit / max(1, 10 * scored),
                   "recall_uniform": uh / (10 * args.uniform), "query_dists": qd / max(1, nq),
                   "ledger": len(ix.ledger), "live": int(ix.vis.sum()), "read_writes": ix.read_writes, "read_repair": ix.cost["read_repair"],
                   "degree": float(np.mean([len(ix.adj[u]) for u in vis])),
                   "evalL": {str(Lx): [lhit[Lx] / max(1, 10 * scored), ldist[Lx] / max(1, scored)] for Lx in evalL}}
            rows.append(row)
            print(f"[{args.strategy:10s} v{ix.n_vacuum:2d} {time.time() - t0:5.0f}s] damaged {nd_:5d} "
                  f"repair {rc:9d} recall trace {row['recall_trace']:.3f} uniform {row['recall_uniform']:.3f} "
                  f"dists/q {row['query_dists']:.0f} ledger {row['ledger']}", flush=True)
            hit = scored = qd = nq = 0
            lhit.clear()
            ldist.clear()
            save(out, rows)
    save(out, rows)


if __name__ == "__main__":
    main()
