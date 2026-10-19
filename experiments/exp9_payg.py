"""Experiment 9 -- pay-as-you-go repair: a cheap fix now, upgrades later where searches go.

Python simulation on the bottom layer of a faiss HNSW graph (M=16, degree 32): one batch of
physical deletions (osu!: whole mappers), then rounds of searches drawn by popularity (osu!
play count ** --skew; 0 = uniform), with an upkeep pass after each round. Strategies:
  upfront    repair every damaged item right after the deletions, nothing later:
             cut (drop dead links only), cut_rw (+ one random-walk link), greator (below 2
             lost links one link from each deleted neighbour, else borrow), borrow
             (FreshDiskANN: 2-hop pool + pruning), search (stock pgvector: search + pruning)
  payg       cut_rw now; after each round, spend --budget x the cost of `search` on the damaged
             items the round's searches expanded most often: borrow, or search where less than
             half of the deleted neighbours' links survive
  payg_cut   payg without the random-walk link
  payg_rand  payg spending the same budget on random damaged items (no search evidence)
Cost = distance computations. Pass: payg reaches borrow's popularity-weighted recall at a
clear fraction of its cost, and beats payg_rand.
"""
import argparse
import os
from collections import Counter

import numpy as np

from common import BOBERT, OSU_IDS, save, vectors
from drnav import graphs
from drnav.simulate import beam_search, exact_knn
from exp3_retrieval import entry_for
from exp7_vacuum_policies import deletion

R, EF = 32, 64
UPFRONT = ["search", "cut", "cut_rw", "greator", "borrow", "borrow_add", "search_add"]
PAYG = ["payg", "payg_cut", "payg_rand"]


def prune(X, u, cands):
    """pgvector's neighbour selection (the HNSW heuristic = RobustPrune with alpha 1) and its cost."""
    out = graphs.robust_prune(X, u, cands, 1.0, R)
    n = len(set(cands) - {u})
    return out, n * (1 + len(out))


class Repair:
    def __init__(self, X, adj0, alive, entry, rng):
        self.X, self.adj0, self.alive, self.entry, self.rng = X, adj0, alive, entry, rng
        self.adj = [nb[alive[nb]] if alive[u] else np.zeros(0, np.int64) for u, nb in enumerate(adj0)]
        self.cost = 0

    def dead(self, u):
        nb = self.adj0[u]
        return nb[~self.alive[nb]]

    def walk(self, u, steps=3):
        """Link u to where a short random walk from it ends (from the entry point if u has no links)."""
        v = u if len(self.adj[u]) else self.entry
        for _ in range(steps):
            if len(self.adj[v]) == 0:
                break
            v = int(self.rng.choice(self.adj[v]))
        if v != u and v not in self.adj[u]:
            self.adj[u] = np.append(self.adj[u], v)

    def light(self, u):
        for p in self.dead(u):
            nb = self.adj0[p][self.alive[self.adj0[p]]]
            nb = nb[(nb != u) & ~np.isin(nb, self.adj[u])]
            if len(nb):
                self.adj[u] = np.append(self.adj[u], nb[((self.X[nb] - self.X[u]) ** 2).sum(1).argmin()])
                self.cost += len(nb)

    def relink(self, u, cands, add):
        """Re-prune u's links over cands, or with add=True keep every surviving link and use the
        pruning rule only to pick new ones, up to u's degree before the deletions."""
        out, k = prune(self.X, u, list(set(cands) | set(self.adj[u].tolist())))
        if add:
            new = [v for v in out if v not in set(self.adj[u].tolist())]
            out = np.append(self.adj[u], new[:max(0, len(self.adj0[u]) - len(self.adj[u]))]).astype(np.int64)
        self.adj[u] = out
        self.cost += k

    def borrow(self, u, add=False):
        c = set()
        for p in self.dead(u):
            c.update(v for v in self.adj0[p].tolist() if self.alive[v])
        self.relink(u, c, add)

    def search(self, u, add=False):
        ids, k = beam_search(self.X, self.adj, self.X[u], self.entry, EF, EF, self.alive)
        self.cost += k
        self.relink(u, ids, add)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="osu")
    ap.add_argument("--n", type=int, default=50000)
    ap.add_argument("--pool", type=int, default=3000, help="distinct queries")
    ap.add_argument("--pattern", default="mapper")
    ap.add_argument("--frac", type=float, default=0.10)
    ap.add_argument("--skew", type=float, default=1.0, help="query weight = play count ** skew")
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--round-queries", type=int, default=2000)
    ap.add_argument("--uniform", type=int, default=500, help="fixed uniform queries measured each round")
    ap.add_argument("--L", type=int, default=40)
    ap.add_argument("--budget", type=float, default=0.10)
    ap.add_argument("--strategies", default=",".join(UPFRONT + PAYG))
    ap.add_argument("--upgrade", default="add", choices=["add", "prune"],
                    help="payg upgrades keep surviving links (add) or re-prune them like pgvector (prune)")
    args = ap.parse_args()
    add = args.upgrade == "add"

    X, Q = vectors(args.data, args.n, n_queries=args.pool)
    n = len(X)
    w = np.ones(len(Q))
    if args.data == "osu" and args.skew:
        import pandas as pd
        pc = pd.read_parquet(os.path.join(BOBERT, "beatmaps.parquet"), columns=["id", "playcount"])
        pc = pc.drop_duplicates("id").set_index("id")["playcount"]
        w = (pc.reindex(OSU_IDS["query"]).fillna(0).to_numpy() + 1) ** args.skew
    w /= w.sum()
    top = np.sort(w)[::-1]
    print(f"{args.data} n={n} queries={len(Q)}: top 1% of queries get {top[:len(Q) // 100].sum():.0%} "
          f"of the traffic", flush=True)

    adj0, entry0 = graphs.faiss_hnsw0(X, 16)
    dele = deletion(args.pattern, X, int(round(args.frac * n)))
    alive = np.ones(n, bool)
    alive[dele] = False
    entry = entry_for(X, entry0, alive)
    gt = exact_knn(X, alive, Q, 10)
    damaged = [u for u in np.flatnonzero(alive) if (~alive[adj0[u]]).any()]
    wiped = set()
    for u in damaged:
        links = np.concatenate([adj0[p] for p in adj0[u][~alive[adj0[u]]]])
        if alive[links].mean() < 0.5:
            wiped.add(u)
    print(f"{args.pattern} {args.frac:.0%}: {len(damaged)} damaged items, {len(wiped)} in wiped-out areas",
          flush=True)

    rng = np.random.default_rng(0)
    stream = [rng.choice(len(Q), args.round_queries, p=w) for _ in range(args.rounds)]
    uni = rng.choice(len(Q), args.uniform, replace=False)
    tag = f"_{args.data}{n // 1000}k_{args.pattern}{args.frac:g}_L{args.L}_skew{args.skew:g}_{args.upgrade}"
    rows, search_cost = [], None
    for s in args.strategies.split(","):
        rep = Repair(X, adj0, alive, entry, np.random.default_rng(1))
        for u in damaged:
            if s in ("cut_rw", "payg", "payg_rand"):
                rep.walk(u)
            elif s == "greator":
                rep.light(u) if len(rep.dead(u)) < 2 else rep.borrow(u)
            elif s in ("borrow", "search"):
                getattr(rep, s)(u)
            elif s in ("borrow_add", "search_add"):
                getattr(rep, s[:-4])(u, add=True)
        if s == "search":
            search_cost = rep.cost
        ledger, urng = set(damaged), np.random.default_rng(2)
        for r in range(1, args.rounds + 1):
            notes, hit, work = Counter(), 0, 0
            for qi in stream[r - 1]:
                trace = []
                ids, nd = beam_search(X, rep.adj, Q[qi], entry, 10, args.L, alive, trace=trace)
                hit += len(set(ids) & set(gt[qi].tolist()))
                work += nd
                notes.update(u for u in trace if u in ledger)
            uhit = sum(len(set(beam_search(X, rep.adj, Q[qi], entry, 10, args.L, alive)[0]) & set(gt[qi].tolist()))
                       for qi in uni)
            row = {"strategy": s, "round": r, "recall_popular": hit / (10 * len(stream[r - 1])),
                   "recall_uniform": uhit / (10 * len(uni)), "query_dists": work / len(stream[r - 1]),
                   "cost": rep.cost,
                   "cost_vs_search": rep.cost / search_cost, "upgraded": len(damaged) - len(ledger)}
            if s in PAYG:
                order = ([u for u, _ in notes.most_common()] if s != "payg_rand"
                         else urng.permutation(sorted(ledger)).tolist())
                start = rep.cost
                for u in order:
                    if rep.cost - start >= args.budget * search_cost:
                        break
                    rep.search(u, add) if u in wiped else rep.borrow(u, add)
                    ledger.discard(u)
            rows.append(row)
            print(f"[{s:9s} r={r}] recall popular {row['recall_popular']:.3f} uniform {row['recall_uniform']:.3f} "
                  f"dists/query {row['query_dists']:.0f} cost {row['cost_vs_search']:.2f}x search upgraded {row['upgraded']}", flush=True)
            save(f"exp9_payg{tag}.json", rows)
            if s in UPFRONT and r == 1:
                break  # upfront strategies do nothing later; one round measures them


if __name__ == "__main__":
    main()
