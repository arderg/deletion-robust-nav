"""Why does random-order payg cost more per repair? For each newly damaged node at a VACUUM, record
its search notes, how many of its neighbours died, and its borrow-pool size (the repair cost driver).
Simulator, payg_hot, hub entry; stops after --vacuums VACUUMs."""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import exp10_replay as E
from drnav.workload import Trace

ap = argparse.ArgumentParser()
ap.add_argument("--trace", required=True)
ap.add_argument("--vacuums", type=int, default=4)
ap.add_argument("--out", required=True)
a = ap.parse_args()
tr = Trace.load(a.trace)
tag = os.path.splitext(os.path.basename(a.trace))[0].replace("trace_", "") + "_L16"
budgets = [0.10 * r["repair_vacuum"] for r in json.load(open(os.path.join(E.RESULTS, f"exp10_{tag}_search_h64.json")))
           if r.get("repair_vacuum") is not None]
ix = E.Index(tr, "payg_hot", 16, budgets, seed=1, hubs=64)
rec = []
orig = E.Index.vacuum_hot

def probe(self):
    dead = np.zeros(len(self.X), bool); dead[self.pending] = True
    live = self.graph & ~dead
    for u in np.flatnonzero(live):
        dn = self.adj[u][dead[self.adj[u]]]
        if len(dn):
            links = np.concatenate([self.adj[p] for p in dn])
            pool = len(np.unique(links[live[links] & (links != u)]))
            rec.append((self.n_vacuum, int(self.notes.get(u, 0)), len(dn), pool, len(self.adj[u])))
    return orig(self)

E.Index.vacuum_hot = probe
for op, x in tr.events():
    if op == "search":
        ix.search(tr.Q[x[0]])
    elif op == "insert":
        ix.insert(int(x[0]))
    elif op in ("delete", "group_delete"):
        ix.delete(x)
    elif op == "update":
        ix.delete(x[:1]); ix.insert(int(x[1]))
    elif op == "vacuum":
        ix.vacuum()
        if ix.n_vacuum >= a.vacuums:
            break
r = np.array(rec)
json.dump(r.tolist(), open(a.out, "w"))
notes, ndead, pool = r[:, 1], r[:, 2], r[:, 3]
k = len(r) // 4
top = np.argsort(-notes, kind="stable")[:k]
rnd = np.random.default_rng(0).permutation(len(r))[:k]
print(f"{len(r)} damaged nodes over {a.vacuums} VACUUMs; noted {np.mean(notes > 0):.0%}")
print(f"top-25% by notes: dead nbrs {ndead[top].mean():.2f}  pool {pool[top].mean():.1f}")
print(f"random 25%      : dead nbrs {ndead[rnd].mean():.2f}  pool {pool[rnd].mean():.1f}")
print(f"spearman(notes, pool) = {np.corrcoef(np.argsort(np.argsort(notes)), np.argsort(np.argsort(pool)))[0,1]:.2f}")
