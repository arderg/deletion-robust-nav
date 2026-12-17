"""Workload generator: reproducible traces of searches, inserts, deletes, group deletes,
updates and VACUUMs over a vector pool, for replay in the simulator or in PostgreSQL.

Realism knobs, each with a fallback for datasets without metadata:
  insert order   time order if given (osu!: submission date), else a slow drift across the
                 space (sorted by a noisy projection on a random direction)
  groups         labels if given (osu!: mapper), else a ball around a random live item with a
                 Pareto-distributed size
  popularity     per-item weights if given (osu!: play count), else Zipf over a random ranking;
                 a share of searches aims near recent inserts
  churn          a share of single deletes hits recent inserts (new items are deleted more)
  VACUUM         autovacuum's trigger: dead rows > threshold + scale x live rows
"""
from __future__ import annotations

import json
from collections import Counter, deque
from dataclasses import asdict, dataclass, field

import numpy as np

OPS = ("search", "insert", "delete", "group_delete", "update", "vacuum")


@dataclass
class Config:
    n_events: int = 100_000
    initial: float = 0.6            # share of the pool indexed before the trace starts
    mix: dict = field(default_factory=lambda: {"search": 0.90, "insert": 0.05, "delete": 0.03,
                                               "group_delete": 0.002, "update": 0.018})
    zipf: float = 1.0               # popularity skew when no weights are given
    recent_search: float = 0.2      # share of searches aimed near a recent insert
    recent_delete: float = 0.5      # share of single deletes taken from recent inserts
    recent_window: int = 2000
    group_pareto: float = 1.2       # spatial group size = group_min * (1 + Pareto(a)) when no labels
    group_min: int = 5
    group_max: int = 2000
    noise: float = 0.5              # query / update offset, in units of the typical NN distance
    drift_noise: float = 0.5        # insert-order noise of the synthetic drift, in projection stds
    vacuum_scale: float = 0.02      # PG's default is 0.2; big busy tables are tuned to 0.01-0.05
    vacuum_threshold: int = 50
    takedowns: tuple = ()           # (event share, index share): delete a dense region of that share
                                    # of the live index at that point (a category/tenant takedown)
    seed: int = 0


@dataclass
class Trace:
    X: np.ndarray                   # all vectors; ids index rows (update copies are appended)
    initial: np.ndarray             # ids indexed before the first event
    ops: np.ndarray                 # op code per event, index into OPS
    ptr: np.ndarray                 # event i's arguments are args[ptr[i]:ptr[i + 1]]
    args: np.ndarray                # search: query row in Q; insert/delete/group_delete: ids;
    Q: np.ndarray                   # update: (old id, new id); vacuum: nothing
    config: dict

    def events(self):
        for i, op in enumerate(self.ops):
            yield OPS[op], self.args[self.ptr[i]:self.ptr[i + 1]]

    def save(self, path):
        np.savez_compressed(path, X=self.X, initial=self.initial, ops=self.ops, ptr=self.ptr,
                            args=self.args, Q=self.Q, config=np.array(json.dumps(self.config)))

    @classmethod
    def load(cls, path):
        z = np.load(path)
        return cls(z["X"], z["initial"], z["ops"], z["ptr"], z["args"], z["Q"], json.loads(str(z["config"])))


def nn_scale(X, rng, m=200):
    """Median distance from m random items to their nearest neighbour."""
    S = X[rng.choice(len(X), min(m, len(X)), replace=False)]
    D = (S ** 2).sum(1)[:, None] - 2 * S @ X.T + (X ** 2).sum(1)[None]
    D.sort(1)
    return float(np.median(np.sqrt(np.maximum(D[:, 1], 0))))


def generate(X, cfg=Config(), labels=None, order=None, weights=None):
    """Trace over pool X. labels / order / weights: optional per-item group, time key, popularity."""
    rng = np.random.default_rng(cfg.seed)
    N, d = X.shape
    if order is None:
        u = rng.standard_normal(d)
        p = X @ (u / np.linalg.norm(u))
        order = p + cfg.drift_noise * p.std() * rng.standard_normal(N)
    seq = np.argsort(order, kind="stable")
    n0 = int(cfg.initial * N)
    queue = deque(seq[n0:].tolist())
    if weights is None:
        weights = 1.0 / (1 + rng.permutation(N)) ** cfg.zipf
    eps = cfg.noise * nn_scale(X, rng)

    cap = N + int(cfg.n_events * cfg.mix.get("update", 0) * 2) + 100
    V = np.zeros((cap, d), X.dtype)
    V[:N] = X
    w = np.zeros(cap)
    w[:N] = weights
    lab = None if labels is None else np.concatenate([labels, np.full(cap - N, -1, np.asarray(labels).dtype)])
    alive = np.zeros(cap, bool)
    alive[seq[:n0]] = True
    top, live, dead = N, n0, 0
    recent = deque(maxlen=cfg.recent_window)
    members = {}
    if lab is not None:
        for i in seq[:n0]:
            members.setdefault(lab[i], set()).add(int(i))
    cw = np.cumsum(w[:N]) / w[:N].sum()

    def offset(x):
        g = rng.standard_normal(d)
        return x + eps * g / np.linalg.norm(g)

    def pick_live(from_recent):
        if from_recent:
            r = [i for i in recent if alive[i]]
            if r:
                return int(rng.choice(r))
        while True:
            i = int(rng.integers(top))
            if alive[i]:
                return i

    def add(i):
        nonlocal live
        alive[i] = True
        live += 1
        recent.append(i)
        if lab is not None:
            members.setdefault(lab[i], set()).add(i)

    def remove(ids):
        nonlocal live, dead
        for i in ids:
            alive[i] = False
            if lab is not None:
                members[lab[i]].discard(i)
        live -= len(ids)
        dead += len(ids)

    names = list(cfg.mix)
    prob = np.array([cfg.mix[k] for k in names], float)
    ops, ptr, args, Q = [], [0], [], []

    def emit(op, a=()):
        ops.append(OPS.index(op))
        args.extend(int(v) for v in a)
        ptr.append(len(args))

    takedowns = sorted((int(f * cfg.n_events), sh) for f, sh in cfg.takedowns)
    for ev in range(cfg.n_events):
        while takedowns and takedowns[0][0] == ev:
            sh = takedowns.pop(0)[1]
            c = pick_live(False)
            L = np.flatnonzero(alive[:top])
            ids = L[np.argsort(((V[L] - V[c]) ** 2).sum(1))[:int(sh * live)]].tolist()
            remove(ids)
            emit("group_delete", ids)
        op = names[rng.choice(len(names), p=prob / prob.sum())]
        if op == "insert" and not queue:
            op = "search"
        if op == "search":
            if recent and rng.random() < cfg.recent_search:
                i = pick_live(True)
            else:
                while True:
                    i = int(np.searchsorted(cw, rng.random()))
                    if alive[i]:
                        break
            Q.append(offset(V[i]))
            emit("search", [len(Q) - 1])
        elif op == "insert":
            i = queue.popleft()
            add(i)
            emit("insert", [i])
        elif op == "delete":
            i = pick_live(rng.random() < cfg.recent_delete)
            remove([i])
            emit("delete", [i])
        elif op == "group_delete":
            if lab is not None:
                g = [k for k, s in members.items() if s]
                ids = sorted(members[g[rng.integers(len(g))]])
            else:
                c = pick_live(False)
                k = min(cfg.group_max, int(cfg.group_min * (1 + rng.pareto(cfg.group_pareto))))
                L = np.flatnonzero(alive[:top])
                ids = L[np.argsort(((V[L] - V[c]) ** 2).sum(1))[:k]].tolist()
            remove(ids)
            emit("group_delete", ids)
        elif op == "update":
            i = pick_live(rng.random() < cfg.recent_delete)
            remove([i])
            V[top], w[top] = offset(V[i]), w[i]
            if lab is not None:
                lab[top] = lab[i]
            add(top)
            emit("update", [i, top])
            top += 1
        if dead > cfg.vacuum_threshold + cfg.vacuum_scale * live:
            emit("vacuum")
            dead = 0
    return Trace(V[:top], seq[:n0].astype(np.int64), np.array(ops, np.uint8), np.array(ptr, np.int64),
                 np.array(args, np.int64), np.array(Q).reshape(-1, d), asdict(cfg))


def describe(tr):
    """Counts per op, group-delete sizes and VACUUM batch sizes."""
    c = Counter()
    groups, batches, batch = [], [], 0
    for op, a in tr.events():
        c[op] += 1
        if op in ("delete", "group_delete", "update"):
            batch += 1 if op == "update" else len(a)
        if op == "group_delete":
            groups.append(len(a))
        if op == "vacuum":
            batches.append(batch)
            batch = 0
    out = {"pool": len(tr.X), "initial": len(tr.initial), **dict(c)}
    if groups:
        out["group_size_p50_p90_max"] = [int(np.percentile(groups, 50)), int(np.percentile(groups, 90)),
                                         max(groups)]
    if batches:
        out["vacuum_batch_mean"] = float(np.mean(batches))
    return out
