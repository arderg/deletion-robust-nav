"""Write a workload trace (drnav.workload) for a dataset and print its summary.

osu: groups = mapper, insert order = submission date, popularity = play count + 1.
Other datasets: synthetic drift, spatial groups and Zipf popularity.
"""
import argparse
import json
import os

import numpy as np

from common import BOBERT, GROUPS, OSU_IDS, RESULTS, vectors
from drnav.workload import Config, describe, generate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="osu")
    ap.add_argument("--n", type=int, default=50000, help="pool size (initial index + future inserts)")
    ap.add_argument("--events", type=int, default=100000)
    ap.add_argument("--mix", default=None, help='JSON op shares, e.g. {"search":0.9,"insert":0.05,...}')
    ap.add_argument("--vacuum-scale", type=float, default=Config.vacuum_scale)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--takedowns", default="", help='e.g. "0.25:0.05,0.5:0.05,0.75:0.05" (event share:index share)')
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    X, _ = vectors(args.data, args.n, n_queries=1)
    labels = order = weights = None
    if args.data == "osu":
        import pandas as pd
        meta = pd.read_parquet(os.path.join(BOBERT, "beatmaps.parquet"), columns=["id", "submitted_date", "playcount"])
        meta = meta.drop_duplicates("id").set_index("id").reindex(OSU_IDS["base"])
        labels = GROUPS["mapper"]
        order = pd.to_datetime(meta["submitted_date"], utc=True, format="ISO8601").astype("int64").to_numpy()
        weights = meta["playcount"].fillna(0).to_numpy() + 1.0
    td = tuple(tuple(float(v) for v in x.split(":")) for x in args.takedowns.split(",") if x)
    cfg = Config(n_events=args.events, vacuum_scale=args.vacuum_scale, seed=args.seed, takedowns=td)
    if args.mix:
        cfg.mix = json.loads(args.mix)
    tr = generate(X, cfg, labels, order, weights)
    out = args.out or os.path.join(RESULTS, f"trace_{args.data}{len(X) // 1000}k{'_td' if td else ''}_s{args.seed}.npz")
    tr.save(out)
    print(out)
    print(json.dumps(describe(tr), indent=1))


if __name__ == "__main__":
    main()
