"""Experiment 1 -- how big is the problem?

For several point sets and real/standard base graphs:
  * certificate violations at f=0 (plain navigability) and f=1;
  * observed greedy-routing failures with no deletion, after random single
    deletions, after the worst single deletion (exhaustive for n <= 300), and
    after the deletion the certificate predicts is most damaging;
  * oracle cost: the exact minimum number of added edges for full f=1
    robustness (per-source MILP, exact), versus greedy-to-feasibility.
"""
import json
import os
import sys
import time

import numpy as np

from common import RESULTS, base_graph, dataset, save
from drnav import augment
from drnav.core import Instance, add_edges, certificate, degree_stats
from drnav.core import sole_witness_counts
from drnav.simulate import failures_after, load_weighted_criticality, padded

CASES = [("line", 100), ("two_clusters", 150), ("bridge", 150),
         ("gauss8", 300), ("gauss32", 300), ("sift", 1000)]
GRAPHS = ["knn8", "mrng16", "nsg16", "hnsw8"]


def main():
    """`python exp1_problem_size.py sift` reruns only those datasets and merges the rows
    into the existing results file."""
    only = set(sys.argv[1:])
    rows = []
    for ds, n in CASES:
        if only and ds not in only:
            continue
        X = dataset(ds, n, seed=0)
        inst = Instance(X)
        for gname in GRAPHS:
            t0 = time.perf_counter()
            adj, ep, label = base_graph(gname, X)
            A = padded(adj)
            row = {"dataset": ds, "n": n, "dim": X.shape[1], "graph": gname, "label": label,
                   **degree_stats(adj)}
            row["cert_f0"] = certificate(inst, adj, 0)
            row["cert_f1"] = certificate(inst, adj, 1)
            f0, p0 = failures_after(inst.DT, adj, [], A=A)
            row["fail_no_deletion"] = f0 / p0
            rng = np.random.default_rng(1)
            xs = np.arange(n) if n <= 300 else rng.choice(n, 60, replace=False)
            per_x = {}
            for x in xs:
                f_, p_ = failures_after(inst.DT, adj, [int(x)], A=A)
                per_x[int(x)] = f_ / p_
            vals = np.array(list(per_x.values()))
            row["fail_after_1_random_mean"] = float(vals.mean())
            row["fail_after_1_worst_scanned"] = float(vals.max())
            row["worst_scan_exhaustive"] = bool(n <= 300)
            crit = sole_witness_counts(inst, adj)
            xa = int(crit.argmax())
            fa, pa = failures_after(inst.DT, adj, [xa], A=A)
            row["fail_after_cert_attack"] = fa / pa
            row["cert_attack_vertex_sole_witness_pairs"] = int(crit[xa])
            critw = load_weighted_criticality(inst, adj)
            xw = int(critw.argmax())
            fw, pw = failures_after(inst.DT, adj, [xw], A=A)
            row["fail_after_load_attack"] = fw / pw
            if n <= 300:
                from scipy.stats import spearmanr
                order = sorted(per_x, key=per_x.get, reverse=True)
                row["cert_attack_rank_among_all"] = order.index(xa) + 1
                row["load_attack_rank_among_all"] = order.index(xw) + 1
                damage = np.array([per_x[x] for x in range(n)])
                row["spearman_plain_crit_vs_damage"] = float(spearmanr(sole_witness_counts(inst, adj), damage)[0])
                row["spearman_load_crit_vs_damage"] = float(spearmanr(critw, damage)[0])
            # oracle cost of full f=1 robustness: every missing edge is admissible, so the
            # per-source covers are always feasible (the direct edge u->t satisfies (u,t))
            C = augment.candidates(inst, adj, "all")
            pv = augment.exact_per_vertex(inst, adj, 1, C, kmax=0)
            Ks = [p["K"] for p in pv]
            row["candidates"] = "all"
            row["exact_min_add_f1"] = int(sum(Ks))
            if n > 300:   # what a practical local pool (32-NN + 2-hop) can and cannot fix
                C_loc = augment.candidates(inst, adj, "knn", k=32)
                pv_loc = augment.exact_per_vertex(inst, adj, 1, C_loc, kmax=0)
                ok = [p["K"] is not None for p in pv_loc]
                row["local_infeasible_sources"] = int(len(ok) - sum(ok))
                row["local_min_add_f1_feasible_sources"] = int(sum(p["K"] for p in pv_loc if p["K"] is not None))
                row["all_min_add_f1_same_sources"] = int(sum(k for k, o in zip(Ks, ok) if o))
                le, _ = augment.greedy_capped(inst, adj, 1, C_loc, 0, until_feasible=True)
                row["local_greedy_residual_deficit"] = certificate(inst, add_edges(adj, le), 1)["total_deficit"]
            g_edges, g_time = augment.greedy_capped(inst, adj, 1, C, 0, until_feasible=True)
            row["greedy_add_f1"] = len(g_edges)
            row["greedy_time_s"] = g_time
            aug = add_edges(adj, g_edges)
            row["greedy_aug_deg"] = degree_stats(aug)
            row["greedy_aug_cert_f1"] = certificate(inst, aug, 1)["total_deficit"]
            pv0 = augment.exact_per_vertex(inst, adj, 0, C, kmax=0)
            row["exact_min_add_f0"] = int(sum(p["K"] or 0 for p in pv0))
            row["seconds"] = time.perf_counter() - t0
            rows.append(row)
            print(f"{ds:13s} n={n:5d} {gname:7s} E={row['edges']:6d} "
                  f"viol0={row['cert_f0']['violating_frac']:.3f} viol1={row['cert_f1']['violating_frac']:.3f} "
                  f"fail0={row['fail_no_deletion']:.4f} rand1={row['fail_after_1_random_mean']:.4f} "
                  f"worst1={row['fail_after_1_worst_scanned']:.4f} attack={row['fail_after_cert_attack']:.4f} "
                  f"loadatk={row['fail_after_load_attack']:.4f} "
                  f"minAdd1={row['exact_min_add_f1']} (+{100 * row['exact_min_add_f1'] / row['edges']:.0f}%) "
                  f"greedy={row['greedy_add_f1']} local_infeas={row.get('local_infeasible_sources', '-')} "
                  f"[{row['seconds']:.0f}s]", flush=True)
            if only:
                path = os.path.join(RESULTS, "exp1_problem_size.json")
                old = json.load(open(path)) if os.path.exists(path) else []
                key = lambda r: (r["dataset"], r["n"], r["graph"])  # noqa: E731
                new = {key(r) for r in rows}
                save("exp1_problem_size.json", [r for r in old if key(r) not in new] + rows)
    if not only:
        save("exp1_problem_size.json", rows)


if __name__ == "__main__":
    main()
