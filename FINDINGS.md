# Findings (feasibility runs, 2026-10-18)

Figures are in `results/figures/`, raw rows in `results/*.json`, console logs in `results/*_log.txt`.

## 1. How big is the problem? (`exp1_problem_size.py`, fig1)

The f=1 certificate is far from satisfied by standard graphs, and full robustness is expensive.

| SIFT n=1000 | pairs violating f=1 | greedy-routing failures, no deletion | exact min. added edges for f=1 | greedy / exact |
| --- | --- | --- | --- | --- |
| 8-NN | 18.7% | 86.0% | +83% | 1.12 |
| MRNG-pruned, R=16 | 17.3% | 60.7% | +101% | 1.14 |
| Faiss NSG, R=16 | 6.1% | 28.4% | +40% | 1.09 |
| Faiss HNSW level 0, M=8 | 10.6% | 46.2% | +59% | 1.11 |

* Across all 24 (dataset, graph) cases the oracle cost is 0-101% of the base edge count
  (median about 50%). Greedy-to-feasibility is within 0-14% of the exact optimum.
* A practical local candidate pool (32-NN + 2-hop) cannot reach f=1 at all for 240-836 of the
  1000 SIFT sources. Long edges are needed, which is the memory/locality tension.
* Strict greedy routing fails often even with **no** deletion. One worst-case single
  deletion adds up to +0.5 failure rate on adversarial point sets (line, bridge), but only
  +0.004-0.02 on Gaussian/SIFT. Damage there is dominated by pre-existing violations.
* The load-weighted criticality score finds the true worst single deletion (rank 1 of n)
  in 16/20 small cases. Its Spearman correlation with exhaustive per-vertex damage is
  0.63-1.00.

## 2. Equal-budget comparison (`exp2_budget.py`, fig2, fig3a, fig3b; 3 seeds)

Residual certificate deficit / initial, at a budget of 10% added edges:

| case | random | nearest | nearest (deficit sources) | greedy | exact |
| --- | --- | --- | --- | --- | --- |
| SIFT n=1000, NSG16 | 0.895 | 0.859 | 0.859 | 0.211 | 0.210 |
| two_clusters n=150, NSG16 @ 20% | 0.75 | 0.61 | 0.60 | 0.144 | 0.143 |
| bridge n=150, 8-NN | 0.73 | 0.78 | 0.62 | 0.000 | 0.000 |

* Greedy capped-witness is within 0.015 of the exact optimum of `H` in every case, so the
  `1-1/e` bound is very loose in practice. The best baseline leaves 1.5-2.3x more deficit at a 5-10% budget
  and about 4x or more on the SIFT and bridge cases above.
* On observed routing failures after the worst-predicted deletion (fig3b), greedy and
  exact cut SIFT NSG16 from 0.28 to about 0.10 at a 5% budget; the baselines stay at
  0.25-0.28. The load-weighted greedy is worse on deficit and in between on failures.

## 3. Retrieval quality after physical deletion (`exp3_retrieval.py`, fig4_*)

Recall@10 with beam width L=32 and 100 held-out queries. The certificate and the greedy
objective use a sampled target set |T|=1000. Base graph only for the reference rows.

**SIFT10K** (local run): random deletion of up to 20% barely matters (all variants about
0.99). Load-weighted attack deletion of 20% drops NSG32 to 0.64. Greedy@25% keeps 0.72
(0.92 vs 0.82 at 10%). Repair and rebuild stay at about 0.99.

**SIFT n=100,000** (ANN-Benchmarks sift-128 subset, KAIST server):

| | NSG32 | | | HNSW16 L0 | | |
| --- | --- | --- | --- | --- | --- | --- |
| | no del. | 20% random | 20% attack | no del. | 20% random | 20% attack |
| base | 0.966 | 0.944 | 0.919 | 0.850 | 0.739 | 0.295 |
| random@25% | 0.966 | 0.954 | 0.907 | 0.918 | 0.834 | 0.427 |
| greedy@25% | 0.965 | 0.946 | 0.907 | 0.935 | 0.883 | 0.438 |
| logical deletion | | 0.961 | 0.966 | | 0.847 | 0.847 |
| local repair | | 0.969 | 0.962 | | 0.803 | 0.606 |
| rebuild | | 0.969 | 0.964 | | 0.877 | 0.684 |

* Greedy shrinks the sampled certificate deficit far more than the baselines at equal
  budget: NSG32 2.33M -> 1.06M (random 2.05M), HNSW16 9.24M -> 2.89M (random 7.72M), at 10%.
  It also lowers strict greedy-routing failures on the sampled targets: 0.36 -> 0.30 (NSG32)
  and 0.71 -> 0.60 (HNSW16).
* **This mostly does not show up in beam-search recall.** On NSG32 every variant is within
  about ±0.01 of the others, which is the noise level for 100 queries. On HNSW16, any added edges raise
  recall (0.85 -> 0.92-0.94 with no deletion). Greedy is the best augmentation under random
  deletion (0.883 vs 0.834 at 20%), but only marginally ahead under attack.
* Under the attack, logical deletion (tombstones still route) is by far the strongest
  reference. Physical deletion without repair is the regime where augmentation matters.

## Limitations to state

* Strict greedy routing is the certificate's model; production search uses a beam (L=32-64),
  which already tolerates much of what the certificate flags. The certificate is
  conservative for recall.
* At n=100,000 the certificate covers only the 1% sampled targets. `greedy_route_fail` is measured on a
  subset of the same targets greedy optimised (in-sample); recall uses held-out queries.
* HNSW is searched on level 0 only, from a fixed entry point. The HNSW rebuild reference is
  noisy (0.64-0.88 under random deletion) for this reason. One deletion seed for attacks,
  and two for random deletion.
* Augmented graphs are larger: +10% / +25% edges (greedy stops early when no candidate has a
  positive gain, e.g. NSG32 greedy@25% = +11%). Comparisons with rebuild are not
  equal-memory.
* The exact optimum is computed only up to n=1000 (per-source MILPs, 0.8-7 s each on the
  hardest sources).

## Hardware

* exp1 (synthetic sets), exp2: laptop, 16 logical CPUs, 16 GB RAM, single-threaded Python.
* exp1 (SIFT rows), exp3: shared KAIST Cloud VM, 16 vCPU, 29 GiB RAM, CPU only (4 BLAS threads, nice 10).
  SIFT100K exp3 took 70 min wall time and about 3.7 GB RSS.
