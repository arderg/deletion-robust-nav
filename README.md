# Budgeted augmentation for deletion-robust graph navigation

Feasibility testbed for a CS50600 project: spend a fixed budget of extra directed
edges on an existing graph vector index (NSG / HNSW / k-NN) so that greedy
navigation keeps working after physical vertex deletions.

See [`FINDINGS.md`](FINDINGS.md) for the results (local runs plus SIFT 100K on a KAIST server).

## Model

* Points `P` in Euclidean space, directed graph `G`. Greedy routing towards target `t`
  moves to the surviving out-neighbour closest to `t`, only if strictly closer.
* `G` is **f-deletion-robust navigable** if, for every deletion set `|D| <= f`, greedy
  routing succeeds between every ordered pair of surviving vertices.
* **Local certificate.** This holds iff for every `u != t`: `(u,t) in E` or `u` has at
  least `f+1` out-neighbours strictly closer to `t`. The deficit of `(u,t)` is
  `max(0, f+1 - #improving neighbours)` (zero when the direct edge exists).
* **Objective.** `H(S)` is the capped witness coverage added by the edge set `S`. It is
  monotone submodular, so greedy gets a `1-1/e` guarantee under a cardinality budget
  (Nemhauser-Wolsey-Fisher). The guarantee is for `H` only, not for recall or for the
  number of fully protected pairs.
* **Decomposition (used for the exact optimum).** An edge `(u,v)` only helps
  requirements `(u,*)`. So `H` splits by source vertex: the exact budgeted optimum is a
  multiple-choice knapsack over per-source optimal curves `g_u(k)`, each from a small
  MILP (SciPy/HiGHS). The minimum augmentation for full robustness is a sum of
  independent per-source set multicover problems.

## Code

| Path | What it does |
| --- | --- |
| `drnav/core.py` | instance, deficits, certificate summary, sole-witness counts |
| `drnav/simulate.py` | vectorised greedy routing after deletions (ground truth), exhaustive checks, beam search, routing load, load-weighted criticality |
| `drnav/graphs.py` | point sets, k-NN, MRNG-pruned k-NN (simplified, **not** NSG), real Faiss NSG and HNSW level-0 export, RobustPrune |
| `drnav/augment.py` | candidate sets, random / nearest / deficit-aware nearest, greedy capped-witness (optionally load-weighted), exact per-source MILP + knapsack DP |
| `tests/test_certificate.py` | checks the certificate against exhaustive deletion simulation on 1,200 tiny instances (f=1,2), pairwise necessity, the line construction, and greedy <= exact with a `1-1/e` ratio |
| `experiments/exp1_problem_size.py` | fragility of base graphs, worst single deletion, oracle cost of full robustness |
| `experiments/exp2_budget.py` | equal-budget comparison of augmentation methods (3 seeds) |
| `experiments/exp3_retrieval.py` | SIFT10K, or `--data sift|glove|gist --n N` from ANN-Benchmarks HDF5 in `data/ann/`: recall@10 after random / adversarial physical deletions, with logical-deletion, local-repair and rebuild references |
| `experiments/make_figures.py` | figures in `results/figures/` |

## Reproduce

```
pip install numpy scipy faiss-cpu matplotlib
python tests/test_certificate.py
cd experiments
python exp1_problem_size.py && python exp2_budget.py && python exp3_retrieval.py && python make_figures.py
python exp3_retrieval.py --data sift --n 100000   # needs data/ann/sift-128-euclidean.hdf5 (pip install h5py)
```

SIFT10K (`siftsmall`) comes from the TEXMEX corpus
(`ftp://ftp.irisa.fr/local/texmex/corpus/siftsmall.tar.gz`). Extract it to
`data/siftsmall_dl/siftsmall/`; the data is not committed.

Hardware: a laptop (16 logical CPUs, 16 GB RAM) for exp1 synthetic sets and exp2; a
shared 16 vCPU / 29 GiB cloud VM, CPU only, for exp1 SIFT rows and exp3. See FINDINGS.md.
