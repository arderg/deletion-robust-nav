# Workload traces (not in git)

The `trace_*.npz` files that exp10 replays are too big for GitHub (largest 383 MB). They are deterministic outputs of `experiments/gen_workload.py` (seed 0), e.g.

```bash
cd experiments && python gen_workload.py --data osu --n 50000 --seed 0   # -> results/trace_osu50k_s0.npz
cd experiments && python gen_workload.py --data sift --n 50000 --seed 0  # -> results/trace_sift50k_s0.npz
```

SHA-256 of the copies used for the exp10 results (KAIST server, Oct 2026), to confirm a regenerated trace is identical:

```
88314a5a8817528c4e17e666cfeab484e051dc044f57eaa972779e50f7ee7b53  trace_osu50k_s0.npz
62a3bb2368269231b03fbccaab73a83d9b07b96c560fe8b11d3b78060fa52477  trace_sift50k_s0.npz
819c234996953573f5b94cffbf4ae6496c4307b1f75d264c8ff26b2cb2557f07  trace_smoke.npz
```

A local copy is kept outside git in `server-snapshot-20261202/root-drnav/results/`.
