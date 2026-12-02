#!/bin/bash
cd /root/drnav/experiments_v3
export OMP_NUM_THREADS=1
for t in osu50k_s0 sift50k_s0; do
  nice ../.venv/bin/python exp10_replay.py --trace ../results/trace_$t.npz --strategy search
  for wave in "cut borrow borrow_add" "greator payg payg_rand"; do
    for s in $wave; do nice ../.venv/bin/python exp10_replay.py --trace ../results/trace_$t.npz --strategy $s > ../results/exp10_${t}_$s.log 2>&1 & done
    wait
  done
  tail -q -n 2 ../results/exp10_${t}_*.log
done
touch ../results/exp10.done
