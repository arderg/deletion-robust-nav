#!/bin/bash
# exp10 with an upper-layer stand-in (--hubs 64): search baselines first, each other job waits for its baseline
cd /root/drnav/experiments_v3
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
P=${P:-12}
T="osu50k_s0 osu50k_td_s0 osu50k_s1 osu50k_td_s1 osu50k_s2 osu50k_td_s2 sift50k_s0 sift50k_td_s0 sift50k_s1 sift50k_td_s1 sift50k_s2 sift50k_td_s2"
{ for t in $T; do echo "$t search"; done
  for t in $T; do for st in payg_hot payg_hot_rand cut greator borrow_add cleann; do echo "$t $st"; done; done
  for t in osu50k_s0 osu50k_td_s0 sift50k_s0 sift50k_td_s0; do for st in tomb borrow; do echo "$t $st"; done; done; } | \
xargs -P $P -L1 sh -c 'D=../results/exp10h_$0_$1.done; [ -f $D ] && exit 0; [ "$1" != search ] && while [ ! -f ../results/exp10h_$0_search.done ]; do sleep 30; done; ../.venv/bin/python exp10_replay.py --trace ../results/trace_$0.npz --strategy $1 --hubs 64 --out-tag _h64 > ../results/exp10h_$0_$1.log 2>&1 && touch $D'
touch ../results/exp10h.done
