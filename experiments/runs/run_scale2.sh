#!/bin/bash
# scale reruns after the OOM: at most 4 at a time, essential first
cd /root/drnav/experiments_v3
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3
printf "%s\n" "osu480k_s0 stock" "osu480k_s0 greator" "osu480k_s0 payg25" "osu480k_s0 cut" "sift1m_td_s0 cut" "sift1m_td_s0 payg25_rand" "osu480k_s0 payg25_rand" "sift1m_td_s0 fresh" "sift1m_td_s0 payg25_stock" | \
xargs -P 4 -L1 sh -c "[ -f ../results/exp11_\$0_ef20_\$1.done ] && exit 0; ../.venv/bin/python exp11_pg_replay.py --trace ../results/trace_\$0.npz --strategy \$1 --eval-every 10 > ../results/exp11_\$0_\$1.log 2>&1 && touch ../results/exp11_\$0_ef20_\$1.done"
touch ../results/scale2.done
