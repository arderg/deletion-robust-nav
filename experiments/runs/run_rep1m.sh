#!/bin/bash
# replicate the SIFT-1M takedown traffic-order result: seeds 1,2 x {payg25, payg25_rand}
cd /root/drnav/experiments_v3
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3
for s in 1 2; do
  ../.venv/bin/python gen_workload.py --data sift --n 1000000 --events 200000 --vacuum-scale 0.005 --takedowns 0.5:0.05 --seed $s --out ../results/trace_sift1m_td_s$s.npz > ../results/gen_sift1m_s$s.log 2>&1 &
done
wait
printf "%s\n" "sift1m_td_s1 payg25" "sift1m_td_s1 payg25_rand" "sift1m_td_s2 payg25" "sift1m_td_s2 payg25_rand" | \
xargs -P 4 -L1 sh -c "[ -f ../results/exp11_\$0_ef20_\$1.done ] && exit 0; ../.venv/bin/python exp11_pg_replay.py --trace ../results/trace_\$0.npz --strategy \$1 --eval-every 10 > ../results/exp11_\$0_\$1.log 2>&1 && touch ../results/exp11_\$0_ef20_\$1.done"
touch ../results/rep1m.done
