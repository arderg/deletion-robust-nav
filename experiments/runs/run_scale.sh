#!/bin/bash
# scale: real PostgreSQL replays of the 1M SIFT (takedown) and 480K osu! traces, P at a time
cd /root/drnav/experiments_v3
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3
P=${P:-3}
for t in sift1m_td_s0 osu480k_s0; do for s in stock payg25 greator cut payg25_stock fresh payg25_rand; do echo "$t $s"; done; done | \
xargs -P $P -L1 sh -c "[ -f ../results/exp11_\$0_ef20_\$1.done ] && exit 0; ../.venv/bin/python exp11_pg_replay.py --trace ../results/trace_\$0.npz --strategy \$1 --eval-every 10 > ../results/exp11_\$0_\$1.log 2>&1 && touch ../results/exp11_\$0_ef20_\$1.done"
touch ../results/scale.done
