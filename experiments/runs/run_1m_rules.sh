#!/bin/bash
cd /root/drnav/experiments_v3
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3
xargs -P 4 -L1 sh -c "[ -f ../results/exp11_\$0_ef20_\$1.done ] && exit 0; ../.venv/bin/python exp11_pg_replay.py --trace ../results/trace_\$0.npz --strategy \$1 --eval-every 10 > ../results/exp11_\$0_\$1.log 2>&1 && touch ../results/exp11_\$0_ef20_\$1.done" < /root/drnav/exp11_jobs_1m_rules.txt
touch ../results/rules1m.done
